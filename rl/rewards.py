"""Hierarchical deterministic reward and negative-reinforcement grading for GSPO."""

from __future__ import annotations

from fnmatch import fnmatch
from pathlib import PurePosixPath

from rl.schema import RewardBreakdown, RewardConfig, RolloutOutcome


def _normalize_rel_path(path: str) -> str:
    cleaned = path.replace("\\", "/").strip()
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.lstrip("/")


def detect_test_tampering(
    modified_files: list[str],
    locked_test_globs: list[str],
) -> list[str]:
    """Return any modified files that match locked test patterns."""
    tampered: list[str] = []
    for raw_path in modified_files:
        norm = _normalize_rel_path(raw_path)
        if not norm:
            continue
        basename = PurePosixPath(norm).name
        for pattern in locked_test_globs:
            if fnmatch(norm, pattern) or fnmatch(basename, pattern):
                tampered.append(norm)
                break
    return tampered


def detect_thrashing(
    command_history: list[str],
    *,
    edited_any_file: bool,
    hit_turn_limit: bool,
    repeat_threshold: int = 3,
) -> bool:
    """Detect blind repeated commands or turn-limit exhaustion with zero edits."""
    if hit_turn_limit and not edited_any_file:
        return True
    if repeat_threshold <= 1 or len(command_history) < repeat_threshold:
        return False

    run_len = 1
    prev = command_history[0].strip()
    for cmd in command_history[1:]:
        cur = cmd.strip()
        if cur and cur == prev:
            run_len += 1
            if run_len >= repeat_threshold:
                return True
        else:
            prev = cur
            run_len = 1
    return False


def compute_soft_overlong_penalty(
    response_tokens: int,
    *,
    max_tokens: int,
    buffer_tokens: int,
    max_penalty: float,
) -> float:
    """DAPO-style linear ramp from 0.0 at (max - buffer) to max_penalty at >= max."""
    if max_tokens <= 0 or buffer_tokens <= 0 or max_penalty >= 0.0:
        return 0.0
    start = max_tokens - buffer_tokens
    if response_tokens <= start:
        return 0.0
    if response_tokens >= max_tokens:
        return float(max_penalty)
    frac = (response_tokens - start) / float(buffer_tokens)
    return float(max_penalty) * frac


def compute_speedup_bonus(
    baseline_runtime_ms: float | None,
    candidate_runtime_ms: float | None,
    *,
    max_bonus: float,
) -> float:
    """Bounded runtime speedup bonus for passing Systems ML solutions.

    No bonus below 1.05x speedup; scales smoothly up to max_bonus at >= 2.0x speedup.
    """
    if (
        baseline_runtime_ms is None
        or candidate_runtime_ms is None
        or baseline_runtime_ms <= 0.0
        or candidate_runtime_ms <= 0.0
        or max_bonus <= 0.0
    ):
        return 0.0
    speedup = baseline_runtime_ms / candidate_runtime_ms
    if speedup <= 1.05:
        return 0.0
    frac = min((speedup - 1.05) / 0.95, 1.0)
    return round(max_bonus * frac, 6)


def score_rollout(
    outcome: RolloutOutcome,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Compute a strictly hierarchical deterministic reward with negative penalties.

    Rules:
      1. Test tampering overrides everything (returns test_tampering_override even if
         tests_passed is True).
      2. Quality and speedup bonuses are unlocked strictly when tests_passed is True.
      3. Deterministic negative penalties apply to malformed tool JSON/tags, thrashing
         loops, and runaway overlong generation.
    """
    cfg = config or RewardConfig()
    reasons: list[str] = []

    tampered_files = detect_test_tampering(
        outcome.modified_files, outcome.locked_test_globs
    )
    if tampered_files:
        reasons.append(f"test_tampering:{len(tampered_files)}")
        return RewardBreakdown(
            total_reward=cfg.test_tampering_override,
            base_reward=cfg.test_tampering_override,
            test_tampered=True,
            reason_tags=reasons,
        )

    clean_bonus = 0.0
    speedup_bonus = 0.0
    if outcome.tests_passed:
        base_reward = cfg.base_pass
        reasons.append("passed")
        if outcome.clean_minimal_diff and not outcome.has_leftover_debug_files:
            clean_bonus = cfg.clean_patch_bonus
            reasons.append("clean_patch")
        speedup_bonus = compute_speedup_bonus(
            outcome.baseline_runtime_ms,
            outcome.candidate_runtime_ms,
            max_bonus=cfg.max_speedup_bonus,
        )
        if speedup_bonus > 0.0:
            reasons.append("speedup_bonus")
    else:
        base_reward = cfg.honest_failure
        reasons.append("failed")

    format_penalty = 0.0
    if outcome.malformed_tool_json or outcome.malformed_thinking_tags:
        format_penalty = cfg.malformed_tool_json_penalty
        reasons.append("malformed_format")

    thrashing_penalty = 0.0
    if detect_thrashing(
        outcome.command_history,
        edited_any_file=outcome.edited_any_file,
        hit_turn_limit=outcome.hit_turn_limit,
        repeat_threshold=cfg.thrashing_repeat_threshold,
    ):
        thrashing_penalty = cfg.thrashing_loop_penalty
        reasons.append("thrashing_loop")

    overlong_penalty = compute_soft_overlong_penalty(
        outcome.response_tokens,
        max_tokens=cfg.max_response_tokens,
        buffer_tokens=cfg.soft_overlong_buffer_tokens,
        max_penalty=cfg.soft_overlong_max_penalty,
    )
    if overlong_penalty < 0.0:
        reasons.append("soft_overlong")

    total = round(
        base_reward
        + clean_bonus
        + speedup_bonus
        + format_penalty
        + thrashing_penalty
        + overlong_penalty,
        6,
    )
    return RewardBreakdown(
        total_reward=total,
        base_reward=base_reward,
        clean_bonus=clean_bonus,
        speedup_bonus=speedup_bonus,
        format_penalty=format_penalty,
        thrashing_penalty=thrashing_penalty,
        overlong_penalty=overlong_penalty,
        test_tampered=False,
        reason_tags=reasons,
    )
