"""Pure cleaning, secret scrubbing, quality checks, deduplication, and decontamination."""

from __future__ import annotations

import json
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from datasketch import MinHash, MinHashLSH

from data_pipeline.schema import (
    CanonicalTrajectory,
    CleaningConfig,
    DecontamSpec,
    Message,
    ToolCall,
    compute_content_hash,
    write_json_atomic,
)

SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
    ),
    re.compile(r"sk-ant-[A-Za-z0-9_-]{10,}"),
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"AIza[0-9A-Za-z_-]{30,}"),
)


def _clean_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    cleaned_chars = [
        ch
        for ch in normalized
        if ch in ("\n", "\r", "\t") or (ord(ch) >= 32 and ord(ch) != 127 and not (0x80 <= ord(ch) <= 0x9F))
    ]
    out = "".join(cleaned_chars)
    for pattern in SECRET_PATTERNS:
        out = pattern.sub("[REDACTED_SECRET]", out)
    if not out.strip():
        return ""
    return out


def normalize_and_scrub(traj: CanonicalTrajectory) -> CanonicalTrajectory:
    """Normalize Unicode, strip control chars, redact secrets, and recompute content_hash."""
    cleaned_messages: list[Message] = []
    for msg in traj.messages:
        cleaned_content = _clean_text(msg.content)
        cleaned_reasoning = (
            _clean_text(msg.reasoning_content) if msg.reasoning_content is not None else None
        )
        if cleaned_reasoning == "":
            cleaned_reasoning = None
        cleaned_calls = [
            ToolCall(
                id=tc.id,
                name=tc.name,
                arguments=_clean_text(tc.arguments),
            )
            for tc in msg.tool_calls
        ]
        cleaned_messages.append(
            Message(
                role=msg.role,
                content=cleaned_content,
                reasoning_content=cleaned_reasoning,
                tool_calls=cleaned_calls,
                tool_call_id=msg.tool_call_id,
                name=msg.name,
            )
        )

    while (
        cleaned_messages
        and not cleaned_messages[-1].content
        and not cleaned_messages[-1].reasoning_content
        and not cleaned_messages[-1].tool_calls
    ):
        cleaned_messages.pop()

    return traj.model_copy(
        update={
            "messages": cleaned_messages,
            "content_hash": compute_content_hash(cleaned_messages),
        }
    )


def _has_excessive_repetition(assistant_text: str, ngram_size: int, max_ratio: float) -> bool:
    words = assistant_text.lower().split()
    if len(words) < max(ngram_size * 3, 24):
        return False
    ngrams = [tuple(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)]
    if len(ngrams) < 20:
        return False
    unique_count = len(set(ngrams))
    repeated_ratio = (len(ngrams) - unique_count) / len(ngrams)
    return repeated_ratio > max_ratio


def _has_unmatched_tool_calls(messages: list[Message]) -> bool:
    emitted_ids: set[str] = set()
    responded_ids: set[str] = set()
    for msg in messages:
        if msg.role == "assistant":
            for tc in msg.tool_calls:
                if tc.id:
                    emitted_ids.add(tc.id)
        elif msg.role == "tool" and msg.tool_call_id:
            if emitted_ids and msg.tool_call_id not in emitted_ids:
                return True
            responded_ids.add(msg.tool_call_id)
    if emitted_ids and not emitted_ids.issubset(responded_ids):
        return True
    return False


def _has_tool_thrashing_loop(messages: list[Message], max_repeated: int) -> bool:
    counts: dict[tuple[str, str], int] = {}
    for msg in messages:
        if msg.role != "assistant":
            continue
        for tc in msg.tool_calls:
            key = (tc.name, tc.arguments.strip())
            counts[key] = counts.get(key, 0) + 1
            if counts[key] > max_repeated:
                return True
    return False


def validate_quality(traj: CanonicalTrajectory, cfg: CleaningConfig) -> str | None:
    """Return a drop reason string if trajectory fails quality gates, else None."""
    if len(traj.messages) < cfg.min_messages:
        return "too_few_messages"

    assistant_msgs = [m for m in traj.messages if m.role == "assistant"]
    if not any(m.content.strip() or m.reasoning_content or m.tool_calls for m in assistant_msgs):
        return "no_assistant_turn"

    total_chars = sum(
        len(m.content)
        + len(m.reasoning_content or "")
        + sum(len(tc.name) + len(tc.arguments) for tc in m.tool_calls)
        for m in traj.messages
    )
    if total_chars < cfg.min_chars:
        return "too_short_chars"

    assistant_chars = sum(
        len(m.content)
        + len(m.reasoning_content or "")
        + sum(len(tc.name) + len(tc.arguments) for tc in m.tool_calls)
        for m in assistant_msgs
    )
    if assistant_chars < cfg.min_assistant_chars:
        return "too_short_assistant_chars"

    assistant_text = "\n".join(
        part
        for m in assistant_msgs
        for part in (m.reasoning_content or "", m.content)
        if part
    )
    if _has_excessive_repetition(assistant_text, cfg.repetition_ngram_size, cfg.repetition_max_ratio):
        return "excessive_repetition"

    if traj.domain == "swe":
        if cfg.require_tool_call_pairing and _has_unmatched_tool_calls(traj.messages):
            return "unmatched_tool_call_id"
        if _has_tool_thrashing_loop(traj.messages, cfg.max_repeated_tool_calls):
            return "tool_thrashing_loop"

    return None


def deduplicate_exact(trajs: list[CanonicalTrajectory]) -> list[CanonicalTrajectory]:
    """Deduplicate trajectories by content_hash, keeping first occurrence."""
    seen: set[str] = set()
    kept: list[CanonicalTrajectory] = []
    for traj in trajs:
        if traj.content_hash in seen:
            continue
        seen.add(traj.content_hash)
        kept.append(traj)
    return kept


def _word_shingles(text: str, shingle_size: int) -> set[bytes]:
    words = text.lower().split()
    if not words:
        return set()
    if len(words) < shingle_size:
        return {" ".join(words).encode("utf-8")}
    return {" ".join(words[i : i + shingle_size]).encode("utf-8") for i in range(len(words) - shingle_size + 1)}


def deduplicate_minhash(
    trajs: list[CanonicalTrajectory],
    threshold: float = 0.85,
    num_perm: int = 128,
    shingle_size: int = 5,
) -> list[CanonicalTrajectory]:
    """Near-duplicate filtering via MinHash + LSH over user/assistant word shingles."""
    if len(trajs) <= 1:
        return list(trajs)

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    shingles_by_key: dict[str, set[bytes]] = {}
    kept: list[CanonicalTrajectory] = []

    for idx, traj in enumerate(trajs):
        key = f"{idx}:{traj.trajectory_id}"
        text = " ".join(m.content for m in traj.messages if m.role in ("user", "assistant"))
        shingles = _word_shingles(text, shingle_size)
        if not shingles:
            kept.append(traj)
            continue

        mh = MinHash(num_perm=num_perm)
        for sh in shingles:
            mh.update(sh)

        candidates = lsh.query(mh)
        is_dup = False
        for cand_key in candidates:
            cand_shingles = shingles_by_key[cand_key]
            union_size = len(shingles | cand_shingles)
            if union_size > 0 and (len(shingles & cand_shingles) / union_size) >= threshold:
                is_dup = True
                break

        if is_dup:
            continue

        lsh.insert(key, mh)
        shingles_by_key[key] = shingles
        kept.append(traj)

    return kept


@dataclass
class BenchmarkIndex:
    """Held-out benchmark identifiers and word n-grams for decontamination."""

    instance_ids: set[str] = field(default_factory=set)
    ngrams: set[str] = field(default_factory=set)
    ngram_size: int = 13


def _extract_word_ngrams(text: str, ngram_size: int) -> set[str]:
    words = text.lower().split()
    if len(words) < ngram_size:
        return set()
    return {" ".join(words[i : i + ngram_size]) for i in range(len(words) - ngram_size + 1)}


def _fetch_benchmark_rows(spec: DecontamSpec, max_retries: int = 5) -> list[dict[str, Any]]:
    local_path = Path(spec.repo_or_path)
    if local_path.exists():
        if local_path.suffix == ".jsonl":
            rows = []
            with local_path.open("r", encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        rows.append(json.loads(line))
            return rows
        return json.loads(local_path.read_text(encoding="utf-8"))

    from datasets import load_dataset

    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            ds = load_dataset(spec.repo_or_path, split=spec.split)
            cols = [c for c in (spec.id_column, spec.text_column) if c in ds.column_names]
            ds = ds.select_columns(cols)
            return [dict(row) for row in ds]
        except (OSError, ConnectionError, TimeoutError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(1.0 * (2**attempt))
    assert last_err is not None
    raise last_err


def load_benchmark_reference(
    specs: list[DecontamSpec],
    cache_dir: Path | None = None,
    ngram_size: int = 13,
) -> BenchmarkIndex:
    """Load held-out benchmark instance IDs and problem-statement n-grams with local caching."""
    index = BenchmarkIndex(ngram_size=ngram_size)
    for spec in specs:
        cache_path = Path(cache_dir) / f"decontam_{spec.name}.json" if cache_dir else None
        if cache_path and cache_path.exists():
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            rows = cached.get("rows", [])
        else:
            raw_rows = _fetch_benchmark_rows(spec)
            rows = [
                {
                    "id": str(r.get(spec.id_column)) if r.get(spec.id_column) is not None else None,
                    "text": str(r.get(spec.text_column) or ""),
                }
                for r in raw_rows
            ]
            if cache_path:
                write_json_atomic(
                    {"name": spec.name, "repo_or_path": spec.repo_or_path, "rows": rows},
                    cache_path,
                )

        for entry in rows:
            if entry.get("id"):
                index.instance_ids.add(str(entry["id"]))
            text = entry.get("text") or ""
            if text:
                index.ngrams.update(_extract_word_ngrams(text, ngram_size))

    return index


def decontaminate(
    trajs: list[CanonicalTrajectory],
    bench_index: BenchmarkIndex,
    ngram_size: int = 13,
) -> tuple[list[CanonicalTrajectory], dict[str, int]]:
    """Drop trajectories matching held-out benchmark IDs or n-gram overlaps."""
    kept: list[CanonicalTrajectory] = []
    drops = {"decontam_instance_id": 0, "decontam_ngram_overlap": 0}

    for traj in trajs:
        if traj.instance_id and traj.instance_id in bench_index.instance_ids:
            drops["decontam_instance_id"] += 1
            continue
        if bench_index.ngrams:
            full_text = "\n".join(m.content for m in traj.messages if m.content)
            traj_ngrams = _extract_word_ngrams(full_text, ngram_size)
            if traj_ngrams & bench_index.ngrams:
                drops["decontam_ngram_overlap"] += 1
                continue
        kept.append(traj)

    return kept, drops


def clean_corpus(
    trajs: list[CanonicalTrajectory],
    cfg: CleaningConfig,
    bench_index: BenchmarkIndex | None = None,
) -> tuple[list[CanonicalTrajectory], dict[str, Any]]:
    """Run normalization, quality filtering, exact + near dedup, and decontamination."""
    input_count = len(trajs)
    quality_drops: dict[str, int] = {}
    quality_passed: list[CanonicalTrajectory] = []

    for traj in trajs:
        scrubbed = normalize_and_scrub(traj)
        reason = validate_quality(scrubbed, cfg)
        if reason is not None:
            quality_drops[reason] = quality_drops.get(reason, 0) + 1
            continue
        quality_passed.append(scrubbed)

    exact_deduped = deduplicate_exact(quality_passed)
    exact_drops = len(quality_passed) - len(exact_deduped)

    minhash_deduped = deduplicate_minhash(
        exact_deduped,
        threshold=cfg.minhash_threshold,
        num_perm=cfg.minhash_num_perm,
        shingle_size=cfg.minhash_shingle_size,
    )
    minhash_drops = len(exact_deduped) - len(minhash_deduped)

    if bench_index is not None:
        final_trajs, decontam_drops = decontaminate(
            minhash_deduped,
            bench_index,
            ngram_size=cfg.decontam_ngram_size,
        )
    else:
        final_trajs = minhash_deduped
        decontam_drops = {"decontam_instance_id": 0, "decontam_ngram_overlap": 0}

    stats: dict[str, Any] = {
        "input_count": input_count,
        "after_quality": len(quality_passed),
        "quality_drops": quality_drops,
        "exact_dedup_drops": exact_drops,
        "minhash_dedup_drops": minhash_drops,
        "decontam_drops": decontam_drops,
        "output_count": len(final_trajs),
    }
    return final_trajs, stats
