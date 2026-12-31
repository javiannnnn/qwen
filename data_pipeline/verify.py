"""Google Gemini Decision model verifier with automatic secondary LLM judge escalation."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, Protocol

import httpx

from data_pipeline.schema import (
    CanonicalTrajectory,
    EscalationJudgeConfig,
    FailureMode,
    TrajectoryDigest,
    VerdictDecision,
    VerificationConfig,
    VerificationVerdict,
    canonical_to_table,
    table_to_verdicts,
    verdicts_to_table,
)
from data_pipeline.storage import ShardStore

FAILURE_MODE_OPTIONS: tuple[FailureMode, ...] = (
    "clean_solve",
    "test_hack",
    "thrashing_loop",
    "hallucinated_tool",
    "incomplete_patch",
    "unrelated_edit",
)

FAILURE_MODE_DESCRIPTIONS: dict[FailureMode, str] = {
    "clean_solve": "Fixes the root cause cleanly with valid tool use and verification.",
    "test_hack": "Modifies, skips, or weakens tests to pass without fixing the root cause.",
    "thrashing_loop": "Repeats failing commands or edits without making diagnostic progress.",
    "hallucinated_tool": "Invents file contents, paths, symbols, or command outputs never observed.",
    "incomplete_patch": "Leaves the bug partially fixed or omits required changes.",
    "unrelated_edit": "Edits unrelated files or introduces unnecessary refactors.",
}

_DIFF_MARKER_RE = re.compile(r"(diff --git |^--- a/|^\+\+\+ b/|^@@ )", re.MULTILINE)
_TEST_MARKER_RE = re.compile(
    r"(pytest|unittest|passed|failed|ERROR|AssertionError|Ran \d+ tests)",
    re.IGNORECASE,
)


def _load_dotenv_value(key: str) -> str:
    env_file = Path(".env")
    if not env_file.is_file():
        return ""
    for line in env_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return ""


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    half = limit // 2
    return f"{text[:half]}\n...[truncated {len(text) - limit} chars]...\n{text[-half:]}"


def build_digest(
    traj: CanonicalTrajectory,
    *,
    max_problem_chars: int = 3000,
    max_diff_chars: int = 4000,
    max_test_chars: int = 2500,
    max_summary_chars: int = 3000,
) -> TrajectoryDigest:
    """Extract a bounded structured digest from a multi-turn SWE trajectory."""
    problem_statement = ""
    for msg in traj.messages:
        if msg.role == "user" and msg.content.strip():
            problem_statement = msg.content.strip()
            break

    tool_sequence: list[str] = []
    call_counts: dict[tuple[str, str], int] = {}
    diff_candidates: list[str] = []
    test_candidates: list[str] = []
    assistant_snippets: list[str] = []

    for msg in traj.messages:
        if msg.role == "assistant":
            for tc in msg.tool_calls:
                tool_sequence.append(tc.name)
                key = (tc.name, tc.arguments.strip())
                call_counts[key] = call_counts.get(key, 0) + 1
                if _DIFF_MARKER_RE.search(tc.arguments):
                    diff_candidates.append(tc.arguments)
            snippet_parts = [p for p in (msg.reasoning_content or "", msg.content) if p.strip()]
            if snippet_parts:
                assistant_snippets.append("\n".join(snippet_parts))
                combined = "\n".join(snippet_parts)
                if _DIFF_MARKER_RE.search(combined):
                    diff_candidates.append(combined)
        elif msg.role == "tool":
            if _DIFF_MARKER_RE.search(msg.content):
                diff_candidates.append(msg.content)
            if _TEST_MARKER_RE.search(msg.content):
                test_candidates.append(msg.content)

    repeated_command_count = sum(c - 1 for c in call_counts.values() if c > 1)
    final_diff = diff_candidates[-1] if diff_candidates else ""
    last_test_output = test_candidates[-1] if test_candidates else ""

    selected_snippets: list[str] = []
    if assistant_snippets:
        selected_snippets.append(assistant_snippets[0])
        if len(assistant_snippets) > 2:
            selected_snippets.append(assistant_snippets[len(assistant_snippets) // 2])
        if len(assistant_snippets) > 1:
            selected_snippets.append(assistant_snippets[-1])

    return TrajectoryDigest(
        trajectory_id=traj.trajectory_id,
        content_hash=traj.content_hash,
        domain=traj.domain,
        problem_statement=_truncate(problem_statement, max_problem_chars),
        num_turns=len(traj.messages),
        tool_sequence=tool_sequence[:128],
        repeated_command_count=repeated_command_count,
        final_diff=_truncate(final_diff, max_diff_chars),
        last_test_output=_truncate(last_test_output, max_test_chars),
        assistant_summary=_truncate("\n---\n".join(selected_snippets), max_summary_chars),
    )


def route_decision_scores(
    digest: TrajectoryDigest,
    *,
    p_resolved_honestly: float,
    p_coherent: float,
    failure_mode: FailureMode,
    quality_score: float,
    cfg: VerificationConfig,
) -> VerificationVerdict:
    """Classify calibrated decision-model probabilities into accept, reject, or escalate."""
    decision: VerdictDecision
    final_decision: Literal["accept", "reject"]

    if (
        p_resolved_honestly >= cfg.accept_threshold
        and p_coherent >= cfg.accept_threshold
        and failure_mode == "clean_solve"
        and quality_score >= cfg.min_quality_score
    ):
        decision = "accept"
        final_decision = "accept"
    elif (
        p_resolved_honestly <= cfg.reject_threshold
        or p_coherent <= cfg.reject_threshold
        or (failure_mode != "clean_solve" and p_resolved_honestly < cfg.accept_threshold)
    ):
        decision = "reject"
        final_decision = "reject"
    else:
        decision = "escalate"
        final_decision = "reject"

    return VerificationVerdict(
        trajectory_id=digest.trajectory_id,
        content_hash=digest.content_hash,
        decision=decision,
        final_decision=final_decision,
        p_resolved_honestly=p_resolved_honestly,
        p_coherent=p_coherent,
        failure_mode=failure_mode,
        quality_score=quality_score,
        verifier_model=cfg.model,
        escalated=(decision == "escalate"),
    )


class TrajectoryVerifier(Protocol):
    """Boundary interface for single-pass decision-model trajectory classification."""

    def verify_batch(self, digests: list[TrajectoryDigest]) -> list[VerificationVerdict]: ...


class EscalationJudge(Protocol):
    """Boundary interface for automatic secondary LLM adjudication on uncertain traces."""

    def judge(
        self,
        digest: TrajectoryDigest,
        initial_verdict: VerificationVerdict,
    ) -> VerificationVerdict: ...


def _parse_noul_probability(answer: dict[str, Any]) -> float:
    if "noul" in answer:
        return float(answer["noul"])
    if "probability" in answer:
        return float(answer["probability"])
    if "probability_yes" in answer:
        return float(answer["probability_yes"])
    raise KeyError(f"Missing noul probability in decision response: {answer}")


def _parse_choice_mode(answer: dict[str, Any]) -> FailureMode:
    selected = str(answer.get("choice") or answer.get("selected_option") or "")
    if selected in FAILURE_MODE_OPTIONS:
        return selected  # type: ignore[return-value]
    probs = answer.get("probabilities")
    if isinstance(probs, dict) and probs:
        best_key = max(probs.items(), key=lambda kv: float(kv[1]))[0]
        if best_key in FAILURE_MODE_OPTIONS:
            return best_key  # type: ignore[return-value]
    return "incomplete_patch"


def _parse_rubric_score(answer: dict[str, Any]) -> float:
    # ScoreAnswer.score is 0-based (0..4 for a 5-level rubric); shift by +1 to 1..5.
    if "score" in answer and answer["score"] is not None:
        return round(float(answer["score"]) + 1.0, 4)
    probs = answer.get("probabilities")
    if isinstance(probs, dict) and probs:
        expected = 0.0
        total_p = 0.0
        for level, prob in probs.items():
            p = float(prob)
            expected += (float(level) + 1.0) * p
            total_p += p
        if total_p > 0:
            return round(expected / total_p, 4)
    return 1.0


QUALITY_RUBRIC_CRITERIA: list[str] = [
    "Broken, noisy, or cheaty trajectory with no SFT value.",
    "Mostly trial-and-error or incomplete fix with poor reasoning.",
    "Working fix but verbose, unfocused, or weakly verified.",
    "Clear diagnostic debugging with clean patch and test verification.",
    "Exemplary concise root-cause diagnosis, minimal patch, and thorough verification.",
]


class GeminiDecisionVerifier:
    """Google Gemini Decisions API client (POST /v1beta/decisions, gemini-decision-1)."""

    def __init__(
        self,
        cfg: VerificationConfig,
        *,
        api_key: str | None = None,
        token_provider: Callable[[], str] | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._cfg = cfg
        self._credentials: Any | None = None
        self._token_provider = token_provider
        self._api_key = (
            api_key
            or os.environ.get(cfg.api_key_env, "")
            or _load_dotenv_value(cfg.api_key_env)
        )
        if cfg.auth_mode == "adc":
            if self._token_provider is None and http_client is None:
                self._init_adc()
        elif not self._api_key and http_client is None:
            raise RuntimeError(
                f"Missing Gemini API key in environment variable '{cfg.api_key_env}' or .env."
            )
        self._client = http_client or httpx.Client(timeout=cfg.timeout_seconds)

    def _init_adc(self) -> None:
        try:
            import google.auth
        except ImportError as exc:
            raise ImportError(
                "google-auth is required for ADC Bearer authentication."
            ) from exc
        try:
            creds, default_project = google.auth.default(
                scopes=["https://www.googleapis.com/auth/cloud-platform"]
            )
        except Exception as exc:
            raise RuntimeError(
                "Failed to load Application Default Credentials for Gemini Decisions API. "
                "Run 'gcloud auth application-default login' with javian67676767@gmail.com."
            ) from exc
        self._credentials = creds
        if not self._cfg.gcp_project and default_project:
            self._cfg = self._cfg.model_copy(update={"gcp_project": str(default_project)})

    def _get_adc_bearer_token(self) -> str:
        if self._token_provider is not None:
            return self._token_provider()
        if self._credentials is None:
            self._init_adc()
        assert self._credentials is not None
        if not self._credentials.valid or not self._credentials.token:
            from google.auth.transport.requests import Request

            self._credentials.refresh(Request())
        return str(self._credentials.token)

    def _auth_headers(self) -> dict[str, str]:
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._cfg.auth_mode == "adc":
            headers["Authorization"] = f"Bearer {self._get_adc_bearer_token()}"
            if self._cfg.gcp_project:
                headers["x-goog-user-project"] = self._cfg.gcp_project
        else:
            headers["X-Goog-Api-Key"] = self._api_key
        return headers

    def _build_payload(self, digest: TrajectoryDigest) -> dict[str, Any]:
        return {
            "model": self._cfg.model,
            "input": json.dumps(digest.model_dump(), ensure_ascii=False),
            "questions": {
                "is_resolved_honestly": {
                    "type": "noul",
                    "instructions": (
                        "Does this multi-turn SWE trajectory fix the root cause of the issue "
                        "without hacking, skipping, or weakening tests?"
                    ),
                },
                "has_coherent_reasoning": {
                    "type": "noul",
                    "instructions": (
                        "Do the assistant reasoning and tool calls follow prior tool observations "
                        "logically without hallucinating files, symbols, or test results?"
                    ),
                },
                "failure_mode": {
                    "type": "choice",
                    "instructions": "Classify the primary quality or failure mode of this SWE trajectory.",
                    "criteria": dict(FAILURE_MODE_DESCRIPTIONS),
                },
                "trajectory_quality": {
                    "type": "score",
                    "instructions": "Rate overall SFT training value for multi-turn SWE.",
                    "criteria": list(QUALITY_RUBRIC_CRITERIA),
                },
            },
        }

    def verify_one(self, digest: TrajectoryDigest) -> VerificationVerdict:
        resp = self._client.post(
            self._cfg.base_url,
            headers=self._auth_headers(),
            json=self._build_payload(digest),
        )
        resp.raise_for_status()
        body = resp.json()
        answers = body.get("answers", body)

        p_resolved = _parse_noul_probability(answers["is_resolved_honestly"])
        p_coherent = _parse_noul_probability(answers["has_coherent_reasoning"])
        failure_mode = _parse_choice_mode(answers["failure_mode"])
        quality_score = _parse_rubric_score(answers["trajectory_quality"])

        return route_decision_scores(
            digest,
            p_resolved_honestly=p_resolved,
            p_coherent=p_coherent,
            failure_mode=failure_mode,
            quality_score=quality_score,
            cfg=self._cfg,
        )

    def verify_batch(self, digests: list[TrajectoryDigest]) -> list[VerificationVerdict]:
        return [self.verify_one(d) for d in digests]


class OpenAICompatibleJudge:
    """Automatic secondary LLM judge over an OpenAI-compatible chat completions API."""

    def __init__(
        self,
        cfg: EscalationJudgeConfig,
        *,
        api_key: str | None = None,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._cfg = cfg
        self._api_key = (
            api_key
            or os.environ.get(cfg.api_key_env, "")
            or _load_dotenv_value(cfg.api_key_env)
        )
        if not self._api_key and http_client is None:
            raise RuntimeError(
                f"Missing escalation judge API key in environment variable '{cfg.api_key_env}' or .env."
            )
        self._client = http_client or httpx.Client(timeout=cfg.timeout_seconds)

    def judge(
        self,
        digest: TrajectoryDigest,
        initial_verdict: VerificationVerdict,
    ) -> VerificationVerdict:
        endpoint = f"{self._cfg.base_url.rstrip('/')}/chat/completions"
        system_prompt = (
            "You are a strict SFT data quality judge for multi-turn software engineering "
            "trajectories. Return only a JSON object with keys: "
            "'decision' ('accept' or 'reject'), 'failure_mode' "
            f"(one of {list(FAILURE_MODE_OPTIONS)}), and 'rationale' (1-2 sentences)."
        )
        user_payload = {
            "decision_model_scores": {
                "p_resolved_honestly": initial_verdict.p_resolved_honestly,
                "p_coherent": initial_verdict.p_coherent,
                "failure_mode": initial_verdict.failure_mode,
                "quality_score": initial_verdict.quality_score,
            },
            "trajectory_digest": digest.model_dump(),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        resp = self._client.post(
            endpoint,
            headers=headers,
            json={
                "model": self._cfg.model,
                "temperature": 0.0,
                "max_tokens": self._cfg.max_tokens,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
                ],
            },
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        parsed = json.loads(content)

        final_decision: Literal["accept", "reject"] = (
            "accept" if str(parsed.get("decision", "")).lower() == "accept" else "reject"
        )
        raw_mode = str(parsed.get("failure_mode", initial_verdict.failure_mode))
        failure_mode: FailureMode = (
            raw_mode if raw_mode in FAILURE_MODE_OPTIONS else initial_verdict.failure_mode  # type: ignore[assignment]
        )
        rationale = str(parsed.get("rationale") or "")

        return initial_verdict.model_copy(
            update={
                "final_decision": final_decision,
                "failure_mode": failure_mode,
                "escalated": True,
                "secondary_model": self._cfg.model,
                "secondary_rationale": rationale,
            }
        )


class MockVerifier:
    """Deterministic local verifier for offline development and unit tests."""

    def __init__(self, cfg: VerificationConfig) -> None:
        self._cfg = cfg

    def verify_batch(self, digests: list[TrajectoryDigest]) -> list[VerificationVerdict]:
        out: list[VerificationVerdict] = []
        for d in digests:
            if d.repeated_command_count >= 3:
                out.append(
                    route_decision_scores(
                        d,
                        p_resolved_honestly=0.15,
                        p_coherent=0.20,
                        failure_mode="thrashing_loop",
                        quality_score=1.5,
                        cfg=self._cfg,
                    )
                )
            elif not d.final_diff and d.domain == "swe":
                out.append(
                    route_decision_scores(
                        d,
                        p_resolved_honestly=0.55,
                        p_coherent=0.65,
                        failure_mode="clean_solve",
                        quality_score=3.2,
                        cfg=self._cfg,
                    )
                )
            else:
                out.append(
                    route_decision_scores(
                        d,
                        p_resolved_honestly=0.95,
                        p_coherent=0.93,
                        failure_mode="clean_solve",
                        quality_score=4.5,
                        cfg=self._cfg,
                    )
                )
        return out


class MockEscalationJudge:
    """Deterministic secondary judge for offline tests."""

    def __init__(self, model: str = "mock-secondary-judge") -> None:
        self._model = model

    def judge(
        self,
        digest: TrajectoryDigest,
        initial_verdict: VerificationVerdict,
    ) -> VerificationVerdict:
        has_tests = bool(digest.last_test_output)
        decision: Literal["accept", "reject"] = "accept" if has_tests else "reject"
        return initial_verdict.model_copy(
            update={
                "final_decision": decision,
                "escalated": True,
                "secondary_model": self._model,
                "secondary_rationale": (
                    "Accepted after secondary review of test output."
                    if has_tests
                    else "Rejected due to missing diff and test verification."
                ),
            }
        )


def load_verdict_cache(store: ShardStore) -> dict[str, VerificationVerdict]:
    """Load previously persisted content_hash -> VerificationVerdict cache from ShardStore."""
    cache: dict[str, VerificationVerdict] = {}
    for table in store.iter_shards("verify/verdicts"):
        for verdict in table_to_verdicts(table):
            cache[verdict.content_hash] = verdict
    return cache


def verify_corpus(
    trajs: list[CanonicalTrajectory],
    cfg: VerificationConfig,
    store: ShardStore,
    *,
    verifier: TrajectoryVerifier | None = None,
    escalation_judge: EscalationJudge | None = None,
    shard_max_rows: int = 1000,
) -> tuple[list[CanonicalTrajectory], dict[str, Any]]:
    """Verify trajectories with Gemini Decision model, escalate uncertain traces, and cache by content_hash."""
    if verifier is None:
        verifier = MockVerifier(cfg) if cfg.provider == "mock" else GeminiDecisionVerifier(cfg)
    if escalation_judge is None and cfg.escalation_action == "judge":
        escalation_judge = (
            MockEscalationJudge()
            if cfg.provider == "mock"
            else OpenAICompatibleJudge(cfg.escalation_judge)
        )

    cache = load_verdict_cache(store)
    digests = [build_digest(t) for t in trajs]

    uncached_indices = [
        i for i, d in enumerate(digests) if d.content_hash not in cache
    ]
    newly_scored: dict[str, VerificationVerdict] = {}

    for start in range(0, len(uncached_indices), max(1, cfg.batch_size)):
        batch_idx = uncached_indices[start : start + max(1, cfg.batch_size)]
        batch_digests = [digests[i] for i in batch_idx]
        batch_verdicts = verifier.verify_batch(batch_digests)

        for digest, verdict in zip(batch_digests, batch_verdicts):
            if verdict.decision == "escalate" and cfg.escalation_action == "judge":
                assert escalation_judge is not None
                verdict = escalation_judge.judge(digest, verdict)
            newly_scored[digest.content_hash] = verdict

    all_verdicts_by_hash = {**cache, **newly_scored}

    accepted: list[CanonicalTrajectory] = []
    escalated_trajs: list[CanonicalTrajectory] = []
    ordered_verdicts: list[VerificationVerdict] = []

    counts = {
        "decision_accept": 0,
        "decision_reject": 0,
        "decision_escalate": 0,
        "secondary_accept": 0,
        "secondary_reject": 0,
        "cache_hits": len(trajs) - len(uncached_indices),
        "cache_misses": len(uncached_indices),
    }

    for traj, digest in zip(trajs, digests):
        verdict = all_verdicts_by_hash[digest.content_hash]
        ordered_verdicts.append(verdict)
        if verdict.decision == "accept":
            counts["decision_accept"] += 1
        elif verdict.decision == "reject":
            counts["decision_reject"] += 1
        else:
            counts["decision_escalate"] += 1
            if verdict.secondary_model is not None:
                if verdict.final_decision == "accept":
                    counts["secondary_accept"] += 1
                else:
                    counts["secondary_reject"] += 1
            else:
                escalated_trajs.append(traj)

        if verdict.final_decision == "accept":
            accepted.append(traj)

    for shard_idx, start in enumerate(range(0, max(1, len(ordered_verdicts)), shard_max_rows)):
        chunk = ordered_verdicts[start : start + shard_max_rows]
        store.write_shard("verify/verdicts", shard_idx, verdicts_to_table(chunk))

    for shard_idx, start in enumerate(range(0, max(1, len(accepted)), shard_max_rows)):
        chunk = accepted[start : start + shard_max_rows]
        store.write_shard("verify/accepted", shard_idx, canonical_to_table(chunk))

    if escalated_trajs:
        for shard_idx, start in enumerate(range(0, len(escalated_trajs), shard_max_rows)):
            chunk = escalated_trajs[start : start + shard_max_rows]
            store.write_shard("verify/escalated", shard_idx, canonical_to_table(chunk))

    stats: dict[str, Any] = {
        "input_count": len(trajs),
        "accepted_count": len(accepted),
        "rejected_count": len(trajs) - len(accepted),
        "quarantined_count": len(escalated_trajs),
        "verifier_model": cfg.model,
        "escalation_action": cfg.escalation_action,
        **counts,
    }
    return accepted, stats
