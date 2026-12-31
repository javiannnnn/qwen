"""Peak-hour-safe, RMB-budget-guarded parallel SFT trace distillation from DeepSeek-V4.1-Flash-1214."""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from data_pipeline.schema import (
    CanonicalTrajectory,
    Message,
    StorageConfig,
    ToolCall,
    canonical_to_table,
    compute_content_hash,
)
from data_pipeline.storage import ShardStore, build_shard_store

# Beijing Time (UTC+8) fixed offset; China does not observe daylight saving time.
BEIJING_TZ = timezone(timedelta(hours=8))

# Official DeepSeek API peak windows in Beijing Time (Mon-Fri, excluding CN public holidays):
# 09:00-12:00 CST (01:00-04:00 UTC) and 14:00-18:00 CST (06:00-10:00 UTC).
PEAK_WINDOWS_CST: tuple[tuple[int, int, int, int], ...] = (
    (9, 0, 12, 0),
    (14, 0, 18, 0),
)

# Official deepseek-flash (DeepSeek-V4.1-Flash-1214) off-peak RMB rates per 1M tokens.
OFF_PEAK_RMB_PER_M_CACHE_HIT = 0.02
OFF_PEAK_RMB_PER_M_CACHE_MISS = 1.00
OFF_PEAK_RMB_PER_M_OUTPUT = 4.00

DistillMode = Literal["gold_patch_reconstruct", "direct_sft"]


class DistillTask(BaseModel):
    """Single prompt task for DeepSeek-V4.1-Flash-1214 SFT trace distillation."""

    task_id: str
    domain: str = "swe"
    repo: str | None = None
    instance_id: str | None = None
    problem_statement: str
    gold_patch: str | None = None
    test_summary: str | None = None


class BudgetConfig(BaseModel):
    """Hard RMB spend limits and DeepSeek-V4.1-Flash pricing parameters."""

    max_budget_rmb: float = 500.0
    max_cost_per_task_rmb: float = 0.50
    rmb_per_m_cache_hit: float = OFF_PEAK_RMB_PER_M_CACHE_HIT
    rmb_per_m_cache_miss: float = OFF_PEAK_RMB_PER_M_CACHE_MISS
    rmb_per_m_output: float = OFF_PEAK_RMB_PER_M_OUTPUT


class PeakScheduleConfig(BaseModel):
    """Off-peak enforcement policy to avoid 2x DeepSeek peak billing."""

    enforce_off_peak: bool = True
    buffer_minutes: int = 5
    on_peak: Literal["stop", "sleep"] = "stop"
    cn_holidays_iso: list[str] = Field(default_factory=list)


class DistillConfig(BaseModel):
    """Top-level configuration for DeepSeek-V4.1-Flash-1214 SFT distillation."""

    run_id: str = "deepseek-v4.1-flash-1214-swe"
    model: str = "deepseek-flash"
    base_url: str = "https://api.deepseek.com/v1"
    api_key_env: str = "DEEPSEEK_API_KEY"
    mode: DistillMode = "gold_patch_reconstruct"
    tasks_path: str
    thinking_enabled: bool = True
    temperature: float = 0.6
    max_tokens: int = 16384
    timeout_seconds: float = 180.0
    concurrency: int = 12
    max_retries: int = 5
    max_tasks: int | None = None
    storage: StorageConfig = Field(
        default_factory=lambda: StorageConfig(
            backend="gcs",
            uri="gs://sft-data-a8f3e4a3/deepseek-v4.1-flash-swe",
            gcp_project="project-a8f3e4a3-d406-4ffd-a01",
            shard_max_rows=25,
        )
    )
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    schedule: PeakScheduleConfig = Field(default_factory=PeakScheduleConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> DistillConfig:
        import yaml

        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw)


class UsageRecord(BaseModel):
    """Token usage and RMB cost for one API response."""

    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    completion_tokens: int = 0
    cost_rmb: float = 0.0


class BudgetLedger(BaseModel):
    """Persistent cumulative spend and token accounting across restarts."""

    total_cost_rmb: float = 0.0
    total_cache_hit_tokens: int = 0
    total_cache_miss_tokens: int = 0
    total_completion_tokens: int = 0
    completed_tasks: int = 0
    failed_tasks: int = 0
    completed_task_ids: list[str] = Field(default_factory=list)


def is_peak_hour(
    now_utc: datetime,
    *,
    buffer_minutes: int = 5,
    cn_holidays_iso: set[str] | None = None,
) -> tuple[bool, datetime | None]:
    """Return (is_peak, next_off_peak_utc) using DeepSeek Beijing Time peak windows."""
    if now_utc.tzinfo is None:
        now_utc = now_utc.replace(tzinfo=timezone.utc)
    cst = now_utc.astimezone(BEIJING_TZ)

    # Weekends (Saturday=5, Sunday=6) and declared Chinese public holidays are off-peak all day.
    if cst.weekday() >= 5:
        return False, None
    if cn_holidays_iso and cst.date().isoformat() in cn_holidays_iso:
        return False, None

    buf = timedelta(minutes=max(0, buffer_minutes))
    for start_h, start_m, end_h, end_m in PEAK_WINDOWS_CST:
        win_start = cst.replace(hour=start_h, minute=start_m, second=0, microsecond=0) - buf
        win_end = cst.replace(hour=end_h, minute=end_m, second=0, microsecond=0) + buf
        if win_start <= cst < win_end:
            return True, win_end.astimezone(timezone.utc)

    return False, None


def compute_rmb_cost(
    cache_hit_tokens: int,
    cache_miss_tokens: int,
    completion_tokens: int,
    budget: BudgetConfig,
    *,
    peak_multiplier: float = 1.0,
) -> float:
    """Compute exact RMB cost from DeepSeek API token usage counters."""
    raw = (
        (cache_hit_tokens / 1_000_000.0) * budget.rmb_per_m_cache_hit
        + (cache_miss_tokens / 1_000_000.0) * budget.rmb_per_m_cache_miss
        + (completion_tokens / 1_000_000.0) * budget.rmb_per_m_output
    )
    return round(raw * peak_multiplier, 8)


def extract_usage_from_response(
    body: dict[str, Any],
    budget: BudgetConfig,
    *,
    peak_multiplier: float = 1.0,
) -> UsageRecord:
    """Parse DeepSeek OpenAI-compatible usage payload into a typed UsageRecord."""
    usage = body.get("usage") or {}
    cache_hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    if "prompt_cache_miss_tokens" in usage and usage["prompt_cache_miss_tokens"] is not None:
        cache_miss = int(usage["prompt_cache_miss_tokens"])
    else:
        prompt_total = int(usage.get("prompt_tokens") or 0)
        cache_miss = max(0, prompt_total - cache_hit)
    completion = int(usage.get("completion_tokens") or 0)
    cost = compute_rmb_cost(
        cache_hit,
        cache_miss,
        completion,
        budget,
        peak_multiplier=peak_multiplier,
    )
    return UsageRecord(
        prompt_cache_hit_tokens=cache_hit,
        prompt_cache_miss_tokens=cache_miss,
        completion_tokens=completion,
        cost_rmb=cost,
    )


# Keep system prompts byte-identical across tasks to maximize DeepSeek KV prefix cache hits (¥0.02/1M).
GOLD_PATCH_SYSTEM_PROMPT = (
    "You are a senior software engineer producing high-signal multi-turn SWE training traces. "
    "Given a repository issue and its verified gold patch, reconstruct a concise, realistic, "
    "step-by-step debugging trajectory that discovers the root cause through targeted inspection, "
    "applies the exact minimal fix, and verifies with tests. "
    "Return a single JSON object with key 'messages': an array of OpenAI-format turns "
    "({role, content, reasoning_content, tool_calls, tool_call_id}). "
    "Never skip tests, never invent unseen outputs, and keep every tool_call_id paired."
)

DIRECT_SFT_SYSTEM_PROMPT = (
    "You are a senior software engineering, systems ML, and Google Cloud CLI expert. "
    "Solve the task with precise diagnostic reasoning, exact runnable commands or code, "
    "and verification steps. Never invent flags, file paths, or test results."
)


def build_distill_messages(task: DistillTask, mode: DistillMode) -> list[dict[str, str]]:
    """Build cache-friendly prompt messages for a distillation task."""
    if mode == "gold_patch_reconstruct":
        user_parts = [
            f"Repository: {task.repo or 'unknown'}",
            f"Instance ID: {task.instance_id or task.task_id}",
            f"Issue:\n{task.problem_statement}",
        ]
        if task.gold_patch:
            user_parts.append(f"Verified Gold Patch:\n```diff\n{task.gold_patch}\n```")
        if task.test_summary:
            user_parts.append(f"Test Verification Output:\n{task.test_summary}")
        return [
            {"role": "system", "content": GOLD_PATCH_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(user_parts)},
        ]
    return [
        {"role": "system", "content": DIRECT_SFT_SYSTEM_PROMPT},
        {"role": "user", "content": task.problem_statement},
    ]


def _response_to_trajectory(
    task: DistillTask,
    response_body: dict[str, Any],
    cfg: DistillConfig,
    usage: UsageRecord,
) -> CanonicalTrajectory:
    choice_msg = response_body["choices"][0]["message"]
    raw_content = str(choice_msg.get("content") or "")
    raw_reasoning = choice_msg.get("reasoning_content")
    reasoning_str = str(raw_reasoning).strip() if raw_reasoning else None

    messages: list[Message] = []
    if cfg.mode == "gold_patch_reconstruct":
        try:
            parsed = json.loads(raw_content)
            raw_turns = parsed.get("messages") if isinstance(parsed, dict) else None
            if isinstance(raw_turns, list) and raw_turns:
                for turn in raw_turns:
                    if not isinstance(turn, dict):
                        continue
                    role = str(turn.get("role", "")).strip().lower()
                    if role not in ("system", "user", "assistant", "tool"):
                        continue
                    tcs = [
                        ToolCall(
                            id=str(tc.get("id") or ""),
                            name=str((tc.get("function") or tc).get("name") or ""),
                            arguments=(
                                (tc.get("function") or tc).get("arguments")
                                if isinstance((tc.get("function") or tc).get("arguments"), str)
                                else json.dumps(
                                    (tc.get("function") or tc).get("arguments") or {},
                                    ensure_ascii=False,
                                    sort_keys=True,
                                )
                            ),
                        )
                        for tc in (turn.get("tool_calls") or [])
                        if isinstance(tc, dict) and ((tc.get("function") or tc).get("name"))
                    ]
                    messages.append(
                        Message(
                            role=role,  # type: ignore[arg-type]
                            content=str(turn.get("content") or ""),
                            reasoning_content=(
                                str(turn["reasoning_content"]).strip()
                                if turn.get("reasoning_content")
                                else None
                            ),
                            tool_calls=tcs,
                            tool_call_id=(
                                str(turn["tool_call_id"])
                                if turn.get("tool_call_id") is not None
                                else None
                            ),
                            name=str(turn["name"]) if turn.get("name") is not None else None,
                        )
                    )
        except json.JSONDecodeError:
            messages = []

    if not messages:
        messages = [
            Message(role="system", content=DIRECT_SFT_SYSTEM_PROMPT),
            Message(role="user", content=task.problem_statement),
            Message(
                role="assistant",
                content=raw_content,
                reasoning_content=reasoning_str,
            ),
        ]

    return CanonicalTrajectory(
        trajectory_id=f"{cfg.run_id}:{task.task_id}",
        source=cfg.run_id,
        domain=task.domain,
        repo=task.repo,
        instance_id=task.instance_id,
        messages=messages,
        resolved=True if task.gold_patch else None,
        content_hash=compute_content_hash(messages),
        metadata_json=json.dumps(
            {
                "teacher_model": cfg.model,
                "distill_mode": cfg.mode,
                "cost_rmb": usage.cost_rmb,
                "cache_hit_tokens": usage.prompt_cache_hit_tokens,
                "cache_miss_tokens": usage.prompt_cache_miss_tokens,
                "completion_tokens": usage.completion_tokens,
            },
            sort_keys=True,
        ),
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


def load_distill_tasks(path: str | Path) -> list[DistillTask]:
    """Load DistillTask items from a JSONL file."""
    tasks: list[DistillTask] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            tasks.append(DistillTask.model_validate(json.loads(stripped)))
    return tasks


def _execute_task_with_retry(
    client: httpx.Client,
    endpoint: str,
    api_key: str,
    cfg: DistillConfig,
    task: DistillTask,
    sleep_fn: Callable[[float], None],
) -> tuple[DistillTask, CanonicalTrajectory, UsageRecord]:
    payload: dict[str, Any] = {
        "model": cfg.model,
        "messages": build_distill_messages(task, cfg.mode),
        "temperature": cfg.temperature,
        "max_tokens": cfg.max_tokens,
    }
    if cfg.thinking_enabled:
        payload["thinking"] = {"type": "enabled"}
    if cfg.mode == "gold_patch_reconstruct":
        payload["response_format"] = {"type": "json_object"}

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    last_exc: Exception | None = None
    for attempt in range(max(1, cfg.max_retries)):
        try:
            resp = client.post(endpoint, headers=headers, json=payload)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_exc = httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
                if attempt + 1 < cfg.max_retries:
                    sleep_fn(min(30.0, 2.0 ** (attempt + 1)))
                    continue
            resp.raise_for_status()
            body = resp.json()
            usage = extract_usage_from_response(body, cfg.budget, peak_multiplier=1.0)
            traj = _response_to_trajectory(task, body, cfg, usage)
            return task, traj, usage
        except (httpx.TimeoutException, httpx.TransportError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt + 1 < cfg.max_retries:
                sleep_fn(min(30.0, 2.0 ** (attempt + 1)))
                continue
    assert last_exc is not None
    raise last_exc


def run_distillation(
    cfg: DistillConfig,
    *,
    store: ShardStore | None = None,
    http_client: httpx.Client | None = None,
    api_key: str | None = None,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    sleep_fn: Callable[[float], None] = time.sleep,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run peak-safe, RMB-budget-guarded parallel SFT distillation and stream shards to ShardStore."""
    tasks = load_distill_tasks(cfg.tasks_path)
    if cfg.max_tasks is not None:
        tasks = tasks[: cfg.max_tasks]

    ledger_path = f"distill/{cfg.run_id}/budget_ledger.json"
    raw_prefix = f"distill/{cfg.run_id}/raw"

    holidays = set(cfg.schedule.cn_holidays_iso)
    now_utc = now_fn()
    peak_now, next_off_peak = is_peak_hour(
        now_utc,
        buffer_minutes=cfg.schedule.buffer_minutes,
        cn_holidays_iso=holidays,
    )

    if dry_run:
        gcs_adc_ready = True
        ledger = BudgetLedger()
        output_uri = cfg.storage.uri
        try:
            active_store = store if store is not None else build_shard_store(cfg.storage)
            output_uri = active_store.root_uri
            if active_store.exists(ledger_path):
                ledger = BudgetLedger.model_validate(active_store.read_json(ledger_path))
        except RuntimeError:
            gcs_adc_ready = False

        completed_set = set(ledger.completed_task_ids)
        pending_tasks = [t for t in tasks if t.task_id not in completed_set]
        api_key_ready = bool(
            api_key
            or os.environ.get(cfg.api_key_env, "")
            or _load_dotenv_value(cfg.api_key_env)
        )
        est_cost_per_task = 0.048 if cfg.thinking_enabled else 0.014
        return {
            "dry_run": True,
            "run_id": cfg.run_id,
            "model": cfg.model,
            "output_uri": output_uri,
            "gcs_adc_ready": gcs_adc_ready,
            "api_key_ready": api_key_ready,
            "concurrency": cfg.concurrency,
            "shard_max_rows": cfg.storage.shard_max_rows,
            "now_cst": now_utc.astimezone(BEIJING_TZ).isoformat(),
            "is_peak_hour": peak_now,
            "next_off_peak_cst": (
                next_off_peak.astimezone(BEIJING_TZ).isoformat() if next_off_peak else None
            ),
            "total_tasks": len(tasks),
            "already_completed": len(completed_set),
            "pending_tasks": len(pending_tasks),
            "spent_rmb": ledger.total_cost_rmb,
            "remaining_budget_rmb": round(
                max(0.0, cfg.budget.max_budget_rmb - ledger.total_cost_rmb), 4
            ),
            "estimated_pending_cost_rmb": round(len(pending_tasks) * est_cost_per_task, 4),
        }

    active_store = store if store is not None else build_shard_store(cfg.storage)
    ledger = (
        BudgetLedger.model_validate(active_store.read_json(ledger_path))
        if active_store.exists(ledger_path)
        else BudgetLedger()
    )
    completed_set = set(ledger.completed_task_ids)
    pending_tasks = [t for t in tasks if t.task_id not in completed_set]

    resolved_key = (
        api_key
        or os.environ.get(cfg.api_key_env, "")
        or _load_dotenv_value(cfg.api_key_env)
    )
    if not resolved_key and http_client is None:
        raise RuntimeError(
            f"Missing DeepSeek API key in environment variable '{cfg.api_key_env}' or .env."
        )

    owns_client = http_client is None
    client = http_client or httpx.Client(
        timeout=cfg.timeout_seconds,
        limits=httpx.Limits(
            max_connections=max(4, cfg.concurrency * 2),
            max_keepalive_connections=max(4, cfg.concurrency),
        ),
    )
    endpoint = f"{cfg.base_url.rstrip('/')}/chat/completions"

    shard_idx = len(active_store.list_shards(raw_prefix))
    shard_buf: list[CanonicalTrajectory] = []
    stopped_reason: str | None = None
    run_completed = 0
    lock = threading.Lock()
    start_time = time.monotonic()

    def _flush_shard_and_ledger() -> None:
        nonlocal shard_buf, shard_idx
        if shard_buf:
            active_store.write_shard(raw_prefix, shard_idx, canonical_to_table(shard_buf))
            shard_idx += 1
            shard_buf = []
        active_store.write_json(ledger_path, ledger.model_dump())

    def _record_result(task: DistillTask, traj: CanonicalTrajectory, usage: UsageRecord) -> None:
        nonlocal run_completed, stopped_reason
        with lock:
            shard_buf.append(traj)
            ledger.total_cost_rmb = round(ledger.total_cost_rmb + usage.cost_rmb, 8)
            ledger.total_cache_hit_tokens += usage.prompt_cache_hit_tokens
            ledger.total_cache_miss_tokens += usage.prompt_cache_miss_tokens
            ledger.total_completion_tokens += usage.completion_tokens
            ledger.completed_tasks += 1
            ledger.completed_task_ids.append(task.task_id)
            run_completed += 1

            should_flush = len(shard_buf) >= cfg.storage.shard_max_rows
            if should_flush:
                _flush_shard_and_ledger()
                elapsed = max(1e-3, time.monotonic() - start_time)
                rate = run_completed / elapsed * 60.0
                avg_cost = ledger.total_cost_rmb / max(1, ledger.completed_tasks)
                print(
                    f"[distill] done={ledger.completed_tasks}/{len(tasks)} "
                    f"shards={shard_idx} spent={ledger.total_cost_rmb:.2f}/{cfg.budget.max_budget_rmb:.2f} RMB "
                    f"avg={avg_cost:.4f} RMB/task rate={rate:.1f}/min failed={ledger.failed_tasks}",
                    flush=True,
                )

            if ledger.total_cost_rmb >= cfg.budget.max_budget_rmb:
                stopped_reason = "budget_limit_reached"
            elif usage.cost_rmb > cfg.budget.max_cost_per_task_rmb:
                stopped_reason = "single_task_cost_limit_exceeded"

    max_workers = max(1, cfg.concurrency)
    pending_iter = iter(pending_tasks)
    in_flight: set[Future[tuple[DistillTask, CanonicalTrajectory, UsageRecord]]] = set()

    try:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            exhausted = False
            while True:
                while not exhausted and stopped_reason is None and len(in_flight) < max_workers:
                    if ledger.total_cost_rmb >= cfg.budget.max_budget_rmb:
                        stopped_reason = "budget_limit_reached"
                        break

                    if cfg.schedule.enforce_off_peak:
                        is_peak, resume_at = is_peak_hour(
                            now_fn(),
                            buffer_minutes=cfg.schedule.buffer_minutes,
                            cn_holidays_iso=holidays,
                        )
                        if is_peak:
                            if cfg.schedule.on_peak == "stop" or resume_at is None:
                                stopped_reason = "peak_hour_guard"
                                break
                            # Drain active requests and flush before sleeping through peak window.
                            if in_flight:
                                break
                            _flush_shard_and_ledger()
                            wait_seconds = max(1.0, (resume_at - now_fn()).total_seconds())
                            print(
                                f"[distill] peak window active, sleeping {wait_seconds / 60:.1f} min until off-peak",
                                flush=True,
                            )
                            sleep_fn(wait_seconds)
                            continue

                    try:
                        next_task = next(pending_iter)
                    except StopIteration:
                        exhausted = True
                        break

                    in_flight.add(
                        pool.submit(
                            _execute_task_with_retry,
                            client,
                            endpoint,
                            resolved_key,
                            cfg,
                            next_task,
                            sleep_fn,
                        )
                    )

                if not in_flight:
                    break

                done, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done:
                    try:
                        task, traj, usage = fut.result()
                        _record_result(task, traj, usage)
                    except Exception as exc:
                        with lock:
                            ledger.failed_tasks += 1
                            print(f"[distill] task error: {type(exc).__name__}: {exc}", flush=True)
    finally:
        # Flush any buffered completed trajectories together with budget_ledger.json on every exit path.
        _flush_shard_and_ledger()
        if owns_client:
            client.close()

    summary: dict[str, Any] = {
        "dry_run": False,
        "run_id": cfg.run_id,
        "model": cfg.model,
        "output_uri": active_store.root_uri,
        "run_completed": run_completed,
        "total_completed": ledger.completed_tasks,
        "failed_tasks": ledger.failed_tasks,
        "num_shards": shard_idx,
        "total_cost_rmb": ledger.total_cost_rmb,
        "remaining_budget_rmb": round(
            max(0.0, cfg.budget.max_budget_rmb - ledger.total_cost_rmb), 4
        ),
        "total_cache_hit_tokens": ledger.total_cache_hit_tokens,
        "total_cache_miss_tokens": ledger.total_cache_miss_tokens,
        "total_completion_tokens": ledger.total_completion_tokens,
        "stopped_reason": stopped_reason or "completed",
    }
    active_store.write_json(f"distill/{cfg.run_id}/summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run peak-safe, RMB-budget-guarded DeepSeek-V4.1-Flash-1214 distillation."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to distill_deepseek.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Check peak window and budget without API calls")
    parser.add_argument(
        "--wait-for-off-peak",
        action="store_true",
        help="Sleep until off-peak window instead of exiting during peak hours",
    )
    parser.add_argument(
        "--max-budget-rmb",
        type=float,
        default=None,
        help="Override hard RMB spend ceiling",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=None,
        help="Override parallel worker count",
    )
    args = parser.parse_args(argv)

    cfg = DistillConfig.from_yaml(args.config)
    if args.wait_for_off_peak:
        cfg.schedule.on_peak = "sleep"
    if args.max_budget_rmb is not None:
        cfg.budget.max_budget_rmb = args.max_budget_rmb
    if args.concurrency is not None:
        cfg.concurrency = args.concurrency

    result = run_distillation(cfg, dry_run=args.dry_run)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
