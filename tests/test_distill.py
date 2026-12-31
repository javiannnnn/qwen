"""Behavioral tests for DeepSeek-V4.1-Flash-1214 peak guard, RMB budget cap, and resumable distillation."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx

from data_pipeline.distill import (
    BEIJING_TZ,
    BudgetConfig,
    DistillConfig,
    PeakScheduleConfig,
    compute_rmb_cost,
    is_peak_hour,
    run_distillation,
)
from data_pipeline.schema import StorageConfig, table_to_canonical
from data_pipeline.storage import LocalShardStore


def test_deepseek_peak_hour_guard_windows_and_buffer() -> None:
    # Thursday 2026-12-31 09:30 CST (01:30 UTC) -> peak, resumes 12:05 CST
    peak_morning = datetime(2026, 12, 31, 9, 30, tzinfo=BEIJING_TZ).astimezone(timezone.utc)
    is_peak, resume = is_peak_hour(peak_morning, buffer_minutes=5)
    assert is_peak is True
    assert resume == datetime(2026, 12, 31, 12, 5, tzinfo=BEIJING_TZ).astimezone(timezone.utc)

    # Thursday 08:57 CST -> inside 5-minute safety buffer before 09:00 peak
    buffer_pre_peak = datetime(2026, 12, 31, 8, 57, tzinfo=BEIJING_TZ).astimezone(timezone.utc)
    assert is_peak_hour(buffer_pre_peak, buffer_minutes=5)[0] is True

    # Thursday 12:30 CST -> off-peak lunch window
    lunch = datetime(2026, 12, 31, 12, 30, tzinfo=BEIJING_TZ).astimezone(timezone.utc)
    assert is_peak_hour(lunch, buffer_minutes=5) == (False, None)

    # Thursday 15:00 CST (07:00 UTC) -> afternoon peak, resumes 18:05 CST
    afternoon = datetime(2026, 12, 31, 15, 0, tzinfo=BEIJING_TZ).astimezone(timezone.utc)
    is_peak_pm, resume_pm = is_peak_hour(afternoon, buffer_minutes=5)
    assert is_peak_pm is True
    assert resume_pm == datetime(2026, 12, 31, 18, 5, tzinfo=BEIJING_TZ).astimezone(timezone.utc)

    # Thursday 21:30 CST -> off-peak evening
    evening = datetime(2026, 12, 31, 21, 30, tzinfo=BEIJING_TZ).astimezone(timezone.utc)
    assert is_peak_hour(evening, buffer_minutes=5) == (False, None)

    # Saturday 10:00 CST -> off-peak weekend
    weekend = datetime(2027, 1, 2, 10, 0, tzinfo=BEIJING_TZ).astimezone(timezone.utc)
    assert is_peak_hour(weekend, buffer_minutes=5) == (False, None)

    # Friday 2027-01-01 10:00 CST -> off-peak when listed in cn_holidays_iso
    holiday = datetime(2027, 1, 1, 10, 0, tzinfo=BEIJING_TZ).astimezone(timezone.utc)
    assert is_peak_hour(holiday, buffer_minutes=5, cn_holidays_iso={"2027-01-01"}) == (False, None)


def test_rmb_budget_cap_peak_stop_and_resume(tmp_path: Path) -> None:
    # Exact RMB math check: 1M cache-hit (0.02) + 1M cache-miss (1.00) + 1M output (4.00) = 5.02 RMB
    budget = BudgetConfig(max_budget_rmb=0.10)
    assert compute_rmb_cost(1_000_000, 1_000_000, 1_000_000, budget) == 5.02

    tasks_path = tmp_path / "tasks.jsonl"
    tasks = [
        {
            "task_id": f"task-{i}",
            "domain": "swe",
            "repo": "org/repo",
            "instance_id": f"org__repo-{i}",
            "problem_statement": f"Fix bug {i} in parser.py.",
            "gold_patch": f"diff --git a/parser.py b/parser.py\n+fix {i}",
        }
        for i in range(4)
    ]
    tasks_path.write_text("\n".join(json.dumps(t) for t in tasks) + "\n", encoding="utf-8")

    api_calls = 0

    def deepseek_handler(request: httpx.Request) -> httpx.Response:
        nonlocal api_calls
        api_calls += 1
        # Each call costs: 5000 miss (0.005) + 10000 output (0.04) = 0.045 RMB
        reconstructed = {
            "messages": [
                {"role": "user", "content": f"Fix bug {api_calls}"},
                {
                    "role": "assistant",
                    "content": "diff --git a/parser.py b/parser.py\n+fixed",
                    "reasoning_content": "Checked parser.py and applied minimal fix.",
                },
            ]
        }
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": json.dumps(reconstructed)}}],
                "usage": {
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 5_000,
                    "completion_tokens": 10_000,
                },
            },
        )

    store = LocalShardStore(tmp_path / "store")
    cfg = DistillConfig(
        run_id="test-run",
        tasks_path=str(tasks_path),
        concurrency=1,
        storage=StorageConfig(backend="local", uri=str(tmp_path / "store"), shard_max_rows=10),
        budget=BudgetConfig(max_budget_rmb=0.10, max_cost_per_task_rmb=0.25),
        schedule=PeakScheduleConfig(enforce_off_peak=True, buffer_minutes=5, on_peak="stop"),
    )

    # 1. During peak hour -> stops immediately with 0 API calls
    peak_time = datetime(2026, 12, 31, 10, 0, tzinfo=BEIJING_TZ).astimezone(timezone.utc)
    res_peak = run_distillation(
        cfg,
        store=store,
        http_client=httpx.Client(transport=httpx.MockTransport(deepseek_handler)),
        api_key="test-key",
        now_fn=lambda: peak_time,
    )
    assert res_peak["stopped_reason"] == "peak_hour_guard"
    assert api_calls == 0

    # 2. During off-peak -> runs until 0.10 RMB cap (2 tasks = 0.09 RMB, 3rd = 0.135 -> stops after 3rd crosses 0.10)
    off_peak_time = datetime(2026, 12, 31, 21, 30, tzinfo=BEIJING_TZ).astimezone(timezone.utc)
    res_off = run_distillation(
        cfg,
        store=store,
        http_client=httpx.Client(transport=httpx.MockTransport(deepseek_handler)),
        api_key="test-key",
        now_fn=lambda: off_peak_time,
    )
    assert res_off["stopped_reason"] == "budget_limit_reached"
    assert res_off["run_completed"] == 3
    assert res_off["total_cost_rmb"] == 0.135
    assert api_calls == 3

    # 3. Raising budget to 0.25 RMB resumes and runs only the 1 remaining task (task-3)
    cfg.budget.max_budget_rmb = 0.25
    res_resume = run_distillation(
        cfg,
        store=store,
        http_client=httpx.Client(transport=httpx.MockTransport(deepseek_handler)),
        api_key="test-key",
        now_fn=lambda: off_peak_time + timedelta(minutes=1),
    )
    assert res_resume["stopped_reason"] == "completed"
    assert res_resume["run_completed"] == 1
    assert res_resume["total_completed"] == 4
    assert api_calls == 4

    stored = [
        t
        for tbl in store.iter_shards("distill/test-run/raw")
        for t in table_to_canonical(tbl)
    ]
    assert len(stored) == 4
