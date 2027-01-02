"""Week-3 RFT self-distillation runner and Stage B Active-Frontier telemetry logger."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from data_pipeline.schema import write_json_atomic
from rl.rollout_backend import VllmTpuRolloutBackend
from rl.sandbox import SandboxPool
from rl.schema import GSPOConfig, RLTask, RolloutRecord
from rl.train_gspo import MockRolloutBackend, RolloutBackend, ToyHybridPolicy, load_rl_tasks
import jax


def run_rft_collection(
    tasks: list[RLTask],
    backend: RolloutBackend,
    *,
    group_size: int = 4,
    telemetry_out: str | Path,
    accepted_out: str | Path,
) -> dict[str, int]:
    """Generate RFT rollouts, save passing traces, and log per-task pass/fail telemetry."""
    telemetry_path = Path(telemetry_out)
    accepted_path = Path(accepted_out)
    telemetry_path.parent.mkdir(parents=True, exist_ok=True)
    accepted_path.parent.mkdir(parents=True, exist_ok=True)

    total_rollouts = 0
    accepted_count = 0
    frontier_tasks = 0

    with (
        telemetry_path.open("w", encoding="utf-8") as tel_fh,
        accepted_path.open("w", encoding="utf-8") as acc_fh,
    ):
        for idx, task in enumerate(tasks):
            group: list[RolloutRecord] = backend.generate_group(task, group_size, step=idx)
            passes = sum(
                1
                for r in group
                if r.outcome.tests_passed and not r.reward_breakdown.test_tampered
            )
            total_rollouts += len(group)
            if 0 < passes < len(group):
                frontier_tasks += 1

            tel_fh.write(
                json.dumps(
                    {
                        "task_id": task.task_id,
                        "domain": task.domain,
                        "passes": passes,
                        "attempts": len(group),
                    },
                    sort_keys=True,
                )
                + "\n"
            )

            for rec in group:
                if rec.outcome.tests_passed and not rec.reward_breakdown.test_tampered:
                    accepted_count += 1
                    acc_fh.write(rec.model_dump_json() + "\n")

    summary = {
        "tasks": len(tasks),
        "total_rollouts": total_rollouts,
        "accepted_rollouts": accepted_count,
        "frontier_tasks": frontier_tasks,
    }
    write_json_atomic(summary, telemetry_path.with_suffix(".summary.json"))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Week-3 RFT rollout generator.")
    parser.add_argument("--config", type=Path, default=Path("configs/high_perf_training_config.yaml"))
    parser.add_argument("--tasks-path", type=Path, default=Path("data/rl/rl_prompts.jsonl"))
    parser.add_argument("--vllm-url", type=str, default=None)
    parser.add_argument("--model-name", type=str, default="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B")
    parser.add_argument("--sandbox-root", type=Path, default=Path("/tmp/rft_sandboxes"))
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--task-limit", type=int, default=100)
    parser.add_argument("--telemetry-out", type=Path, default=Path("data/rl/rft_telemetry.jsonl"))
    parser.add_argument("--accepted-out", type=Path, default=Path("data/rl/rft_accepted.jsonl"))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = GSPOConfig.from_yaml(args.config)
    tasks = load_rl_tasks(args.tasks_path, limit=args.task_limit)

    if args.dry_run or not args.vllm_url:
        policy = ToyHybridPolicy()
        params = policy.init_params(jax.random.PRNGKey(cfg.seed))
        backend: RolloutBackend = MockRolloutBackend(policy, params, cfg, seed=cfg.seed)
    else:
        pool = SandboxPool(args.sandbox_root)
        backend = VllmTpuRolloutBackend(
            base_url=args.vllm_url,
            model_name=args.model_name,
            config=cfg,
            sandbox_pool=pool,
        )

    summary = run_rft_collection(
        tasks,
        backend,
        group_size=args.group_size,
        telemetry_out=args.telemetry_out,
        accepted_out=args.accepted_out,
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
