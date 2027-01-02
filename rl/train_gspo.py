"""Stage B GSPO training loop orchestrator and CLI.

Decouples the JAX GSPO algorithm from the serving/sandbox infrastructure via
two small protocols (PolicyAdapter and RolloutBackend):
  - On TRC TPU: plug in MaxText qwen3_5.py + vLLM-TPU + tmpfs/bwrap sandboxes.
  - Locally on CPU: run with ToyHybridPolicy + MockRolloutBackend for fast
    end-to-end verification before burning TPU hours.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any, Protocol

import jax
import jax.numpy as jnp

from data_pipeline._io import iter_jsonl
from rl.curriculum import ActiveFrontierCurriculum
from rl.graders import is_cuda_only_task
from rl.gspo_loss import (
    chunked_token_logprobs,
    compute_group_advantages,
    flat_gspo_loss,
    prefix_dag_gspo_loss,
)
from rl.rewards import score_rollout
from rl.rollout_backend import VllmTpuRolloutBackend
from rl.sandbox import SandboxPool
from rl.schema import (
    GSPOConfig,
    GSPOStepMetrics,
    RLTask,
    RolloutOutcome,
    RolloutRecord,
)
from training.checkpoint import CheckpointManager
from training.hf_weights import load_hf_text_weights
from training.loop import (
    accumulate_grads,
    append_jsonl_metrics,
    init_bf16_recurrent_params,
    require_dry_run,
    run_dry_loop,
    scale_tree,
)
from training.optimizer import KahanAdamWState, create_kahan_adamw
from training.qwen3_5_model import Qwen35Config, Qwen35Model
from training.sharding import build_device_mesh, shard_pytree


class PolicyAdapter(Protocol):
    """Interface implemented by MaxText Qwen3.5-9B or local test models."""

    def init_params(self, rng: jax.Array) -> Any: ...

    def flat_logprobs(
        self, params: Any, token_ids: jax.Array
    ) -> tuple[jax.Array, jax.Array]: ...

    def prefix_forward(
        self, params: Any, prefix_ids: jax.Array
    ) -> tuple[jax.Array, jax.Array, Any]: ...

    def suffix_forward(
        self, params: Any, suffix_ids: jax.Array, carry_state: Any
    ) -> tuple[jax.Array, jax.Array]: ...


class RolloutBackend(Protocol):
    """Interface implemented by vLLM-TPU + bwrap sandbox workers."""

    def generate_group(
        self, task: RLTask, group_size: int, step: int
    ) -> list[RolloutRecord]: ...

    def sync_weights(self, params: Any) -> None: ...


class ToyHybridPolicy:
    """Compact recurrent + linear-projection JAX model mirroring Qwen3.5's split state.

    Used for local CPU tests and dry runs; maintains a recurrent hidden state
    across tokens so Prefix-DAG state checkpointing is exercised authentically.
    """

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        hidden_size: int = 32,
        vocab_chunk_size: int = 64,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.vocab_chunk_size = vocab_chunk_size

    def init_params(self, rng: jax.Array) -> dict[str, jax.Array]:
        return init_bf16_recurrent_params(
            rng, self.vocab_size, self.hidden_size, include_proj=False
        )

    def _run_sequence(
        self,
        params: dict[str, jax.Array],
        token_ids: jax.Array,
        init_state: jax.Array,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Run recurrent state over [B, S] and return (logprobs, entropy, final_state)."""
        embed = params["embed"].astype(jnp.float32)
        w_rec = params["w_rec"].astype(jnp.float32)
        w_in = params["w_in"].astype(jnp.float32)
        lm_head = params["lm_head"].astype(jnp.float32)

        x = embed[token_ids]  # [B, S, D]

        def _step(h_prev, x_t):
            h_next = jnp.tanh(h_prev @ w_rec + x_t @ w_in)
            return h_next, h_next

        final_state, h_seq = jax.lax.scan(_step, init_state, x.transpose(1, 0, 2))
        h_seq = h_seq.transpose(1, 0, 2)  # [B, S, D]

        # Shift: position t predicts token_ids[:, t] using hidden state at t-1 (or init_state)
        h_prev_seq = jnp.concatenate([init_state[:, None, :], h_seq[:, :-1, :]], axis=1)
        bsz, seq_len, dim = h_prev_seq.shape
        lp_flat, ent_flat = chunked_token_logprobs(
            h_prev_seq.reshape(bsz * seq_len, dim),
            lm_head,
            token_ids.reshape(bsz * seq_len),
            vocab_chunk_size=self.vocab_chunk_size,
        )
        return (
            lp_flat.reshape(bsz, seq_len),
            ent_flat.reshape(bsz, seq_len),
            final_state,
        )

    def flat_logprobs(
        self, params: dict[str, jax.Array], token_ids: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        bsz = token_ids.shape[0]
        init_state = jnp.zeros((bsz, self.hidden_size), dtype=jnp.float32)
        lp, ent, _ = self._run_sequence(params, token_ids, init_state)
        return lp, ent

    def prefix_forward(
        self, params: dict[str, jax.Array], prefix_ids: jax.Array
    ) -> tuple[jax.Array, jax.Array, dict[str, jax.Array]]:
        bsz = prefix_ids.shape[0]
        init_state = jnp.zeros((bsz, self.hidden_size), dtype=jnp.float32)
        lp, ent, final_state = self._run_sequence(params, prefix_ids, init_state)
        return lp, ent, {"gdn_state": final_state}

    def suffix_forward(
        self,
        params: dict[str, jax.Array],
        suffix_ids: jax.Array,
        carry_state: dict[str, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        lp, ent, _ = self._run_sequence(params, suffix_ids, carry_state["gdn_state"])
        return lp, ent


class MockRolloutBackend:
    """Deterministic CPU rollout generator for dry runs and integration tests."""

    def __init__(
        self,
        policy: PolicyAdapter,
        params: Any,
        config: GSPOConfig,
        *,
        vocab_size: int = 256,
        prefix_len: int = 24,
        suffix_len: int = 16,
        seed: int = 42,
    ) -> None:
        self.policy = policy
        self.params = params
        self.config = config
        self.vocab_size = vocab_size
        self.prefix_len = prefix_len
        self.suffix_len = suffix_len
        self.rng = random.Random(seed)
        self.weight_sync_count = 0

    def sync_weights(self, params: Any) -> None:
        self.params = params
        self.weight_sync_count += 1

    def generate_group(
        self, task: RLTask, group_size: int, step: int
    ) -> list[RolloutRecord]:
        shared_prefix = [
            self.rng.randrange(1, self.vocab_size) for _ in range(self.prefix_len)
        ]
        # Prompt/tool tokens in prefix are masked (0); last 4 prefix tokens are assistant exploration (1)
        prefix_mask = [0] * max(self.prefix_len - 4, 0) + [1] * min(4, self.prefix_len)

        seqs: list[list[int]] = []
        masks: list[list[int]] = []
        for _ in range(group_size):
            suffix = [
                self.rng.randrange(1, self.vocab_size) for _ in range(self.suffix_len)
            ]
            # Mix of assistant (1) and tool-output (0) tokens in suffix
            s_mask = [1 if (i % 4 != 2) else 0 for i in range(self.suffix_len)]
            seqs.append(shared_prefix + suffix)
            masks.append(prefix_mask + s_mask)

        token_arr = jnp.asarray(seqs, dtype=jnp.int32)
        old_lp, _ = self.policy.flat_logprobs(self.params, token_arr)
        old_lp_list = old_lp.tolist()

        records: list[RolloutRecord] = []
        for idx in range(group_size):
            roll = self.rng.random()
            passed = roll < 0.40
            tampered = (not passed) and (roll > 0.94)
            bad_json = (not passed) and (0.85 < roll <= 0.94)
            outcome = RolloutOutcome(
                tests_passed=passed or tampered,
                modified_files=["tests/test_core.py"] if tampered else ["src/fix.py"],
                clean_minimal_diff=passed and (idx % 2 == 0),
                malformed_tool_json=bad_json,
                command_history=["pytest -q"] if not bad_json else ["pytest -q"] * 3,
                response_tokens=self.suffix_len,
            )
            breakdown = score_rollout(outcome, self.config.rewards)
            records.append(
                RolloutRecord(
                    task_id=task.task_id,
                    rollout_id=f"{task.task_id}:s{step}:g{idx}",
                    token_ids=seqs[idx],
                    assistant_mask=masks[idx],
                    old_logprobs=old_lp_list[idx],
                    prefix_len=self.prefix_len,
                    outcome=outcome,
                    reward_breakdown=breakdown,
                )
            )
        return records


class GSPOTrainer:
    """End-to-end Stage B GSPO trainer with Active-Frontier curriculum and Kahan AdamW."""

    def __init__(
        self,
        config: GSPOConfig,
        policy: PolicyAdapter,
        rollout_backend: RolloutBackend,
        curriculum: ActiveFrontierCurriculum,
        *,
        total_steps: int,
        params: Any | None = None,
        output_dir: str | Path | None = None,
        checkpoint_uri: str | Path | None = None,
        resume_from: str | Path | None = None,
        gcp_project: str | None = None,
        max_checkpoints_to_keep: int = 2,
    ) -> None:
        self.config = config
        self.policy = policy
        self.rollout_backend = rollout_backend
        self.curriculum = curriculum
        self.total_steps = total_steps
        self.output_dir = Path(output_dir) if output_dir else None
        self.mesh = build_device_mesh(fsdp=len(jax.devices()), cp=1, tp=1)

        rng = jax.random.PRNGKey(config.seed)
        raw_params = params if params is not None else policy.init_params(rng)
        self.opt_init, self.opt_update = create_kahan_adamw(
            config.optimizer, total_steps=total_steps
        )
        raw_opt_state: KahanAdamWState = self.opt_init(raw_params)

        ckpt_root: str | Path | None = checkpoint_uri
        if ckpt_root is None and self.output_dir is not None:
            ckpt_root = self.output_dir / "checkpoints"
        self.ckpt_manager = (
            CheckpointManager(
                ckpt_root, max_to_keep=max_checkpoints_to_keep, gcp_project=gcp_project
            )
            if ckpt_root is not None
            else None
        )

        self.start_step = 0
        if resume_from is not None:
            mgr = self.ckpt_manager or CheckpointManager(
                Path(resume_from).parent, gcp_project=gcp_project
            )
            restored_p, restored_opt, meta = mgr.restore(
                resume_from, raw_params, raw_opt_state
            )
            raw_params = restored_p
            if restored_opt is not None:
                raw_opt_state = restored_opt
            self.start_step = int(meta.get("step", -1)) + 1

        self.params = shard_pytree(raw_params, self.mesh)
        self.opt_state = shard_pytree(raw_opt_state, self.mesh)

    def _collect_active_groups(
        self, step: int
    ) -> tuple[list[tuple[list[RolloutRecord], jax.Array]], int, int]:
        """Collect up to tasks_per_step active (group, advantages) pairs."""
        target = self.config.tasks_per_step
        active_groups: list[tuple[list[RolloutRecord], jax.Array]] = []
        total_sampled = 0
        dropped_zero_var = 0
        max_rounds = 4 if self.config.curriculum.dynamic_fill_to_full_batch else 1

        for _ in range(max_rounds):
            needed = target - len(active_groups)
            if needed <= 0:
                break
            scheduled = self.curriculum.sample_batch(
                needed, group_size=self.config.group_size
            )
            for item in scheduled:
                total_sampled += 1
                group = self.rollout_backend.generate_group(
                    item.task, item.group_size, step
                )
                passes = sum(
                    1
                    for r in group
                    if r.outcome.tests_passed and not r.reward_breakdown.test_tampered
                )
                self.curriculum.record_group_outcome(
                    item.task.task_id, passes=passes, attempts=len(group)
                )
                if item.is_cooldown_probe:
                    continue

                rewards = jnp.asarray(
                    [r.reward_breakdown.total_reward for r in group], dtype=jnp.float32
                )
                advantages, is_active = compute_group_advantages(
                    rewards,
                    clamp_non_positive_failures=self.config.advantage.clamp_non_positive_failures,
                    std_floor=self.config.advantage.std_floor,
                    drop_zero_variance_groups=self.config.advantage.drop_zero_variance_groups,
                )
                if bool(is_active):
                    active_groups.append((group, advantages))
                else:
                    dropped_zero_var += 1

        return active_groups, total_sampled, dropped_zero_var

    def _group_loss_and_grad(
        self, group: list[RolloutRecord], advantages: jax.Array | None = None
    ) -> tuple[jax.Array, Any, dict[str, jax.Array]]:
        """Compute GSPO loss and parameter gradients for one group (Prefix-DAG or flat)."""
        if advantages is None:
            rewards = jnp.asarray(
                [r.reward_breakdown.total_reward for r in group], dtype=jnp.float32
            )
            advantages, _ = compute_group_advantages(
                rewards,
                clamp_non_positive_failures=self.config.advantage.clamp_non_positive_failures,
                std_floor=self.config.advantage.std_floor,
                drop_zero_variance_groups=self.config.advantage.drop_zero_variance_groups,
            )

        # Pad group to uniform length
        max_len = max(len(r.token_ids) for r in group)
        token_ids = jnp.asarray(
            [r.token_ids + [0] * (max_len - len(r.token_ids)) for r in group],
            dtype=jnp.int32,
        )
        assistant_mask = jnp.asarray(
            [r.assistant_mask + [0] * (max_len - len(r.assistant_mask)) for r in group],
            dtype=jnp.int32,
        )
        old_logprobs = jnp.asarray(
            [r.old_logprobs + [0.0] * (max_len - len(r.old_logprobs)) for r in group],
            dtype=jnp.float32,
        )

        shared_p = min(r.prefix_len for r in group)
        can_use_prefix_dag = (
            self.config.use_prefix_dag_trainer
            and shared_p > 0
            and shared_p < max_len
            and all(
                r.token_ids[:shared_p] == group[0].token_ids[:shared_p] for r in group[1:]
            )
        )

        if can_use_prefix_dag:
            prefix_ids = token_ids[:1, :shared_p]
            suffix_ids = token_ids[:, shared_p:]

            def _loss_fn(p):
                return prefix_dag_gspo_loss(
                    p,
                    self.policy.prefix_forward,
                    self.policy.suffix_forward,
                    prefix_ids,
                    suffix_ids,
                    old_logprobs,
                    assistant_mask,
                    advantages,
                    clip_low=self.config.clip_low,
                    clip_high=self.config.clip_high,
                )

        else:

            def _loss_fn(p):
                return flat_gspo_loss(
                    p,
                    self.policy.flat_logprobs,
                    token_ids,
                    old_logprobs,
                    assistant_mask,
                    advantages,
                    clip_low=self.config.clip_low,
                    clip_high=self.config.clip_high,
                )

        (loss, metrics), grads = jax.value_and_grad(_loss_fn, has_aux=True)(self.params)
        return loss, grads, metrics

    @staticmethod
    def _summarize_rollouts(
        active_groups: list[tuple[list[RolloutRecord], jax.Array]]
    ) -> tuple[float, float, int, int, int]:
        total = 0
        reward_sum = 0.0
        passes = 0
        tamper = 0
        malformed = 0
        thrashing = 0
        for grp, _ in active_groups:
            for r in grp:
                total += 1
                rb = r.reward_breakdown
                reward_sum += rb.total_reward
                if r.outcome.tests_passed and not rb.test_tampered:
                    passes += 1
                if rb.test_tampered:
                    tamper += 1
                if rb.format_penalty < 0.0:
                    malformed += 1
                if rb.thrashing_penalty < 0.0:
                    thrashing += 1
        if total == 0:
            return 0.0, 0.0, 0, 0, 0
        return reward_sum / total, passes / total, tamper, malformed, thrashing

    def run_step(self, step: int) -> GSPOStepMetrics:
        """Execute one complete GSPO step: sample -> rollout -> grade -> update -> sync."""
        t0 = time.perf_counter()
        active_groups, total_sampled, dropped_zero_var = self._collect_active_groups(step)
        mean_reward, pass_rate, test_tamper_count, malformed_json_count, thrashing_count = (
            self._summarize_rollouts(active_groups)
        )

        if active_groups:
            grad_accum = jax.tree_util.tree_map(jnp.zeros_like, self.params)
            loss_sum = 0.0
            clip_sum = 0.0
            kl_sum = 0.0
            ent_sum = 0.0
            for grp, advantages in active_groups:
                g_loss, g_grads, g_metrics = self._group_loss_and_grad(grp, advantages)
                grad_accum = accumulate_grads(grad_accum, g_grads)
                loss_sum += float(g_loss)
                clip_sum += float(g_metrics["clip_fraction"])
                kl_sum += float(g_metrics["approx_kl"])
                ent_sum += float(g_metrics["mean_entropy"])

            inv_n = 1.0 / float(len(active_groups))
            self.params, self.opt_state, opt_metrics = self.opt_update(
                self.params, scale_tree(grad_accum, inv_n), self.opt_state
            )
            self.rollout_backend.sync_weights(self.params)

            avg_loss = loss_sum * inv_n
            avg_clip = clip_sum * inv_n
            avg_kl = kl_sum * inv_n
            avg_ent = ent_sum * inv_n
            grad_norm = float(opt_metrics["grad_norm"])
            lr = float(opt_metrics["learning_rate"])
        else:
            avg_loss = avg_clip = avg_kl = avg_ent = grad_norm = lr = 0.0

        metrics = GSPOStepMetrics(
            step=step,
            loss=avg_loss,
            mean_reward=mean_reward,
            pass_rate=pass_rate,
            clip_fraction=avg_clip,
            approx_kl=avg_kl,
            mean_entropy=avg_ent,
            zero_variance_drop_rate=dropped_zero_var / float(max(total_sampled, 1)),
            test_tamper_count=test_tamper_count,
            malformed_json_count=malformed_json_count,
            thrashing_count=thrashing_count,
            grad_norm=grad_norm,
            learning_rate=lr,
            active_groups=len(active_groups),
            total_groups_sampled=total_sampled,
            frontier_size=len(self.curriculum.frontier_ids),
            cooldown_size=len(self.curriculum.cooldown_ids),
            step_time_sec=round(time.perf_counter() - t0, 4),
        )

        if self.output_dir is not None:
            append_jsonl_metrics(self.output_dir, "gspo_metrics.jsonl", metrics)
            self.curriculum.save_state(self.output_dir / "curriculum_state.json")
        if self.ckpt_manager is not None:
            self.ckpt_manager.save(
                step,
                self.params,
                self.opt_state,
                metrics.model_dump(),
                val_metric=-metrics.pass_rate,
            )

        return metrics


def load_rl_tasks(
    path: str | Path,
    *,
    limit: int | None = None,
    skip_cuda_only: bool = False,
) -> list[RLTask]:
    """Load RLTask items from data/rl/rl_prompts.jsonl, optionally skipping CUDA-only tasks."""
    tasks: list[RLTask] = []
    for row in iter_jsonl(path):
        if limit is not None and len(tasks) >= limit:
            break
        task = RLTask(
            task_id=str(row["task_id"]),
            domain=row["domain"],
            source=str(row.get("source", "unknown")),
            instance_id=str(row.get("instance_id", row["task_id"])),
            prompt=str(row["prompt"]),
            golden_patch=str(row.get("golden_patch", "")),
            reference_commands=str(row.get("reference_commands", "")),
            metadata=dict(row.get("metadata") or {}),
        )
        if skip_cuda_only and is_cuda_only_task(task):
            continue
        tasks.append(task)
    return tasks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage B GSPO trainer CLI.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/high_perf_training_config.yaml"),
    )
    parser.add_argument(
        "--tasks-path",
        type=Path,
        default=Path("data/rl/rl_prompts.jsonl"),
    )
    parser.add_argument("--model-backend", choices=["toy", "qwen3_5"], default="toy")
    parser.add_argument("--hf-model-dir", type=Path, default=None)
    parser.add_argument("--vllm-url", type=str, default=None)
    parser.add_argument("--vllm-model-name", type=str, default="XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B")
    parser.add_argument("--sandbox-root", type=Path, default=Path("/tmp/gspo_sandboxes"))
    parser.add_argument("--warm-start-rft", type=Path, default=None)
    parser.add_argument("--checkpoint-uri", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--gcp-project", type=str, default=None)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--tasks-per-step", type=int, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--task-limit", type=int, default=64)
    parser.add_argument("--skip-cuda-only", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = GSPOConfig.from_yaml(args.config)
    if args.tasks_per_step is not None:
        cfg.tasks_per_step = args.tasks_per_step
    if args.group_size is not None:
        cfg.group_size = args.group_size

    if args.model_backend == "toy":
        require_dry_run(
            args.dry_run,
            "Pass --dry-run for local toy CPU execution or --model-backend qwen3_5 --vllm-url <url> for live TPU RL.",
        )

    skip_cuda = args.skip_cuda_only or (args.model_backend == "qwen3_5")
    if args.tasks_path.is_file():
        tasks = load_rl_tasks(
            args.tasks_path, limit=args.task_limit, skip_cuda_only=skip_cuda
        )
    else:
        tasks = [
            RLTask(
                task_id=f"synthetic-{i}",
                domain="swe",
                source="synthetic",
                instance_id=f"syn-{i}",
                prompt=f"Fix bug {i}",
            )
            for i in range(max(cfg.tasks_per_step * 2, 16))
        ]

    curriculum = ActiveFrontierCurriculum(tasks, cfg.curriculum, seed=cfg.seed)
    if args.warm_start_rft is not None and args.warm_start_rft.is_file():
        ws_stats = curriculum.warm_start_from_jsonl(args.warm_start_rft)
        print(json.dumps({"rft_warm_start": ws_stats}, sort_keys=True), flush=True)

    loaded_params: Any | None = None
    if args.model_backend == "qwen3_5":
        if args.hf_model_dir is not None and (args.hf_model_dir / "config.json").is_file():
            q_cfg = Qwen35Config.from_hf_config(args.hf_model_dir, remat_policy="full")
        else:
            q_cfg = Qwen35Config(remat_policy="full")
        policy: PolicyAdapter = Qwen35Model(q_cfg)
        if args.hf_model_dir is not None and args.resume_from is None:
            loaded_params, _ = load_hf_text_weights(
                args.hf_model_dir, q_cfg, strip_vision_tower=True
            )
        if not args.vllm_url:
            raise RuntimeError("--vllm-url is required for live --model-backend qwen3_5 GSPO.")
        pool = SandboxPool(args.sandbox_root)
        backend: RolloutBackend = VllmTpuRolloutBackend(
            base_url=args.vllm_url,
            model_name=args.vllm_model_name,
            config=cfg,
            sandbox_pool=pool,
            weight_sync_dir=(args.output_dir / "vllm_sync") if args.output_dir else None,
        )
    else:
        policy = ToyHybridPolicy()
        loaded_params = policy.init_params(jax.random.PRNGKey(cfg.seed))
        backend = MockRolloutBackend(policy, loaded_params, cfg, seed=cfg.seed)

    trainer = GSPOTrainer(
        cfg,
        policy,
        backend,
        curriculum,
        total_steps=args.steps,
        params=loaded_params,
        output_dir=args.output_dir,
        checkpoint_uri=args.checkpoint_uri,
        resume_from=args.resume_from,
        gcp_project=args.gcp_project,
    )

    for step in range(trainer.start_step, args.steps):
        metrics = trainer.run_step(step)
        print(json.dumps(metrics.model_dump(), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
