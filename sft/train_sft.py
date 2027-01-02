"""Stage A full-parameter SFT trainer, canary parity gate, and CLI."""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Literal, Protocol

import jax
import jax.numpy as jnp

from data_pipeline.pack import active_cap_for_bucket
from data_pipeline.schema import PackedSequence
from sft.ac_cce import ac_cce_loss_and_entropy
from sft.dataloader import PackedParquetDataset, StreamingPackedDataset, open_packed_dataset
from sft.schema import CanaryReport, PackedBatch, SFTConfig, SFTStepMetrics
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
from training.monitor import loss_to_perplexity, write_dashboard_html
from training.optimizer import KahanAdamWState, create_kahan_adamw
from training.qwen3_5_model import Qwen35Config, Qwen35Model
from training.sharding import build_device_mesh, shard_pytree

QuantMode = Literal["bf16", "int8_fwd_bf16_bwd", "int8_fwdbwd"]


class SFTModelAdapter(Protocol):
    """Interface implemented by MaxText Qwen3.5-9B or local test models."""

    def init_params(self, rng: jax.Array) -> Any: ...

    def forward_hidden(
        self,
        params: Any,
        input_ids: jax.Array,
        segment_ids: jax.Array,
        position_ids: jax.Array,
    ) -> jax.Array: ...

    def lm_head_weight(self, params: Any) -> jax.Array: ...


def _fake_quantize_int8_ste(w: jax.Array) -> jax.Array:
    """Simulated per-column symmetric INT8 weight quantization with STE."""
    w_f32 = w.astype(jnp.float32)
    scale = jnp.maximum(jnp.max(jnp.abs(w_f32), axis=0, keepdims=True) / 127.0, 1e-8)
    q = jnp.clip(jnp.round(w_f32 / scale), -127.0, 127.0)
    w_deq = q * scale
    return w_f32 + jax.lax.stop_gradient(w_deq - w_f32)


class ToySegmentHybridModel:
    """Compact recurrent + dense-projection JAX model with segment_id state resets.

    Mirrors Qwen3.5-9B's 24 Gated DeltaNet layers (`gdn_segment_id_state_reset=true`):
    recurrence state resets strictly whenever `segment_ids[:, t] != segment_ids[:, t - 1]`
    or `segment_ids[:, t] == 0`. Optional simulated INT8 quantization applies only to
    dense projection weights (`w_in`, `w_proj`), keeping `embed`, `lm_head`, and
    recurrence (`w_rec`) strictly in BF16/FP32.
    """

    def __init__(
        self,
        *,
        vocab_size: int = 256,
        hidden_size: int = 32,
        quant_mode: QuantMode = "bf16",
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.quant_mode = quant_mode

    def init_params(self, rng: jax.Array) -> dict[str, jax.Array]:
        return init_bf16_recurrent_params(
            rng, self.vocab_size, self.hidden_size, include_proj=True
        )

    def forward_hidden(
        self,
        params: dict[str, jax.Array],
        input_ids: jax.Array,
        segment_ids: jax.Array,
        position_ids: jax.Array,
    ) -> jax.Array:
        """Compute causal hidden states `[B, S, D]` with strict segment-boundary resets."""
        embed = params["embed"].astype(jnp.float32)
        w_rec = params["w_rec"].astype(jnp.float32)
        if self.quant_mode == "bf16":
            w_in = params["w_in"].astype(jnp.float32)
            w_proj = params["w_proj"].astype(jnp.float32)
        else:
            w_in = _fake_quantize_int8_ste(params["w_in"])
            w_proj = _fake_quantize_int8_ste(params["w_proj"])

        x = embed[input_ids]  # [B, S, D]
        prev_seg = jnp.concatenate(
            [jnp.zeros_like(segment_ids[:, :1]), segment_ids[:, :-1]], axis=1
        )
        reset_mask = (segment_ids != prev_seg) | (segment_ids == 0)
        is_real = segment_ids > 0

        bsz = input_ids.shape[0]
        init_state = jnp.zeros((bsz, self.hidden_size), dtype=jnp.float32)

        def _step(h_prev, xs):
            x_t, reset_t, real_t = xs
            # Causal state BEFORE observing token t; reset cleanly across segments.
            h_in_state = jnp.where(reset_t[:, None], 0.0, h_prev)
            h_next = jnp.tanh(h_in_state @ w_rec + x_t @ w_in)
            h_next = jnp.where(real_t[:, None], h_next, 0.0)
            return h_next, h_in_state

        _, h_in_seq = jax.lax.scan(
            _step,
            init_state,
            (
                x.transpose(1, 0, 2),
                reset_mask.transpose(1, 0),
                is_real.transpose(1, 0),
            ),
        )
        h_in_seq = h_in_seq.transpose(1, 0, 2)  # [B, S, D]

        pos_offset = 0.05 * jnp.cos(position_ids[..., None].astype(jnp.float32) * 0.1)
        hidden = (h_in_seq + pos_offset) @ w_proj
        return jnp.where(is_real[..., None], hidden, 0.0)

    def lm_head_weight(self, params: dict[str, jax.Array]) -> jax.Array:
        return params["lm_head"]


class SFTTrainer:
    """End-to-end Stage A full-parameter SFT trainer with AC-CCE and Kahan AdamW."""

    def __init__(
        self,
        config: SFTConfig,
        model: SFTModelAdapter,
        dataset: PackedParquetDataset | StreamingPackedDataset,
        *,
        total_steps: int | None = None,
        params: Any | None = None,
        output_dir: str | Path | None = None,
        microbatch_size: int | None = None,
        grad_accum_steps: int | None = None,
        resume_from: str | Path | None = None,
        checkpoint_uri: str | Path | None = None,
        gcp_project: str | None = None,
        jit_compile: bool = True,
    ) -> None:
        self.config = config
        self.model = model
        self.dataset = dataset
        self.total_steps = (
            int(total_steps)
            if total_steps is not None
            else max(1, dataset.num_packs("train") * max(config.max_epochs, 1))
        )
        self.output_dir = Path(output_dir) if output_dir else None
        self._override_microbatch_size = microbatch_size
        self._override_grad_accum_steps = grad_accum_steps
        self._jit_compile = bool(jit_compile)
        self._compiled_mb: dict[int, Any] = {}

        first_bucket = next(iter(config.buckets.values()), None)
        self.mesh = build_device_mesh(
            fsdp=first_bucket.ici_fsdp_parallelism if first_bucket else 1,
            cp=first_bucket.ici_context_parallelism if first_bucket else 1,
            tp=first_bucket.ici_tensor_parallelism if first_bucket else 1,
        )

        rng = jax.random.PRNGKey(config.seed)
        raw_params = params if params is not None else model.init_params(rng)
        self.params = shard_pytree(raw_params, self.mesh)
        del raw_params
        self._num_params = int(
            sum(x.size for x in jax.tree_util.tree_leaves(self.params) if hasattr(x, "size"))
        )

        self.opt_init, self.opt_update = create_kahan_adamw(
            config.optimizer, total_steps=self.total_steps
        )
        if self.mesh.size > 1:
            param_shardings = jax.tree_util.tree_map(
                lambda p: p.sharding if hasattr(p, "sharding") else None, self.params
            )
            opt_abstract = jax.eval_shape(self.opt_init, self.params)
            from jax.sharding import NamedSharding
            from training.sharding import _partition_spec_for_leaf

            opt_out_shardings = jax.tree_util.tree_map(
                lambda x: (
                    NamedSharding(self.mesh, _partition_spec_for_leaf(x, self.mesh))
                    if hasattr(x, "ndim") and x.ndim >= 2
                    else NamedSharding(self.mesh, _partition_spec_for_leaf(x, self.mesh))
                ),
                opt_abstract,
            )
            del param_shardings
            self.opt_state = jax.jit(
                self.opt_init, out_shardings=opt_out_shardings
            )(self.params)
        else:
            self.opt_state = self.opt_init(self.params)
        print(json.dumps({"opt_init": "ok", "num_params": self._num_params}), flush=True)

        ckpt_root: str | Path | None = checkpoint_uri
        if ckpt_root is None and self.output_dir is not None:
            ckpt_root = self.output_dir / "checkpoints"
        self.ckpt_manager = (
            CheckpointManager(
                ckpt_root,
                max_to_keep=config.max_checkpoints_to_keep,
                gcp_project=gcp_project,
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
                resume_from, self.params, self.opt_state
            )
            self.params = shard_pytree(restored_p, self.mesh)
            if restored_opt is not None:
                self.opt_state = shard_pytree(restored_opt, self.mesh)
            self.start_step = int(meta.get("step", -1)) + 1

        self._best_val_loss: float | None = None

    def _batch_schedule_for_bucket(self, bucket_size: int) -> tuple[int, int, int]:
        entry = self.config.buckets.get(bucket_size)
        if entry is not None:
            mb_size = entry.per_device_batch_size
            accum = entry.grad_accum_steps
            active_cap = entry.active_cap
        else:
            mb_size = 1
            accum = 1
            active_cap = active_cap_for_bucket(
                bucket_size,
                ratio=self.config.active_cap_ratio,
                align=self.config.active_cap_align,
            )

        if self._override_microbatch_size is not None:
            mb_size = self._override_microbatch_size
        if self._override_grad_accum_steps is not None:
            accum = self._override_grad_accum_steps
        if active_cap <= 0:
            active_cap = max(1, int(bucket_size * self.config.active_cap_ratio))
        return mb_size, accum, active_cap

    def _microbatch_loss_and_metrics(
        self,
        params: Any,
        batch: PackedBatch,
        active_cap: int,
    ) -> tuple[jax.Array, dict[str, jax.Array]]:
        hidden = self.model.forward_hidden(
            params, batch.input_ids, batch.segment_ids, batch.position_ids
        )
        lm_w = self.model.lm_head_weight(params)
        return ac_cce_loss_and_entropy(
            hidden,
            lm_w,
            batch.labels,
            batch.loss_mask,
            active_cap=active_cap,
            token_chunk_size=self.config.cce_token_chunk_size,
            vocab_chunk_size=self.config.cce_vocab_chunk_size,
        )

    def evaluate(self, step: int = 0) -> tuple[float, float]:
        """Evaluate mean cross-entropy loss and entropy across one val batch per bucket."""
        val_buckets = self.dataset.available_buckets("val")
        if not val_buckets:
            raise ValueError("No validation packs available")

        losses: list[float] = []
        entropies: list[float] = []
        for b_size in val_buckets:
            mb_size, _, active_cap = self._batch_schedule_for_bucket(b_size)
            _, val_batches = self.dataset.sample_microbatches(
                step,
                self.total_steps,
                split="val",
                microbatch_size=mb_size,
                grad_accum_steps=1,
                bucket_size=b_size,
            )
            for batch in val_batches:
                loss, aux = self._microbatch_loss_and_metrics(
                    self.params, batch, active_cap
                )
                losses.append(float(loss))
                entropies.append(float(aux["mean_entropy"]))

        return sum(losses) / len(losses), sum(entropies) / len(entropies)

    def _save_checkpoint(self, metrics: SFTStepMetrics) -> None:
        if self.ckpt_manager is None:
            return
        payload = metrics.model_dump()
        self.ckpt_manager.save(
            metrics.step,
            self.params,
            self.opt_state,
            payload,
            val_metric=metrics.val_loss,
        )
        if metrics.val_loss is not None and (
            self._best_val_loss is None or metrics.val_loss < self._best_val_loss
        ):
            self._best_val_loss = metrics.val_loss

    def _get_mb_value_and_grad(self, active_cap: int):
        fn = self._compiled_mb.get(active_cap)
        if fn is None:
            def _vg(p, b):
                return jax.value_and_grad(
                    lambda pp: self._microbatch_loss_and_metrics(pp, b, active_cap),
                    has_aux=True,
                )(p)

            fn = jax.jit(_vg) if self._jit_compile else _vg
            self._compiled_mb[active_cap] = fn
        return fn

    def _accumulate_microbatches(
        self, microbatches: list[PackedBatch], active_cap: int
    ) -> tuple[Any, float, float, int, int, int]:
        grad_sum = jax.tree_util.tree_map(jnp.zeros_like, self.params)
        loss_sum = 0.0
        ent_sum = 0.0
        active_tokens_sum = 0
        total_tokens_sum = 0
        overflow_sum = 0
        vg_fn = self._get_mb_value_and_grad(active_cap)

        for batch in microbatches:
            (mb_loss, mb_aux), mb_grads = vg_fn(self.params, batch)
            grad_sum = accumulate_grads(grad_sum, mb_grads)
            loss_sum += float(mb_loss)
            ent_sum += float(mb_aux["mean_entropy"])
            active_tokens_sum += int(mb_aux["active_tokens"])
            overflow_sum += int(mb_aux["overflow_tokens"])
            total_tokens_sum += int(batch.input_ids.size)

        inv_n = 1.0 / float(len(microbatches))
        return (
            scale_tree(grad_sum, inv_n),
            loss_sum * inv_n,
            ent_sum * inv_n,
            active_tokens_sum,
            total_tokens_sum,
            overflow_sum,
        )

    def run_step(self, step: int) -> SFTStepMetrics:
        """Execute one gradient-accumulated SFT optimization step."""
        t0 = time.perf_counter()
        bucket_size = self.dataset.scheduler.select_bucket(
            step,
            self.total_steps,
            self.dataset.available_buckets("train"),
            curriculum=self.config.bucket_curriculum,
            long_bucket_tail_fraction=self.config.long_bucket_tail_fraction,
        )
        mb_size, grad_accum, active_cap = self._batch_schedule_for_bucket(bucket_size)

        _, microbatches = self.dataset.sample_microbatches(
            step,
            self.total_steps,
            split="train",
            microbatch_size=mb_size,
            grad_accum_steps=grad_accum,
            bucket_size=bucket_size,
        )

        (
            mean_grads,
            mean_loss,
            mean_entropy,
            active_tokens_sum,
            total_tokens_sum,
            overflow_sum,
        ) = self._accumulate_microbatches(microbatches, active_cap)

        self.params, self.opt_state, opt_metrics = self.opt_update(
            self.params, mean_grads, self.opt_state
        )

        val_loss: float | None = None
        if (
            self.config.eval_interval_steps > 0
            and (step + 1) % self.config.eval_interval_steps == 0
            and self.dataset.num_packs("val") > 0
        ):
            val_loss, _ = self.evaluate(step=step)

        steps_per_epoch = max(
            1, math.ceil(self.total_steps / max(self.config.max_epochs, 1))
        )
        step_time = max(time.perf_counter() - t0, 1e-6)
        peak_bf16_flops = {
            "v6e_8_sft": 8 * 918e12,
            "v6e_4_sft": 4 * 918e12,
            "v5e_8_sft": 8 * 197e12,
            "v4_8_sft": 4 * 275e12,
        }.get(self.config.profile, 8 * 918e12)
        toks_per_sec = float(total_tokens_sum) / step_time
        mfu = (6.0 * float(self._num_params) * float(total_tokens_sum)) / (
            peak_bf16_flops * step_time
        )
        metrics = SFTStepMetrics(
            step=step,
            epoch=step // steps_per_epoch,
            bucket_size=bucket_size,
            loss=mean_loss,
            perplexity=loss_to_perplexity(mean_loss),
            val_loss=val_loss,
            val_perplexity=loss_to_perplexity(val_loss) if val_loss is not None else None,
            mean_entropy=mean_entropy,
            active_tokens=active_tokens_sum,
            total_tokens=total_tokens_sum,
            active_overflow_tokens=overflow_sum,
            grad_norm=float(opt_metrics["grad_norm"]),
            learning_rate=float(opt_metrics["learning_rate"]),
            entropy_collapsed=mean_entropy < self.config.min_entropy_threshold,
            step_time_sec=round(step_time, 4),
            tokens_per_sec=round(toks_per_sec, 1),
            mfu=round(mfu, 4),
        )

        if self.output_dir is not None:
            metrics_path = self.output_dir / "sft_metrics.jsonl"
            append_jsonl_metrics(self.output_dir, "sft_metrics.jsonl", metrics)
            write_dashboard_html(
                sft_metrics_path=metrics_path,
                out_path=self.output_dir / "monitor.html",
            )
        self._save_checkpoint(metrics)

        return metrics


def run_canary_parity(
    config: SFTConfig,
    dataset: PackedParquetDataset,
    *,
    steps: int | None = None,
    bf16_model: SFTModelAdapter | None = None,
    quantized_model: SFTModelAdapter | None = None,
    vocab_size: int = 256,
    hidden_size: int = 32,
    microbatch_size: int = 1,
    grad_accum_steps: int = 1,
) -> CanaryReport:
    """Run matched BF16 vs quantized-forward trainers on identical batches."""
    n_steps = int(steps) if steps is not None else int(config.canary_steps)
    m_bf16 = bf16_model or ToySegmentHybridModel(
        vocab_size=vocab_size, hidden_size=hidden_size, quant_mode="bf16"
    )
    m_quant = quantized_model or ToySegmentHybridModel(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        quant_mode="int8_fwd_bf16_bwd",
    )

    init_params = m_bf16.init_params(jax.random.PRNGKey(config.seed))
    trainer_bf16 = SFTTrainer(
        config,
        m_bf16,
        dataset,
        total_steps=n_steps,
        params=init_params,
        microbatch_size=microbatch_size,
        grad_accum_steps=grad_accum_steps,
    )
    trainer_quant = SFTTrainer(
        config,
        m_quant,
        dataset,
        total_steps=n_steps,
        params=init_params,
        microbatch_size=microbatch_size,
        grad_accum_steps=grad_accum_steps,
    )

    bf16_loss = 0.0
    quant_loss = 0.0
    for step in range(n_steps):
        bf16_loss = trainer_bf16.run_step(step).loss
        quant_loss = trainer_quant.run_step(step).loss

    delta = abs(quant_loss - bf16_loss)
    passed = delta <= config.canary_max_loss_delta_nats
    promoted_mode = "aqt_int8_fwdbwd" if passed else "aqt_int8_fwd_bf16_bwd"
    return CanaryReport(
        steps=n_steps,
        bf16_final_loss=bf16_loss,
        quantized_final_loss=quant_loss,
        loss_delta_nats=delta,
        passed=passed,
        promoted_mode=promoted_mode,
    )


def _make_synthetic_packs(
    bucket_sizes: list[int],
    *,
    vocab_size: int = 256,
    packs_per_bucket: int = 2,
    seed: int = 42,
) -> list[PackedSequence]:
    rng = random.Random(seed)
    packs: list[PackedSequence] = []
    for split in ("train", "val"):
        n_packs = packs_per_bucket if split == "train" else 1
        for b in bucket_sizes:
            for idx in range(n_packs):
                half = b // 2
                doc1 = [rng.randrange(1, vocab_size) for _ in range(half)]
                doc2 = [rng.randrange(1, vocab_size) for _ in range(b - half)]
                input_ids = doc1 + doc2
                loss_mask = [1 if (i % 4 == 0) else 0 for i in range(b)]
                labels = [tok if m == 1 else -100 for tok, m in zip(input_ids, loss_mask)]
                segment_ids = [1] * half + [2] * (b - half)
                position_ids = list(range(half)) + list(range(b - half))
                packs.append(
                    PackedSequence(
                        pack_id=f"{split}_{b}_{idx:04d}",
                        split=split,
                        bucket_size=b,
                        input_ids=input_ids,
                        labels=labels,
                        loss_mask=loss_mask,
                        segment_ids=segment_ids,
                        position_ids=position_ids,
                        total_real_tokens=b,
                        active_tokens=sum(loss_mask),
                        num_docs=2,
                        doc_ids=[f"d1_{idx}", f"d2_{idx}"],
                    )
                )
    return packs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage A full-parameter SFT CLI.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/high_perf_training_config.yaml"),
    )
    parser.add_argument(
        "--profile",
        type=str,
        default="v6e_8_sft",
        choices=["v6e_8_sft", "v6e_4_sft", "v5e_8_sft", "v4_8_sft"],
    )
    parser.add_argument("--model-backend", choices=["toy", "qwen3_5"], default="toy")
    parser.add_argument("--hf-model-dir", type=Path, default=None)
    parser.add_argument(
        "--quant-mode",
        choices=["bf16", "aqt_int8_fwd_bf16_bwd", "aqt_int8_fwdbwd"],
        default="bf16",
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-uri", type=str, default=None)
    parser.add_argument("--resume-from", type=str, default=None)
    parser.add_argument("--gcp-project", type=str, default=None)
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    cfg = SFTConfig.from_yaml(args.config, profile=args.profile)
    if args.model_backend == "toy":
        require_dry_run(
            args.dry_run,
            "Pass --dry-run for local toy CPU execution or --model-backend qwen3_5 for live TPU training.",
        )

    dataset: PackedParquetDataset | StreamingPackedDataset
    if args.data_dir is not None:
        dataset = open_packed_dataset(
            args.data_dir,
            curriculum=cfg.bucket_curriculum,
            long_bucket_tail_fraction=cfg.long_bucket_tail_fraction,
            seed=cfg.seed,
            gcp_project=args.gcp_project,
        )
        vocab_size = 248320 if args.model_backend == "qwen3_5" else 256
    else:
        toy_buckets = [128, 256]
        cfg = cfg.model_copy(
            update={
                "length_buckets": toy_buckets,
                "cce_token_chunk_size": 32,
                "cce_vocab_chunk_size": 64,
                "eval_interval_steps": min(cfg.eval_interval_steps, max(args.steps, 1)),
            }
        )
        vocab_size = 256
        packs = _make_synthetic_packs(toy_buckets, vocab_size=vocab_size, seed=cfg.seed)
        dataset = PackedParquetDataset.from_packs(
            packs,
            curriculum=cfg.bucket_curriculum,
            long_bucket_tail_fraction=cfg.long_bucket_tail_fraction,
            seed=cfg.seed,
        )

    loaded_params: Any | None = None
    if args.model_backend == "qwen3_5":
        first_bucket = next(iter(cfg.buckets.values()), None)
        remat = first_bucket.remat_policy if first_bucket else "full"
        if args.hf_model_dir is not None and (args.hf_model_dir / "config.json").is_file():
            q_cfg = Qwen35Config.from_hf_config(
                args.hf_model_dir,
                quant_mode=args.quant_mode,
                remat_policy=remat,
                vocab_chunk_size=cfg.cce_vocab_chunk_size,
            )
        else:
            q_cfg = Qwen35Config(
                vocab_size=vocab_size,
                quant_mode=args.quant_mode,
                remat_policy=remat,
                vocab_chunk_size=cfg.cce_vocab_chunk_size,
            )
        model: SFTModelAdapter = Qwen35Model(q_cfg)
        if args.hf_model_dir is not None and args.resume_from is None:
            first_b = next(iter(cfg.buckets.values()), None)
            load_mesh = build_device_mesh(
                fsdp=first_b.ici_fsdp_parallelism if first_b else 1,
                cp=first_b.ici_context_parallelism if first_b else 1,
                tp=first_b.ici_tensor_parallelism if first_b else 1,
            )
            loaded_params, load_stats = load_hf_text_weights(
                args.hf_model_dir, q_cfg, strip_vision_tower=True, mesh=load_mesh
            )
            print(json.dumps({"hf_load": load_stats}, sort_keys=True), flush=True)
        mb_override, accum_override = None, None
    else:
        model = ToySegmentHybridModel(vocab_size=vocab_size, hidden_size=32)
        mb_override, accum_override = 1, 1

    trainer = SFTTrainer(
        cfg,
        model,
        dataset,
        total_steps=args.steps,
        params=loaded_params,
        output_dir=args.output_dir,
        microbatch_size=mb_override,
        grad_accum_steps=accum_override,
        resume_from=args.resume_from,
        checkpoint_uri=args.checkpoint_uri,
        gcp_project=args.gcp_project,
    )

    for step in range(trainer.start_step, args.steps):
        metrics = trainer.run_step(step)
        print(json.dumps(metrics.model_dump(), sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
