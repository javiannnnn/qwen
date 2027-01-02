"""Typed schemas and YAML loader for Stage A full-parameter SFT."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, NamedTuple

import jax
from pydantic import BaseModel, Field

from data_pipeline.pack import active_cap_for_bucket
from training.config import MomentPrecision, OptimizerConfig, load_yaml_dict

SFTProfile = Literal["v6e_8_sft", "v6e_4_sft", "v5e_8_sft", "v4_8_sft"]
RematPolicy = Literal["selective", "full"]
BucketCurriculum = Literal["short_to_long", "none"]


class BucketScheduleEntry(BaseModel):
    """Per-bucket parallelism, batching, rematerialization, and active-cap schedule."""

    bucket_size: int
    ici_fsdp_parallelism: int
    ici_context_parallelism: int
    ici_tensor_parallelism: int
    per_device_batch_size: int
    grad_accum_steps: int
    remat_policy: RematPolicy
    active_cap: int


class SFTConfig(BaseModel):
    """Top-level configuration for Stage A full-parameter SFT."""

    profile: SFTProfile = "v6e_8_sft"
    length_buckets: list[int] = Field(
        default_factory=lambda: [16384, 32768, 65536, 131072]
    )
    global_tokens_per_step: int = 1048576
    active_cap_ratio: float = 0.75
    active_cap_align: int = 256
    cce_token_chunk_size: int = 1024
    cce_vocab_chunk_size: int = 16384
    bucket_curriculum: BucketCurriculum = "short_to_long"
    long_bucket_tail_fraction: float = 0.15
    max_epochs: int = 2
    eval_interval_steps: int = 50
    min_entropy_threshold: float = 0.15
    canary_steps: int = 300
    canary_max_loss_delta_nats: float = 0.005
    max_checkpoints_to_keep: int = 2
    buckets: dict[int, BucketScheduleEntry] = Field(default_factory=dict)
    optimizer: OptimizerConfig = Field(default_factory=lambda: OptimizerConfig(peak_lr=7.0e-6))
    seed: int = 42

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        profile: SFTProfile = "v6e_8_sft",
    ) -> SFTConfig:
        """Load SFT configuration from configs/high_perf_training_config.yaml."""
        raw = load_yaml_dict(path)
        kernels_raw: dict[str, Any] = dict(raw.get("kernels_and_numerics", {}))
        opt_raw: dict[str, Any] = dict(raw.get("optimizer", {}))
        data_raw: dict[str, Any] = dict(raw.get("data_pipeline", {}))
        profiles_raw: dict[str, Any] = dict(raw.get("profiles", {}))

        if profile not in profiles_raw:
            raise ValueError(
                f"Unknown SFT profile '{profile}'. Available: {sorted(profiles_raw)}"
            )
        profile_raw: dict[str, Any] = dict(profiles_raw[profile])

        length_buckets = [
            int(b)
            for b in data_raw.get("length_buckets", [16384, 32768, 65536, 131072])
        ]
        global_tokens_per_step = int(
            profile_raw.get(
                "global_tokens_per_step",
                data_raw.get("global_tokens_per_step", 1048576),
            )
        )
        active_cap_ratio = float(kernels_raw.get("cce_active_cap_ratio", 0.375))
        active_cap_align = int(data_raw.get("active_cap_align", 256))

        opt_cfg = OptimizerConfig.from_yaml_dict(
            opt_raw,
            lr_key="sft_peak_lr",
            default_lr=7.0e-6,
            moment_precision_override=profile_raw.get("moment_precision"),
        )

        def _build_entry(bucket_size: int, spec: dict[str, Any]) -> BucketScheduleEntry:
            fsdp = int(spec.get("ici_fsdp_parallelism", 1))
            cp = int(spec.get("ici_context_parallelism", 1))
            tp = int(spec.get("ici_tensor_parallelism", 1))
            per_dev_bs = int(spec.get("per_device_batch_size", 1))
            tokens_per_micro = max(fsdp * per_dev_bs * bucket_size, 1)
            default_accum = max(1, global_tokens_per_step // tokens_per_micro)
            grad_accum = int(spec.get("grad_accum_steps", default_accum))
            remat: RematPolicy = spec.get("remat_policy", "full")
            cap = active_cap_for_bucket(
                bucket_size, ratio=active_cap_ratio, align=active_cap_align
            )
            return BucketScheduleEntry(
                bucket_size=bucket_size,
                ici_fsdp_parallelism=fsdp,
                ici_context_parallelism=cp,
                ici_tensor_parallelism=tp,
                per_device_batch_size=per_dev_bs,
                grad_accum_steps=grad_accum,
                remat_policy=remat,
                active_cap=cap,
            )

        buckets: dict[int, BucketScheduleEntry] = {}
        raw_buckets = profile_raw.get("buckets")
        if isinstance(raw_buckets, dict):
            for raw_b, spec in raw_buckets.items():
                b_size = int(raw_b)
                buckets[b_size] = _build_entry(b_size, dict(spec))
        else:
            for b_size in length_buckets:
                buckets[b_size] = _build_entry(b_size, profile_raw)

        return cls(
            profile=profile,
            length_buckets=length_buckets,
            global_tokens_per_step=global_tokens_per_step,
            active_cap_ratio=active_cap_ratio,
            active_cap_align=active_cap_align,
            cce_token_chunk_size=int(kernels_raw.get("cce_token_chunk_size", 1024)),
            cce_vocab_chunk_size=int(kernels_raw.get("cce_vocab_chunk_size", 16384)),
            bucket_curriculum=data_raw.get("bucket_curriculum", "short_to_long"),
            buckets=buckets,
            optimizer=opt_cfg,
        )


class PackedBatch(NamedTuple):
    """Fixed-shape JAX batch derived from PackedSequence records."""

    input_ids: jax.Array
    labels: jax.Array
    loss_mask: jax.Array
    segment_ids: jax.Array
    position_ids: jax.Array
    bucket_size: int


class SFTStepMetrics(BaseModel):
    """Per-step training and validation diagnostics for Stage A SFT."""

    step: int
    epoch: int
    bucket_size: int
    loss: float
    perplexity: float = 1.0
    val_loss: float | None = None
    val_perplexity: float | None = None
    mean_entropy: float
    active_tokens: int
    total_tokens: int
    active_overflow_tokens: int
    grad_norm: float
    learning_rate: float
    entropy_collapsed: bool
    step_time_sec: float
    tokens_per_sec: float = 0.0
    mfu: float = 0.0


class CanaryReport(BaseModel):
    """Parity verification report gating INT8 forward+backward promotion."""

    steps: int
    bf16_final_loss: float
    quantized_final_loss: float
    loss_delta_nats: float
    passed: bool
    promoted_mode: str
