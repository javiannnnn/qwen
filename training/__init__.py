"""Shared training configuration, optimizer, and trainer loop utilities for SFT and RL."""

from training.config import MomentPrecision, OptimizerConfig, load_yaml_dict
from training.loop import (
    accumulate_grads,
    append_jsonl_metrics,
    init_bf16_recurrent_params,
    require_dry_run,
    run_dry_loop,
    scale_tree,
)
from training.optimizer import (
    KahanAdamWState,
    clip_grads_by_global_norm,
    cosine_warmup_schedule,
    create_kahan_adamw,
    global_grad_norm,
)

__all__ = [
    "KahanAdamWState",
    "MomentPrecision",
    "OptimizerConfig",
    "accumulate_grads",
    "append_jsonl_metrics",
    "clip_grads_by_global_norm",
    "cosine_warmup_schedule",
    "create_kahan_adamw",
    "global_grad_norm",
    "init_bf16_recurrent_params",
    "load_yaml_dict",
    "require_dry_run",
    "run_dry_loop",
    "scale_tree",
]
