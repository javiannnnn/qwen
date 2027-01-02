"""Shared YAML loading and optimizer configuration for Stage A SFT and Stage B RL."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

MomentPrecision = Literal["bf16_m_fp32_v", "int8_blockwise_mv"]

_ENV_EXPR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand_env_vars(value: Any) -> Any:
    if isinstance(value, str):
        return _ENV_EXPR_RE.sub(
            lambda m: os.environ.get(m.group(1)) or (m.group(2) or ""),
            value,
        )
    if isinstance(value, dict):
        return {k: _expand_env_vars(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_vars(v) for v in value]
    return value


def load_yaml_dict(path: str | Path) -> dict[str, Any]:
    """Load a YAML file as a dictionary with `${VAR:-default}` env expansion."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return _expand_env_vars(raw)


class OptimizerConfig(BaseModel):
    """BF16 Kahan AdamW optimizer hyperparameters shared across SFT and RL."""

    peak_lr: float = 1.0e-6
    warmup_fraction: float = 0.05
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1.0e-8
    moment_precision: MomentPrecision = "bf16_m_fp32_v"
    block_size: int = 128

    @classmethod
    def from_yaml_dict(
        cls,
        opt_raw: dict[str, Any],
        *,
        lr_key: str,
        default_lr: float,
        moment_precision_override: MomentPrecision | None = None,
    ) -> OptimizerConfig:
        default_moment: MomentPrecision = opt_raw.get(
            "moment_precision_v6e_default", "bf16_m_fp32_v"
        )
        return cls(
            peak_lr=float(opt_raw.get(lr_key, default_lr)),
            warmup_fraction=float(opt_raw.get("warmup_fraction", 0.05)),
            weight_decay=float(opt_raw.get("weight_decay", 0.01)),
            grad_clip_norm=float(opt_raw.get("grad_clip_norm", 1.0)),
            moment_precision=moment_precision_override or default_moment,
        )
