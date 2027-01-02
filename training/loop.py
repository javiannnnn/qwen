"""Shared trainer loop, PyTree accumulation, JSONL metrics, and toy-model init helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from pydantic import BaseModel


def accumulate_grads(grad_sum: Any, grads: Any) -> Any:
    """Elementwise sum two gradient PyTrees."""
    return jax.tree_util.tree_map(lambda a, b: a + b, grad_sum, grads)


def scale_tree(tree: Any, scale: float) -> Any:
    """Multiply every leaf in a PyTree by a scalar."""
    return jax.tree_util.tree_map(lambda x: x * scale, tree)


def append_jsonl_metrics(output_dir: Path, filename: str, metrics: BaseModel) -> None:
    """Append one serialized Pydantic metrics record to output_dir/filename."""
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / filename).open("a", encoding="utf-8") as fh:
        fh.write(metrics.model_dump_json() + "\n")


def init_bf16_recurrent_params(
    rng: jax.Array,
    vocab_size: int,
    hidden_size: int,
    *,
    include_proj: bool = False,
) -> dict[str, jax.Array]:
    """Initialize BF16 weights for compact recurrent hybrid test models."""
    n_keys = 5 if include_proj else 4
    keys = jax.random.split(rng, n_keys)
    scale = 1.0 / (hidden_size**0.5)
    params: dict[str, jax.Array] = {
        "embed": (jax.random.normal(keys[0], (vocab_size, hidden_size)) * 0.05).astype(jnp.bfloat16),
        "w_rec": (jax.random.normal(keys[1], (hidden_size, hidden_size)) * scale).astype(jnp.bfloat16),
        "w_in": (jax.random.normal(keys[2], (hidden_size, hidden_size)) * scale).astype(jnp.bfloat16),
    }
    if include_proj:
        params["w_proj"] = (
            jax.random.normal(keys[3], (hidden_size, hidden_size)) * scale
        ).astype(jnp.bfloat16)
        params["lm_head"] = (
            jax.random.normal(keys[4], (hidden_size, vocab_size)) * scale
        ).astype(jnp.bfloat16)
    else:
        params["lm_head"] = (
            jax.random.normal(keys[3], (hidden_size, vocab_size)) * scale
        ).astype(jnp.bfloat16)
    return params


def require_dry_run(dry_run: bool, message: str) -> None:
    """Guard local CPU CLI entrypoints that require --dry-run."""
    if not dry_run:
        raise RuntimeError(message)


def run_dry_loop(trainer: Any, steps: int) -> int:
    """Run `steps` iterations of trainer.run_step and print JSON metrics per line."""
    for step in range(steps):
        metrics = trainer.run_step(step)
        print(json.dumps(metrics.model_dump(), sort_keys=True), flush=True)
    return 0
