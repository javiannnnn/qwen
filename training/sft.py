from __future__ import annotations

from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from training.config import ModelConfig, OptimizerConfig
from training.kernels.active_cce import active_compacted_cce_loss
from training.kernels.kahan_adamw import bf16_kahan_adamw, split_grad_norms
from training.model import forward_hidden


class SFTBatch(NamedTuple):
    input_ids: jax.Array
    targets: jax.Array
    loss_mask: jax.Array
    segment_ids: jax.Array
    position_ids: jax.Array


class SFTState(NamedTuple):
    step: jax.Array
    params: dict[str, Any]
    opt_state: optax.OptState


def build_sft_optimizer(opt_cfg: OptimizerConfig, total_steps: int) -> optax.GradientTransformation:
    warmup_steps = max(1, int(total_steps * opt_cfg.warmup_fraction))
    decay_steps = max(warmup_steps + 1, total_steps)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=opt_cfg.peak_lr * 0.05,
        peak_value=opt_cfg.peak_lr,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=opt_cfg.peak_lr * 0.1,
    )
    return optax.chain(
        optax.clip_by_global_norm(opt_cfg.grad_clip_norm),
        bf16_kahan_adamw(
            learning_rate=schedule,
            b1=opt_cfg.b1,
            b2=opt_cfg.b2,
            eps=opt_cfg.eps,
            weight_decay=opt_cfg.weight_decay,
            moment_precision=opt_cfg.moment_precision,
        ),
    )


def create_sft_state(
    params: dict[str, Any],
    tx: optax.GradientTransformation,
) -> SFTState:
    return SFTState(
        step=jnp.zeros((), dtype=jnp.int32),
        params=params,
        opt_state=tx.init(params),
    )


def make_sft_train_step(
    cfg: ModelConfig,
    tx: optax.GradientTransformation,
    active_capacity: int,
):
    """Build a static-shape JIT-compiled SFT step using AC-CCE and BF16 Kahan AdamW."""

    @jax.jit
    def train_step(state: SFTState, batch: SFTBatch) -> tuple[SFTState, dict[str, jax.Array]]:
        def loss_fn(params: dict[str, Any]) -> tuple[jax.Array, dict[str, jax.Array]]:
            hidden = forward_hidden(
                params,
                batch.input_ids,
                batch.segment_ids,
                batch.position_ids,
                cfg,
            )
            return active_compacted_cce_loss(
                hidden,
                params["lm_head"],
                batch.targets,
                batch.loss_mask,
                capacity=active_capacity,
                token_chunk_size=cfg.cce_token_chunk_size,
                vocab_chunk_size=cfg.cce_vocab_chunk_size,
            )

        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.params)
        updates, new_opt_state = tx.update(grads, state.opt_state, state.params)
        new_params = optax.apply_updates(state.params, updates)

        metrics = {
            "loss": loss,
            "active_tokens": aux["active_tokens"],
            "token_entropy": aux["token_entropy"],
            **split_grad_norms(grads),
        }
        new_state = SFTState(
            step=state.step + jnp.int32(1),
            params=new_params,
            opt_state=new_opt_state,
        )
        return new_state, metrics

    return train_step
