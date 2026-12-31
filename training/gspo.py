from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax

from training.config import EntropyBreakerConfig, GSPOConfig, ModelConfig
from training.kernels.active_cce import active_compacted_logprobs
from training.kernels.kahan_adamw import bf16_kahan_adamw, split_grad_norms
from training.model import forward_hidden


class PackedGSPOBatch(NamedTuple):
    input_ids: jax.Array
    targets: jax.Array
    assistant_mask: jax.Array
    segment_ids: jax.Array
    position_ids: jax.Array
    old_logprobs: jax.Array
    advantages: jax.Array
    valid_seq_mask: jax.Array


class GSPOState(NamedTuple):
    step: jax.Array
    base_params: dict[str, Any]
    lora_params: dict[str, Any] | None
    opt_state: optax.OptState
    active_kl_coef: jax.Array
    lr_scale: jax.Array


@dataclass
class EntropyCircuitBreaker:
    """Host-side state machine that trips LR decay and KL anchoring on entropy collapse."""

    cfg: EntropyBreakerConfig
    baseline_entropy: float | None = None
    low_entropy_streak: int = 0
    tripped: bool = False

    def observe(self, mean_entropy: float) -> tuple[bool, float, float]:
        """Update breaker state and return (tripped, kl_coef, lr_scale)."""
        if self.baseline_entropy is None:
            self.baseline_entropy = max(mean_entropy, 1e-6)

        relative_drop = 1.0 - (mean_entropy / self.baseline_entropy)
        below_floor = (mean_entropy < self.cfg.entropy_floor_nats) or (
            relative_drop > self.cfg.max_relative_drop
        )
        if below_floor:
            self.low_entropy_streak += 1
        else:
            self.low_entropy_streak = 0

        if not self.tripped and self.low_entropy_streak >= self.cfg.patience_steps:
            self.tripped = True

        if self.tripped:
            return True, self.cfg.fallback_kl_coef, self.cfg.lr_decay_factor
        return False, 0.0, 1.0


def build_gspo_optimizer(gspo_cfg: GSPOConfig, grad_clip_norm: float = 1.0) -> optax.GradientTransformation:
    return optax.chain(
        optax.clip_by_global_norm(grad_clip_norm),
        bf16_kahan_adamw(
            learning_rate=gspo_cfg.gspo_peak_lr,
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=0.01,
            moment_precision="bf16_m_fp32_v",
        ),
    )


def create_gspo_state(
    base_params: dict[str, Any],
    tx: optax.GradientTransformation,
    lora_params: dict[str, Any] | None = None,
    initial_kl_coef: float = 0.0,
) -> GSPOState:
    trainable = lora_params if lora_params is not None else base_params
    return GSPOState(
        step=jnp.zeros((), dtype=jnp.int32),
        base_params=base_params,
        lora_params=lora_params,
        opt_state=tx.init(trainable),
        active_kl_coef=jnp.asarray(initial_kl_coef, dtype=jnp.float32),
        lr_scale=jnp.asarray(1.0, dtype=jnp.float32),
    )


def gspo_loss_and_metrics(
    base_params: dict[str, Any],
    lora_params: dict[str, Any] | None,
    batch: PackedGSPOBatch,
    model_cfg: ModelConfig,
    gspo_cfg: GSPOConfig,
    active_capacity: int,
    max_docs_per_pack: int,
    kl_coef: jax.Array,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Packed GSPO objective with AC-CCE log-probs, TIS outlier filter, and zero-HBM LoRA KL."""
    bsz, seq_len = batch.input_ids.shape
    lora_scale = gspo_cfg.lora.scale

    hidden = forward_hidden(
        base_params,
        batch.input_ids,
        batch.segment_ids,
        batch.position_ids,
        model_cfg,
        lora_params=lora_params,
        lora_scale=lora_scale,
        lora_enabled=lora_params is not None,
    )

    effective_mask = (batch.assistant_mask > 0) & (batch.valid_seq_mask > 0)
    log_p_new, entropy, valid_tok, flat_idx = active_compacted_logprobs(
        hidden,
        base_params["lm_head"],
        batch.targets,
        effective_mask,
        capacity=active_capacity,
        token_chunk_size=model_cfg.cce_token_chunk_size,
        vocab_chunk_size=model_cfg.cce_vocab_chunk_size,
    )

    safe_idx = jnp.where(valid_tok, flat_idx, 0)
    old_lp_flat = batch.old_logprobs.reshape(-1)
    adv_flat = batch.advantages.reshape(-1)
    seg_flat = batch.segment_ids.reshape(-1)

    old_lp = jnp.where(valid_tok, old_lp_flat[safe_idx].astype(jnp.float32), 0.0)
    adv_tok = jnp.where(valid_tok, adv_flat[safe_idx].astype(jnp.float32), 0.0)
    seg_tok = jnp.where(valid_tok, seg_flat[safe_idx].astype(jnp.int32), 0)

    # Unique document id per (batch_item, segment_id), slot 0 reserved for padding
    batch_of_tok = safe_idx // seq_len
    doc_key = jnp.where(valid_tok & (seg_tok > 0), batch_of_tok * max_docs_per_pack + seg_tok, 0)
    num_doc_slots = bsz * max_docs_per_pack + 1

    tok_log_diff = jnp.where(valid_tok, log_p_new - old_lp, 0.0)
    valid_f = valid_tok.astype(jnp.float32)

    doc_log_diff_sum = jax.ops.segment_sum(tok_log_diff, doc_key, num_segments=num_doc_slots)
    doc_tok_count = jax.ops.segment_sum(valid_f, doc_key, num_segments=num_doc_slots)
    doc_adv_sum = jax.ops.segment_sum(adv_tok * valid_f, doc_key, num_segments=num_doc_slots)

    # Zero out slot 0 (padding)
    slot_valid = (jnp.arange(num_doc_slots) > 0) & (doc_tok_count > 0.0)
    safe_counts = jnp.maximum(doc_tok_count, 1.0)
    doc_mean_log_diff = jnp.where(slot_valid, doc_log_diff_sum / safe_counts, 0.0)
    doc_adv = jnp.where(slot_valid, doc_adv_sum / safe_counts, 0.0)

    # TIS / quantization-drift outlier guard: mask trajectories with excessive rollout-vs-trainer gap
    in_drift_bound = jnp.abs(jax.lax.stop_gradient(doc_mean_log_diff)) <= gspo_cfg.max_logprob_gap_nats
    doc_keep = slot_valid & in_drift_bound

    # GSPO sequence-level length-normalized importance ratio s_i(theta)
    s_i = jnp.exp(jnp.clip(doc_mean_log_diff, -10.0, 10.0))
    s_clipped = jnp.clip(s_i, 1.0 - gspo_cfg.clip_low, 1.0 + gspo_cfg.clip_high)

    surr1 = s_i * doc_adv
    surr2 = s_clipped * doc_adv
    pg_per_doc = -jnp.minimum(surr1, surr2)

    doc_keep_f = doc_keep.astype(jnp.float32)
    num_kept_docs = jnp.maximum(jnp.sum(doc_keep_f), 1.0)
    pg_loss = jnp.sum(pg_per_doc * doc_keep_f) / num_kept_docs

    # Zero-HBM reference KL when LoRA is active and kl_coef > 0 (toggle LoRA off)
    if lora_params is not None:
        ref_hidden = jax.lax.stop_gradient(
            forward_hidden(
                base_params,
                batch.input_ids,
                batch.segment_ids,
                batch.position_ids,
                model_cfg,
                lora_params=lora_params,
                lora_scale=lora_scale,
                lora_enabled=False,
            )
        )
        ref_log_p, _, _, _ = active_compacted_logprobs(
            ref_hidden,
            jax.lax.stop_gradient(base_params["lm_head"]),
            batch.targets,
            effective_mask,
            capacity=active_capacity,
            token_chunk_size=model_cfg.cce_token_chunk_size,
            vocab_chunk_size=model_cfg.cce_vocab_chunk_size,
        )
        ref_log_p = jax.lax.stop_gradient(ref_log_p)
        log_r = ref_log_p - log_p_new
        approx_kl_tok = jnp.exp(jnp.clip(log_r, -10.0, 10.0)) - log_r - 1.0
        mean_kl = jnp.sum(approx_kl_tok * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)
    else:
        mean_kl = jnp.zeros((), dtype=jnp.float32)

    total_loss = pg_loss + kl_coef * mean_kl

    was_clipped = ((s_i < (1.0 - gspo_cfg.clip_low)) | (s_i > (1.0 + gspo_cfg.clip_high))) & doc_keep
    clip_fraction = jnp.sum(was_clipped.astype(jnp.float32)) / num_kept_docs
    mean_abs_gap = jnp.sum(jnp.abs(doc_mean_log_diff) * slot_valid.astype(jnp.float32)) / jnp.maximum(
        jnp.sum(slot_valid.astype(jnp.float32)), 1.0
    )
    outlier_drop_fraction = jnp.sum((slot_valid & (~in_drift_bound)).astype(jnp.float32)) / jnp.maximum(
        jnp.sum(slot_valid.astype(jnp.float32)), 1.0
    )
    mean_entropy = jnp.sum(entropy * valid_f) / jnp.maximum(jnp.sum(valid_f), 1.0)

    metrics = {
        "loss": total_loss,
        "pg_loss": pg_loss,
        "kl_div": mean_kl,
        "token_entropy": mean_entropy,
        "clip_fraction": clip_fraction,
        "mean_logprob_gap": mean_abs_gap,
        "outlier_drop_fraction": outlier_drop_fraction,
        "kept_docs": jnp.sum(doc_keep_f),
        "active_tokens": jnp.sum(valid_f),
    }
    return total_loss, metrics


def make_gspo_train_step(
    model_cfg: ModelConfig,
    gspo_cfg: GSPOConfig,
    tx: optax.GradientTransformation,
    active_capacity: int,
    max_docs_per_pack: int = 16,
):
    """Build a static-shape JIT-compiled GSPO step (full-param or r=64 all-linear LoRA)."""

    @jax.jit
    def train_step(state: GSPOState, batch: PackedGSPOBatch) -> tuple[GSPOState, dict[str, jax.Array]]:
        use_lora = state.lora_params is not None

        if use_lora:
            def loss_fn(lora_p):
                return gspo_loss_and_metrics(
                    state.base_params,
                    lora_p,
                    batch,
                    model_cfg,
                    gspo_cfg,
                    active_capacity,
                    max_docs_per_pack,
                    state.active_kl_coef,
                )

            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.lora_params)
            scaled_grads = jax.tree.map(lambda g: g * state.lr_scale, grads)
            updates, new_opt_state = tx.update(scaled_grads, state.opt_state, state.lora_params)
            new_lora = optax.apply_updates(state.lora_params, updates)
            new_base = state.base_params
        else:
            def loss_fn(base_p):
                return gspo_loss_and_metrics(
                    base_p,
                    None,
                    batch,
                    model_cfg,
                    gspo_cfg,
                    active_capacity,
                    max_docs_per_pack,
                    state.active_kl_coef,
                )

            (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(state.base_params)
            scaled_grads = jax.tree.map(lambda g: g * state.lr_scale, grads)
            updates, new_opt_state = tx.update(scaled_grads, state.opt_state, state.base_params)
            new_base = optax.apply_updates(state.base_params, updates)
            new_lora = None

        metrics = {**aux, **split_grad_norms(grads)}
        new_state = GSPOState(
            step=state.step + jnp.int32(1),
            base_params=new_base,
            lora_params=new_lora,
            opt_state=new_opt_state,
            active_kl_coef=state.active_kl_coef,
            lr_scale=state.lr_scale,
        )
        return new_state, metrics

    return train_step
