"""Pure JAX Group Sequence Policy Optimization (GSPO) loss and Prefix-DAG trainer.

Implements:
  - Safeguarded group-relative advantage normalization (std floor + non-positive
    failure clamp so negative penalties never reward failed siblings).
  - Sequence-level length-normalized importance ratio s_i(theta) over masked
    assistant tokens only.
  - Reference-free GSPO objective with DAPO asymmetric clipping (0.20 / 0.28).
  - Prefix-DAG shared-state GSPO (runs shared prompt/exploration prefix once,
    fans out G suffixes from saved GDN/KV state with exact gradient aggregation).
  - Chunked vocabulary log-prob computation for large vocabularies (V=248,320).
"""

from __future__ import annotations

from typing import Any, Callable

import jax
import jax.numpy as jnp


def compute_group_advantages(
    rewards: jax.Array,
    *,
    clamp_non_positive_failures: bool = True,
    std_floor: float = 0.25,
    drop_zero_variance_groups: bool = True,
) -> tuple[jax.Array, jax.Array]:
    """Compute safeguarded group-relative advantages.

    Args:
      rewards: Array of shape ``[G]`` or ``[B_groups, G]``.
      clamp_non_positive_failures: If True, any rollout with ``reward <= 0.0``
        is clamped to ``advantage <= 0.0`` so penalizing one bad rollout never
        rewards its failed siblings.
      std_floor: Minimum denominator for group std normalization, preventing
        tiny spreads from exploding gradients.
      drop_zero_variance_groups: Zero out groups where all rewards are identical.

    Returns:
      ``(advantages, group_active_mask)`` where ``advantages`` has the same
      shape as ``rewards`` and ``group_active_mask`` has shape ``rewards.shape[:-1]``.
    """
    r = jnp.asarray(rewards, dtype=jnp.float32)
    mean = jnp.mean(r, axis=-1, keepdims=True)
    raw_std = jnp.std(r, axis=-1, keepdims=True)
    spread = jnp.max(r, axis=-1, keepdims=True) - jnp.min(r, axis=-1, keepdims=True)
    has_variance = spread > 1e-8

    denom = jnp.maximum(raw_std, jnp.asarray(std_floor, dtype=jnp.float32))
    adv = (r - mean) / denom

    if clamp_non_positive_failures:
        adv = jnp.where(r <= 0.0, jnp.minimum(adv, 0.0), adv)

    if drop_zero_variance_groups:
        adv = jnp.where(has_variance, adv, 0.0)

    group_active_mask = jnp.any(jnp.abs(adv) > 1e-8, axis=-1)
    return adv, group_active_mask


def sequence_importance_ratio(
    new_logprobs: jax.Array,
    old_logprobs: jax.Array,
    assistant_mask: jax.Array,
    *,
    max_log_ratio: float = 20.0,
) -> tuple[jax.Array, jax.Array]:
    """Length-normalized sequence importance ratio s_i(theta) over assistant tokens.

    Computes:
        s_i(theta) = exp( sum_t [ mask_t * (log pi_new(t) - log pi_old(t)) ] / |y_i| )
    where |y_i| = sum_t mask_t excludes system, user, and tool-output tokens.
    """
    mask = jnp.asarray(assistant_mask, dtype=jnp.float32)
    diff = (
        jnp.asarray(new_logprobs, dtype=jnp.float32)
        - jnp.asarray(old_logprobs, dtype=jnp.float32)
    ) * mask
    token_count = jnp.maximum(jnp.sum(mask, axis=-1), 1.0)
    mean_log_ratio = jnp.sum(diff, axis=-1) / token_count
    safe_log_ratio = jnp.clip(mean_log_ratio, -max_log_ratio, max_log_ratio)
    return jnp.exp(safe_log_ratio), mean_log_ratio


def gspo_objective_from_logprobs(
    new_logprobs: jax.Array,
    old_logprobs: jax.Array,
    assistant_mask: jax.Array,
    advantages: jax.Array,
    *,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    group_mask: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute reference-free GSPO loss and diagnostics from token log-probs.

    Supports both single-group ``[G, S]`` and batched ``[B_groups, G, S]`` inputs.
    """
    s_i, mean_log_ratio = sequence_importance_ratio(
        new_logprobs, old_logprobs, assistant_mask
    )
    adv = jnp.asarray(advantages, dtype=jnp.float32)
    clipped_s = jnp.clip(s_i, 1.0 - clip_low, 1.0 + clip_high)

    unclipped = s_i * adv
    clipped = clipped_s * adv
    surrogate = jnp.minimum(unclipped, clipped)

    # Mask out dropped zero-variance groups cleanly
    if group_mask is not None:
        g_mask = jnp.asarray(group_mask, dtype=jnp.float32)
        if g_mask.ndim < surrogate.ndim:
            g_mask = g_mask[..., None]
        weights = jnp.broadcast_to(g_mask, surrogate.shape)
    else:
        weights = jnp.ones_like(surrogate, dtype=jnp.float32)

    denom = jnp.maximum(jnp.sum(weights), 1.0)
    loss = -jnp.sum(surrogate * weights) / denom

    is_clipped = (clipped < unclipped - 1e-12).astype(jnp.float32)
    clip_fraction = jnp.sum(is_clipped * weights) / denom
    approx_kl = jnp.sum(0.5 * jnp.square(mean_log_ratio) * weights) / denom
    mean_ratio = jnp.sum(s_i * weights) / denom

    metrics = {
        "loss": loss,
        "clip_fraction": clip_fraction,
        "approx_kl": approx_kl,
        "mean_ratio": mean_ratio,
    }
    return loss, metrics


def chunked_token_logprobs(
    hidden_states: jax.Array,
    lm_head_weight: jax.Array,
    target_ids: jax.Array,
    *,
    vocab_chunk_size: int = 16384,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact target log-probs and token entropy without materializing [N, V] logits.

    Args:
      hidden_states: ``[N, D]`` hidden representations for active positions.
      lm_head_weight: ``[D, V]`` output projection matrix.
      target_ids: ``[N]`` integer target token IDs in ``[0, V)``.
      vocab_chunk_size: Vocabulary tile size for online log-sum-exp.

    Returns:
      ``(target_logprobs, token_entropy)`` each of shape ``[N]`` in FP32.
    """
    h = jnp.asarray(hidden_states, dtype=jnp.float32)
    w = jnp.asarray(lm_head_weight, dtype=jnp.float32)
    targets = jnp.asarray(target_ids, dtype=jnp.int32)

    n_tokens, d_model = h.shape
    vocab_size = w.shape[1]
    chunk = min(int(vocab_chunk_size), vocab_size)
    pad = (-vocab_size) % chunk
    if pad:
        w_padded = jnp.pad(w, ((0, 0), (0, pad)), constant_values=0.0)
    else:
        w_padded = w
    n_chunks = w_padded.shape[1] // chunk
    w_chunks = w_padded.reshape(d_model, n_chunks, chunk).transpose(1, 0, 2)

    # First pass: online max and sum-exp + target logit
    def _lse_body(carry, xs):
        max_val, sum_exp, target_logit = carry
        w_c, chunk_idx = xs
        logits = h @ w_c  # [N, chunk]
        # Mask padded vocab entries beyond vocab_size
        col_ids = chunk_idx * chunk + jnp.arange(chunk, dtype=jnp.int32)
        valid_col = col_ids < vocab_size
        logits = jnp.where(valid_col[None, :], logits, -1e30)

        chunk_max = jnp.max(logits, axis=-1)
        new_max = jnp.maximum(max_val, chunk_max)
        sum_exp = sum_exp * jnp.exp(max_val - new_max) + jnp.sum(
            jnp.exp(logits - new_max[:, None]), axis=-1
        )

        # Extract target logit if target falls in this chunk
        local_idx = targets - chunk_idx * chunk
        in_chunk = (local_idx >= 0) & (local_idx < chunk)
        safe_idx = jnp.where(in_chunk, local_idx, 0)
        gathered = logits[jnp.arange(n_tokens), safe_idx]
        target_logit = jnp.where(in_chunk, gathered, target_logit)

        return (new_max, sum_exp, target_logit), None

    init_carry = (
        jnp.full((n_tokens,), -1e30, dtype=jnp.float32),
        jnp.zeros((n_tokens,), dtype=jnp.float32),
        jnp.zeros((n_tokens,), dtype=jnp.float32),
    )
    (final_max, final_sum_exp, target_logit), _ = jax.lax.scan(
        _lse_body,
        init_carry,
        (w_chunks, jnp.arange(n_chunks, dtype=jnp.int32)),
    )
    lse = final_max + jnp.log(jnp.maximum(final_sum_exp, 1e-30))
    target_logprobs = target_logit - lse

    # Second pass: exact token entropy H(p) = -sum_v p_v * log p_v
    def _entropy_body(ent_acc, xs):
        w_c, chunk_idx = xs
        logits = h @ w_c
        col_ids = chunk_idx * chunk + jnp.arange(chunk, dtype=jnp.int32)
        valid_col = col_ids < vocab_size
        log_p = jnp.where(valid_col[None, :], logits - lse[:, None], -1e30)
        p = jnp.where(valid_col[None, :], jnp.exp(log_p), 0.0)
        ent_acc = ent_acc - jnp.sum(jnp.where(valid_col[None, :], p * log_p, 0.0), axis=-1)
        return ent_acc, None

    token_entropy, _ = jax.lax.scan(
        _entropy_body,
        jnp.zeros((n_tokens,), dtype=jnp.float32),
        (w_chunks, jnp.arange(n_chunks, dtype=jnp.int32)),
    )
    return target_logprobs, token_entropy


def flat_gspo_loss(
    params: Any,
    forward_logprobs_fn: Callable[[Any, jax.Array], tuple[jax.Array, jax.Array]],
    token_ids: jax.Array,
    old_logprobs: jax.Array,
    assistant_mask: jax.Array,
    advantages: jax.Array,
    *,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    group_mask: jax.Array | None = None,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Standard flat GSPO loss evaluating every rollout independently."""
    new_logprobs, token_entropy = forward_logprobs_fn(params, token_ids)
    loss, metrics = gspo_objective_from_logprobs(
        new_logprobs=new_logprobs,
        old_logprobs=old_logprobs,
        assistant_mask=assistant_mask,
        advantages=advantages,
        clip_low=clip_low,
        clip_high=clip_high,
        group_mask=group_mask,
    )
    mask = jnp.asarray(assistant_mask, dtype=jnp.float32)
    metrics["mean_entropy"] = jnp.sum(token_entropy * mask) / jnp.maximum(
        jnp.sum(mask), 1.0
    )
    return loss, metrics


def prefix_dag_gspo_loss(
    params: Any,
    prefix_forward_fn: Callable[[Any, jax.Array], tuple[jax.Array, jax.Array, Any]],
    suffix_forward_fn: Callable[[Any, jax.Array, Any], tuple[jax.Array, jax.Array]],
    prefix_ids: jax.Array,
    suffix_ids: jax.Array,
    old_logprobs: jax.Array,
    assistant_mask: jax.Array,
    advantages: jax.Array,
    *,
    clip_low: float = 0.20,
    clip_high: float = 0.28,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Prefix-DAG shared-state GSPO loss for a single forked group of G rollouts.

    Runs ``prefix_forward_fn`` ONCE on ``prefix_ids`` (shape ``[1, L_p]``),
    checkpoints the recurrent GDN state + full-attention prefix KV cache in
    ``carry_state``, then evaluates all ``G`` suffixes (``[G, L_s]``) in parallel.
    JAX autodiff sums all ``G`` branch gradients back into ``prefix_forward_fn``
    in a single backward pass, giving exact mathematical equivalence to flat GSPO.
    """
    prefix_logprobs, prefix_entropy, carry_state = prefix_forward_fn(params, prefix_ids)
    group_size = suffix_ids.shape[0]

    # Broadcast shared carry_state leaves from batch=1 to batch=G
    broadcast_state = jax.tree_util.tree_map(
        lambda x: jnp.broadcast_to(x, (group_size,) + x.shape[1:]), carry_state
    )
    suffix_logprobs, suffix_entropy = suffix_forward_fn(
        params, suffix_ids, broadcast_state
    )

    prefix_lp_tiled = jnp.broadcast_to(
        prefix_logprobs, (group_size, prefix_logprobs.shape[1])
    )
    prefix_ent_tiled = jnp.broadcast_to(
        prefix_entropy, (group_size, prefix_entropy.shape[1])
    )
    full_new_logprobs = jnp.concatenate([prefix_lp_tiled, suffix_logprobs], axis=1)
    full_entropy = jnp.concatenate([prefix_ent_tiled, suffix_entropy], axis=1)

    loss, metrics = gspo_objective_from_logprobs(
        new_logprobs=full_new_logprobs,
        old_logprobs=old_logprobs,
        assistant_mask=assistant_mask,
        advantages=advantages,
        clip_low=clip_low,
        clip_high=clip_high,
    )
    mask = jnp.asarray(assistant_mask, dtype=jnp.float32)
    metrics["mean_entropy"] = jnp.sum(full_entropy * mask) / jnp.maximum(
        jnp.sum(mask), 1.0
    )
    return loss, metrics
