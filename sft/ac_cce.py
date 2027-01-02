"""Active-Token Compacted Cut Cross-Entropy (AC-CCE) in pure JAX.

Compacts only assistant-loss positions (`loss_mask > 0`) up to a static
capacity `active_cap`, then computes exact masked cross-entropy and token
entropy by tiling over token and vocabulary chunks via `jax.lax.scan` without
ever materializing `[B, S, V]` or `[T_cap, V]` logit tensors.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp


def compact_active_tokens(
    hidden_states: jax.Array,
    labels: jax.Array,
    loss_mask: jax.Array,
    *,
    active_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Gather `loss_mask > 0` positions into a static `[active_cap, D]` buffer.

    Returns `(compact_hidden, compact_labels, valid_mask, overflow_tokens)`.
    """
    cap = int(active_cap)
    if cap <= 0:
        raise ValueError(f"active_cap must be positive, got {active_cap}")

    d_model = hidden_states.shape[-1]
    h_flat = hidden_states.reshape(-1, d_model)
    labels_flat = labels.reshape(-1).astype(jnp.int32)
    active_cond = loss_mask.reshape(-1) > 0

    active_count = jnp.sum(active_cond.astype(jnp.int32))
    overflow = jnp.maximum(active_count - jnp.asarray(cap, dtype=jnp.int32), 0)

    (idx,) = jnp.nonzero(active_cond, size=cap, fill_value=-1)
    valid = idx >= 0
    safe_idx = jnp.where(valid, idx, 0)

    compact_hidden = jnp.where(
        valid[:, None],
        h_flat[safe_idx],
        jnp.asarray(0, dtype=h_flat.dtype),
    )
    compact_labels = jnp.where(
        valid,
        labels_flat[safe_idx],
        jnp.asarray(0, dtype=jnp.int32),
    )
    return compact_hidden, compact_labels, valid, overflow


@partial(jax.checkpoint, static_argnums=(3, 4))
def _cce_token_chunk(
    h_tc: jax.Array,
    y_tc: jax.Array,
    w_chunks: jax.Array,
    vocab_size: int,
    v_chunk: int,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact per-token NLL and entropy for one `[t_chunk, D]` tile."""
    t_chunk = h_tc.shape[0]
    n_v = w_chunks.shape[0]
    v_indices = jnp.arange(n_v, dtype=jnp.int32)
    row_indices = jnp.arange(t_chunk, dtype=jnp.int32)

    @jax.checkpoint
    def _lse_step(carry, xs):
        max_val, sum_exp, target_logit = carry
        w_vc, v_idx = xs
        logits = h_tc @ w_vc  # [t_chunk, v_chunk]
        col_ids = v_idx * v_chunk + jnp.arange(v_chunk, dtype=jnp.int32)
        valid_col = col_ids < vocab_size
        masked_logits = jnp.where(valid_col[None, :], logits, -1e30)

        chunk_max = jnp.max(masked_logits, axis=-1)
        new_max = jnp.maximum(max_val, chunk_max)
        exp_vals = jnp.where(
            valid_col[None, :],
            jnp.exp(masked_logits - new_max[:, None]),
            0.0,
        )
        sum_exp = sum_exp * jnp.exp(max_val - new_max) + jnp.sum(exp_vals, axis=-1)

        local_idx = y_tc - v_idx * v_chunk
        in_chunk = (local_idx >= 0) & (local_idx < v_chunk)
        safe_col = jnp.where(in_chunk, local_idx, 0)
        gathered = masked_logits[row_indices, safe_col]
        target_logit = jnp.where(in_chunk, gathered, target_logit)

        return (new_max, sum_exp, target_logit), None

    init_lse = (
        jnp.full((t_chunk,), -1e30, dtype=jnp.float32),
        jnp.zeros((t_chunk,), dtype=jnp.float32),
        jnp.zeros((t_chunk,), dtype=jnp.float32),
    )
    (final_max, final_sum_exp, target_logit), _ = jax.lax.scan(
        _lse_step, init_lse, (w_chunks, v_indices)
    )
    lse = final_max + jnp.log(jnp.maximum(final_sum_exp, 1e-30))
    token_nll = lse - target_logit

    @jax.checkpoint
    def _entropy_step(ent_acc, xs):
        w_vc, v_idx = xs
        logits = h_tc @ w_vc
        col_ids = v_idx * v_chunk + jnp.arange(v_chunk, dtype=jnp.int32)
        valid_col = col_ids < vocab_size
        log_p = jnp.where(valid_col[None, :], logits - lse[:, None], 0.0)
        p = jnp.where(valid_col[None, :], jnp.exp(log_p), 0.0)
        ent_acc = ent_acc - jnp.sum(
            jnp.where(valid_col[None, :], p * log_p, 0.0), axis=-1
        )
        return ent_acc, None

    token_entropy, _ = jax.lax.scan(
        _entropy_step,
        jnp.zeros((t_chunk,), dtype=jnp.float32),
        (w_chunks, v_indices),
    )
    return token_nll, token_entropy


def ac_cce_loss_and_entropy(
    hidden_states: jax.Array,
    lm_head_weight: jax.Array,
    labels: jax.Array,
    loss_mask: jax.Array,
    *,
    active_cap: int,
    token_chunk_size: int = 1024,
    vocab_chunk_size: int = 16384,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute exact masked cross-entropy loss and entropy via tiled AC-CCE."""
    if token_chunk_size <= 0:
        raise ValueError(f"token_chunk_size must be positive, got {token_chunk_size}")
    if vocab_chunk_size <= 0:
        raise ValueError(f"vocab_chunk_size must be positive, got {vocab_chunk_size}")

    h_cap, y_cap, valid_cap, overflow = compact_active_tokens(
        hidden_states, labels, loss_mask, active_cap=active_cap
    )

    h_f32 = h_cap.astype(jnp.float32)
    w_f32 = lm_head_weight.astype(jnp.float32)
    t_cap, d_model = h_f32.shape
    vocab_size = w_f32.shape[1]

    t_chunk = max(1, min(int(token_chunk_size), t_cap))
    t_pad = (-t_cap) % t_chunk
    if t_pad:
        h_padded = jnp.pad(h_f32, ((0, t_pad), (0, 0)), constant_values=0.0)
        y_padded = jnp.pad(y_cap, (0, t_pad), constant_values=0)
    else:
        h_padded = h_f32
        y_padded = y_cap

    n_t = h_padded.shape[0] // t_chunk
    h_chunks = h_padded.reshape(n_t, t_chunk, d_model)
    y_chunks = y_padded.reshape(n_t, t_chunk)

    v_chunk = max(1, min(int(vocab_chunk_size), vocab_size))
    v_pad = (-vocab_size) % v_chunk
    if v_pad:
        w_padded = jnp.pad(w_f32, ((0, 0), (0, v_pad)), constant_values=0.0)
    else:
        w_padded = w_f32

    n_v = w_padded.shape[1] // v_chunk
    w_chunks = w_padded.reshape(d_model, n_v, v_chunk).transpose(1, 0, 2)

    def _scan_tokens(_, xs):
        h_tc, y_tc = xs
        nll_tc, ent_tc = _cce_token_chunk(
            h_tc, y_tc, w_chunks, vocab_size, v_chunk
        )
        return None, (nll_tc, ent_tc)

    _, (nll_chunks, ent_chunks) = jax.lax.scan(_scan_tokens, None, (h_chunks, y_chunks))
    token_nll = nll_chunks.reshape(-1)[:t_cap]
    token_entropy = ent_chunks.reshape(-1)[:t_cap]

    valid_f32 = valid_cap.astype(jnp.float32)
    active_f32 = jnp.sum(valid_f32)
    denom = jnp.maximum(active_f32, 1.0)
    mean_loss = jnp.sum(token_nll * valid_f32) / denom
    mean_entropy = jnp.sum(token_entropy * valid_f32) / denom

    metrics = {
        "mean_entropy": mean_entropy,
        "active_tokens": jnp.sum(valid_cap.astype(jnp.int32)),
        "overflow_tokens": overflow,
    }
    return mean_loss, metrics
