from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp
from jax import lax


def compact_active_tokens(
    hidden: jax.Array,
    targets: jax.Array,
    loss_mask: jax.Array,
    capacity: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Pack unmasked assistant tokens into a static [capacity, D] buffer with zero token-0 aliasing."""
    hidden_flat = hidden.reshape(-1, hidden.shape[-1])
    targets_flat = targets.reshape(-1)
    is_active = (loss_mask.reshape(-1) > 0) & (targets_flat >= 0)

    flat_indices = jnp.nonzero(is_active, size=capacity, fill_value=-1)[0]
    valid_mask = flat_indices >= 0
    safe_indices = jnp.where(valid_mask, flat_indices, 0)

    h_active = hidden_flat[safe_indices]
    y_active = jnp.where(valid_mask, targets_flat[safe_indices], 0).astype(jnp.int32)
    return h_active, y_active, valid_mask, flat_indices


def _pad_to_multiple(x: jax.Array, axis: int, multiple: int) -> tuple[jax.Array, int]:
    size = x.shape[axis]
    rem = size % multiple
    if rem == 0:
        return x, 0
    pad = multiple - rem
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (0, pad)
    return jnp.pad(x, pad_width), pad


@partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _chunked_logprobs_core(
    h_active: jax.Array,
    lm_head_w: jax.Array,
    y_active: jax.Array,
    token_chunk_size: int,
    vocab_chunk_size: int,
) -> tuple[jax.Array, jax.Array]:
    log_probs, entropy, _ = _chunked_logprobs_fwd_impl(
        h_active, lm_head_w, y_active, token_chunk_size, vocab_chunk_size
    )
    return log_probs, entropy


def _chunked_logprobs_fwd_impl(
    h_active: jax.Array,
    lm_head_w: jax.Array,
    y_active: jax.Array,
    token_chunk_size: int,
    vocab_chunk_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    t_orig, d_model = h_active.shape
    v_orig = lm_head_w.shape[1]

    t_chunk = min(token_chunk_size, t_orig)
    v_chunk = min(vocab_chunk_size, v_orig)

    h_pad, t_pad = _pad_to_multiple(h_active, 0, t_chunk)
    y_pad, _ = _pad_to_multiple(y_active, 0, t_chunk)
    w_pad, v_pad = _pad_to_multiple(lm_head_w, 1, v_chunk)

    n_t = h_pad.shape[0] // t_chunk
    n_v = w_pad.shape[1] // v_chunk

    h_chunks = h_pad.reshape(n_t, t_chunk, d_model)
    y_chunks = y_pad.reshape(n_t, t_chunk)
    w_chunks = w_pad.reshape(d_model, n_v, v_chunk).transpose(1, 0, 2)
    v_starts = jnp.arange(n_v, dtype=jnp.int32) * v_chunk

    def scan_tokens(_carry, tok_inputs):
        h_c, y_c = tok_inputs

        def scan_vocab(v_carry, v_inputs):
            m_prev, l_prev, z_y_prev, ez_prev = v_carry
            w_c, v_start = v_inputs

            logits = jnp.matmul(h_c, w_c, preferred_element_type=jnp.float32)
            v_idx = v_start + jnp.arange(v_chunk, dtype=jnp.int32)
            valid_v = v_idx < v_orig
            logits = jnp.where(valid_v[None, :], logits, -1e30)

            m_tile = jnp.max(logits, axis=-1)
            m_new = jnp.maximum(m_prev, m_tile)
            alpha = jnp.exp(m_prev - m_new)
            exp_tile = jnp.where(valid_v[None, :], jnp.exp(logits - m_new[:, None]), 0.0)
            l_new = l_prev * alpha + jnp.sum(exp_tile, axis=-1)
            ez_new = ez_prev * alpha + jnp.sum(
                jnp.where(valid_v[None, :], exp_tile * logits, 0.0), axis=-1
            )

            in_tile = (y_c >= v_start) & (y_c < v_start + v_chunk) & (y_c < v_orig)
            local_y = jnp.where(in_tile, y_c - v_start, 0)
            gathered = jnp.take_along_axis(logits, local_y[:, None], axis=-1).squeeze(-1)
            z_y_new = jnp.where(in_tile, gathered, z_y_prev)

            return (m_new, l_new, z_y_new, ez_new), None

        init_v = (
            jnp.full((t_chunk,), -1e30, dtype=jnp.float32),
            jnp.zeros((t_chunk,), dtype=jnp.float32),
            jnp.zeros((t_chunk,), dtype=jnp.float32),
            jnp.zeros((t_chunk,), dtype=jnp.float32),
        )
        (m_fin, l_fin, z_y_fin, ez_fin), _ = lax.scan(scan_vocab, init_v, (w_chunks, v_starts))
        lse = m_fin + jnp.log(jnp.maximum(l_fin, 1e-30))
        log_p = z_y_fin - lse
        expected_z = ez_fin / jnp.maximum(l_fin, 1e-30)
        ent = lse - expected_z
        return None, (log_p, ent, lse)

    _, (log_p_chunks, ent_chunks, lse_chunks) = lax.scan(scan_tokens, None, (h_chunks, y_chunks))
    log_p = log_p_chunks.reshape(-1)[:t_orig]
    ent = ent_chunks.reshape(-1)[:t_orig]
    lse = lse_chunks.reshape(-1)[:t_orig]
    return log_p, ent, lse


def _chunked_logprobs_fwd(
    h_active: jax.Array,
    lm_head_w: jax.Array,
    y_active: jax.Array,
    token_chunk_size: int,
    vocab_chunk_size: int,
):
    log_p, ent, lse = _chunked_logprobs_fwd_impl(
        h_active, lm_head_w, y_active, token_chunk_size, vocab_chunk_size
    )
    return (log_p, ent), (h_active, lm_head_w, y_active, lse)


def _chunked_logprobs_bwd(
    token_chunk_size: int,
    vocab_chunk_size: int,
    res,
    ct,
):
    h_active, lm_head_w, y_active, lse = res
    g_logp, _g_ent = ct

    t_orig, d_model = h_active.shape
    v_orig = lm_head_w.shape[1]

    t_chunk = min(token_chunk_size, t_orig)
    v_chunk = min(vocab_chunk_size, v_orig)

    h_pad, _ = _pad_to_multiple(h_active, 0, t_chunk)
    y_pad, _ = _pad_to_multiple(y_active, 0, t_chunk)
    lse_pad, _ = _pad_to_multiple(lse, 0, t_chunk)
    g_pad, _ = _pad_to_multiple(g_logp.astype(jnp.float32), 0, t_chunk)
    w_pad, _ = _pad_to_multiple(lm_head_w, 1, v_chunk)

    n_t = h_pad.shape[0] // t_chunk
    n_v = w_pad.shape[1] // v_chunk

    h_chunks = h_pad.reshape(n_t, t_chunk, d_model)
    y_chunks = y_pad.reshape(n_t, t_chunk)
    lse_chunks = lse_pad.reshape(n_t, t_chunk)
    g_chunks = g_pad.reshape(n_t, t_chunk)
    w_chunks = w_pad.reshape(d_model, n_v, v_chunk).transpose(1, 0, 2)
    v_starts = jnp.arange(n_v, dtype=jnp.int32) * v_chunk

    def scan_vocab_bwd(_carry, v_inputs):
        w_c, v_start = v_inputs
        v_idx = v_start + jnp.arange(v_chunk, dtype=jnp.int32)
        valid_v = v_idx < v_orig

        def scan_tokens_inner(dw_acc, tok_inputs):
            h_c, y_c, lse_c, g_c = tok_inputs
            logits = jnp.matmul(h_c, w_c, preferred_element_type=jnp.float32)
            probs = jnp.where(valid_v[None, :], jnp.exp(logits - lse_c[:, None]), 0.0)

            in_tile = (y_c >= v_start) & (y_c < v_start + v_chunk) & (y_c < v_orig)
            local_y = jnp.where(in_tile, y_c - v_start, 0)
            one_hot = jax.nn.one_hot(local_y, v_chunk, dtype=jnp.float32) * in_tile[:, None]

            d_logits = g_c[:, None] * (one_hot - probs)
            d_logits = jnp.where(valid_v[None, :], d_logits, 0.0)

            dh_c = jnp.matmul(d_logits, w_c.T.astype(jnp.float32), preferred_element_type=jnp.float32)
            dw_c = jnp.matmul(h_c.T.astype(jnp.float32), d_logits, preferred_element_type=jnp.float32)
            return dw_acc + dw_c, dh_c

        dw_tile, dh_chunks = lax.scan(
            scan_tokens_inner,
            jnp.zeros((d_model, v_chunk), dtype=jnp.float32),
            (h_chunks, y_chunks, lse_chunks, g_chunks),
        )
        return None, (dw_tile, dh_chunks)

    _, (dw_tiles, dh_by_vocab) = lax.scan(scan_vocab_bwd, None, (w_chunks, v_starts))
    dh_full = jnp.sum(dh_by_vocab, axis=0).reshape(-1, d_model)[:t_orig].astype(h_active.dtype)
    dw_full = dw_tiles.transpose(1, 0, 2).reshape(d_model, -1)[:, :v_orig].astype(lm_head_w.dtype)
    return dh_full, dw_full, None


_chunked_logprobs_core.defvjp(_chunked_logprobs_fwd, _chunked_logprobs_bwd)


def active_compacted_logprobs(
    hidden: jax.Array,
    lm_head_w: jax.Array,
    targets: jax.Array,
    loss_mask: jax.Array,
    capacity: int,
    token_chunk_size: int = 1024,
    vocab_chunk_size: int = 16_384,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute compacted assistant log-probs and exact Shannon entropy without dense logits."""
    h_active, y_active, valid_mask, flat_indices = compact_active_tokens(
        hidden, targets, loss_mask, capacity
    )
    log_p, entropy = _chunked_logprobs_core(
        h_active, lm_head_w, y_active, token_chunk_size, vocab_chunk_size
    )
    log_p = jnp.where(valid_mask, log_p, 0.0)
    entropy = jnp.where(valid_mask, lax.stop_gradient(entropy), 0.0)
    return log_p, entropy, valid_mask, flat_indices


def active_compacted_cce_loss(
    hidden: jax.Array,
    lm_head_w: jax.Array,
    targets: jax.Array,
    loss_mask: jax.Array,
    capacity: int,
    token_chunk_size: int = 1024,
    vocab_chunk_size: int = 16_384,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Active-Token Compacted Cut Cross-Entropy loss with exact gradients."""
    log_p, entropy, valid_mask, _ = active_compacted_logprobs(
        hidden,
        lm_head_w,
        targets,
        loss_mask,
        capacity=capacity,
        token_chunk_size=token_chunk_size,
        vocab_chunk_size=vocab_chunk_size,
    )
    valid_f = valid_mask.astype(jnp.float32)
    denom = jnp.maximum(jnp.sum(valid_f), 1.0)
    loss = -jnp.sum(log_p * valid_f) / denom
    mean_entropy = jnp.sum(entropy * valid_f) / denom
    return loss, {
        "active_tokens": jnp.sum(valid_f),
        "token_entropy": mean_entropy,
    }
