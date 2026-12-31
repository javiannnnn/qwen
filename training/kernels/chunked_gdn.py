from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import lax


def _block_invert_unit_lower_triangular(strict_lower: jax.Array) -> jax.Array:
    """Invert (I + L) via recursive block-doubling in FP32 for TPU MXU parallelism."""
    c = strict_lower.shape[-1]
    eye = jnp.eye(c, dtype=jnp.float32)
    inv = eye - strict_lower

    step = 2
    while step < c:
        n_blocks = c // step
        m_blocks = inv.reshape(*strict_lower.shape[:-2], n_blocks, step, n_blocks, step)
        if step * 2 <= c:
            half = step
            n_pairs = c // (2 * half)
            l_reshaped = strict_lower.reshape(*strict_lower.shape[:-2], n_pairs, 2, half, n_pairs, 2, half)
            inv_reshaped = inv.reshape(*strict_lower.shape[:-2], n_pairs, 2, half, n_pairs, 2, half)

            diag_idx = jnp.arange(n_pairs)
            a_inv = inv_reshaped[..., diag_idx, 0, :, diag_idx, 0, :]
            d_inv = inv_reshaped[..., diag_idx, 1, :, diag_idx, 1, :]
            b_blk = l_reshaped[..., diag_idx, 1, :, diag_idx, 0, :]

            # Off-diagonal block of (I + L)^{-1}: -D^{-1} B A^{-1}
            off = -jnp.einsum(
                "...ij,...jk,...kl->...il", d_inv, b_blk, a_inv, precision=lax.Precision.HIGHEST
            )
            inv_reshaped = inv_reshaped.at[..., diag_idx, 1, :, diag_idx, 0, :].set(off)
            inv = inv_reshaped.reshape(strict_lower.shape)
        step *= 2

    # Final exact refinement for any non-power-of-two chunk size via triangular solve
    if (c & (c - 1)) != 0:
        inv = lax.linalg.triangular_solve(
            eye + strict_lower,
            jnp.broadcast_to(eye, strict_lower.shape),
            left_side=True,
            lower=True,
            unit_diagonal=True,
        )
    return inv


def naive_gdn_scan(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    segment_ids: jax.Array | None = None,
    init_state: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Reference token-by-token Gated DeltaNet recurrence with exact segment_ids reset.

    Shapes:
      q, k: [B, S, H_k, D]
      v:    [B, S, H_v, D]
      beta: [B, S, H_v] in (0, 1)
      decay:[B, S, H_v] in (0, 1] (per-step retention factor exp(g_t))
      segment_ids: [B, S] int32 (0 = padding, >=1 = document id)
    """
    bsz, seq_len, h_k, d = q.shape
    h_v = v.shape[2]
    repeats = h_v // h_k

    q_rep = jnp.repeat(q.astype(jnp.float32), repeats, axis=2)
    k_rep = jnp.repeat(k.astype(jnp.float32), repeats, axis=2)
    v_f = v.astype(jnp.float32)
    beta_f = beta.astype(jnp.float32)
    decay_f = decay.astype(jnp.float32)

    if segment_ids is None:
        seg = jnp.ones((bsz, seq_len), dtype=jnp.int32)
    else:
        seg = segment_ids.astype(jnp.int32)

    if init_state is None:
        s0 = jnp.zeros((bsz, h_v, d, d), dtype=jnp.float32)
    else:
        s0 = init_state.astype(jnp.float32)

    prev_seg0 = seg[:, 0]

    def step_fn(carry, xs):
        s_prev, prev_seg = carry
        q_t, k_t, v_t, b_t, g_t, seg_t = xs

        same_doc = ((seg_t == prev_seg) & (seg_t > 0)).astype(jnp.float32)
        s_decayed = s_prev * (same_doc[:, None, None, None] * g_t[:, :, None, None])

        # Delta rule: S_t = g_t S_{t-1} + beta_t k_t (v_t - (g_t S_{t-1})^T k_t)^T
        pred_v = jnp.einsum("bhkd,bhk->bhd", s_decayed, k_t, precision=lax.Precision.HIGHEST)
        delta_v = b_t[:, :, None] * (v_t - pred_v)
        valid_tok = (seg_t > 0)[:, None, None, None]
        s_active = s_decayed + jnp.einsum("bhk,bhd->bhkd", k_t, delta_v, precision=lax.Precision.HIGHEST)
        s_new = jnp.where(valid_tok, s_active, s_prev)

        o_t = (
            jnp.einsum("bhk,bhkd->bhd", q_t, s_new, precision=lax.Precision.HIGHEST)
            * (seg_t > 0).astype(jnp.float32)[:, None, None]
        )
        next_seg = jnp.where(seg_t > 0, seg_t, prev_seg)
        return (s_new, next_seg), o_t

    xs = (
        jnp.swapaxes(q_rep, 0, 1),
        jnp.swapaxes(k_rep, 0, 1),
        jnp.swapaxes(v_f, 0, 1),
        jnp.swapaxes(beta_f, 0, 1),
        jnp.swapaxes(decay_f, 0, 1),
        jnp.swapaxes(seg, 0, 1),
    )
    (s_final, _), o_seq = lax.scan(step_fn, (s0, prev_seg0), xs)
    return jnp.swapaxes(o_seq, 0, 1).astype(v.dtype), s_final


def chunkwise_wy_gdn(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    beta: jax.Array,
    decay: jax.Array,
    segment_ids: jax.Array | None = None,
    chunk_size: int = 128,
    init_state: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Chunkwise WY Gated DeltaNet with GQA shared key Gram and exact segment_ids reset.

    Computes Q@K^T and K@K^T over H_k heads before broadcasting to H_v, uses FP32 block-doubling
    triangular inversion for intra-chunk WY factors, and resets recurrent state across document
    boundaries with zero leakage.
    """
    bsz, seq_len, h_k, d = q.shape
    h_v = v.shape[2]
    repeats = h_v // h_k
    c = min(chunk_size, seq_len)

    pad = (c - (seq_len % c)) % c
    if pad > 0:
        q = jnp.pad(q, ((0, 0), (0, pad), (0, 0), (0, 0)))
        k = jnp.pad(k, ((0, 0), (0, pad), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, pad), (0, 0), (0, 0)))
        beta = jnp.pad(beta, ((0, 0), (0, pad), (0, 0)))
        decay = jnp.pad(decay, ((0, 0), (0, pad), (0, 0)), constant_values=1.0)
        if segment_ids is None:
            seg = jnp.concatenate(
                [jnp.ones((bsz, seq_len), dtype=jnp.int32), jnp.zeros((bsz, pad), dtype=jnp.int32)],
                axis=1,
            )
        else:
            seg = jnp.pad(segment_ids.astype(jnp.int32), ((0, 0), (0, pad)))
    else:
        seg = jnp.ones((bsz, seq_len), dtype=jnp.int32) if segment_ids is None else segment_ids.astype(jnp.int32)

    n_chunks = q.shape[1] // c
    q_c = q.astype(jnp.float32).reshape(bsz, n_chunks, c, h_k, d)
    k_c = k.astype(jnp.float32).reshape(bsz, n_chunks, c, h_k, d)
    v_c = v.astype(jnp.float32).reshape(bsz, n_chunks, c, h_v, d)
    b_c = beta.astype(jnp.float32).reshape(bsz, n_chunks, c, h_v)
    log_g_c = jnp.log(jnp.clip(decay.astype(jnp.float32), 1e-6, 1.0)).reshape(bsz, n_chunks, c, h_v)
    seg_c = seg.reshape(bsz, n_chunks, c)

    # GQA-shared Gram matrices computed once over H_k heads, then broadcast to H_v.
    kk_hk = jnp.einsum("bnihd,bnjhd->bnhij", k_c, k_c, precision=lax.Precision.HIGHEST)
    qk_hk = jnp.einsum("bnihd,bnjhd->bnhij", q_c, k_c, precision=lax.Precision.HIGHEST)
    kk_hv = jnp.repeat(kk_hk, repeats, axis=2)
    qk_hv = jnp.repeat(qk_hk, repeats, axis=2)

    # Intra-chunk causal + same-segment mask
    tril_strict = jnp.tril(jnp.ones((c, c), dtype=jnp.bool_), k=-1)
    tril_incl = jnp.tril(jnp.ones((c, c), dtype=jnp.bool_), k=0)
    same_seg_mat = (seg_c[:, :, None, :, None] == seg_c[:, :, None, None, :]) & (seg_c[:, :, None, :, None] > 0)

    # Cumulative log-decay within each chunk (valid because cross-segment entries are masked out)
    cum_log_g = jnp.cumsum(log_g_c, axis=2)
    # Pairwise decay exp(cum_log_g[i] - cum_log_g[j]) for i >= j
    log_decay_diff = cum_log_g.transpose(0, 1, 3, 2)[..., :, None] - cum_log_g.transpose(0, 1, 3, 2)[..., None, :]
    log_decay_diff = jnp.where(tril_incl & same_seg_mat, jnp.clip(log_decay_diff, -40.0, 40.0), -40.0)
    decay_mat = jnp.where(tril_incl & same_seg_mat, jnp.exp(log_decay_diff), 0.0)

    b_hv = b_c.transpose(0, 1, 3, 2)
    strict_mask = tril_strict & same_seg_mat
    l_mat = jnp.where(strict_mask, b_hv[..., :, None] * decay_mat * kk_hv, 0.0)
    wy_inv = _block_invert_unit_lower_triangular(l_mat)

    # Pre-multiply intra-chunk scaled k and v factors
    k_hv = jnp.repeat(k_c, repeats, axis=3).transpose(0, 1, 3, 2, 4)
    q_hv = jnp.repeat(q_c, repeats, axis=3).transpose(0, 1, 3, 2, 4)
    v_hv = v_c.transpose(0, 1, 3, 2, 4)

    # First token's segment in each chunk determines whether each position inherits S_prev
    chunk_valid = seg_c > 0
    # Cumulative decay from start of chunk for tokens that share the incoming segment
    decay_from_start = jnp.exp(jnp.clip(cum_log_g.transpose(0, 1, 3, 2), -40.0, 40.0))

    if init_state is None:
        s0 = jnp.zeros((bsz, h_v, d, d), dtype=jnp.float32)
    else:
        s0 = init_state.astype(jnp.float32)
    prev_seg0 = seg[:, 0]

    def scan_chunks(carry, chunk_inputs):
        s_prev, prev_seg = carry
        wy_i, qk_i, dec_mat_i, dec_start_i, q_i, k_i, v_i, b_i, seg_i, valid_i = chunk_inputs

        # Positions inheriting s_prev must match prev_seg (and be non-padding)
        inherits_prev = ((seg_i == prev_seg[:, None]) & valid_i).astype(jnp.float32)
        gamma_prev = dec_start_i * inherits_prev[:, None, :]

        # u_i = wy_inv @ (b_i * (v_i - gamma_prev * (S_prev^T k_i)))
        s_prev_k = jnp.einsum("bhkd,bhck->bhcd", s_prev, k_i, precision=lax.Precision.HIGHEST)
        rhs = b_i[..., None] * (v_i - gamma_prev[..., None] * s_prev_k)
        rhs = rhs * valid_i[:, None, :, None].astype(jnp.float32)
        u_i = jnp.einsum("bhij,bhjd->bhid", wy_i, rhs, precision=lax.Precision.HIGHEST)

        # Output = gamma_prev * (q_i @ S_prev) + (decay_mat * qk_i) @ u_i
        o_inter = gamma_prev[..., None] * jnp.einsum(
            "bhck,bhkd->bhcd", q_i, s_prev, precision=lax.Precision.HIGHEST
        )
        o_intra = jnp.einsum("bhij,bhjd->bhid", dec_mat_i * qk_i, u_i, precision=lax.Precision.HIGHEST)
        o_chunk = (o_inter + o_intra) * valid_i[:, None, :, None].astype(jnp.float32)

        # Last valid segment in this chunk (fallback to prev_seg if all padding)
        pos_idx = jnp.arange(c, dtype=jnp.int32)[None, :]
        last_valid_pos = jnp.max(jnp.where(valid_i, pos_idx, 0), axis=-1)
        has_any_valid = jnp.any(valid_i, axis=-1)
        last_seg = jnp.where(
            has_any_valid,
            jnp.take_along_axis(seg_i, last_valid_pos[:, None], axis=-1).squeeze(-1),
            prev_seg,
        )

        # Decay of each token to the end of the last valid segment in this chunk
        last_cum_log_g = jnp.take_along_axis(
            jnp.log(jnp.maximum(dec_start_i, 1e-30)),
            last_valid_pos[:, None, None],
            axis=-1,
        )
        same_as_last = ((seg_i == last_seg[:, None]) & valid_i).astype(jnp.float32)
        dec_to_end = jnp.exp(
            jnp.clip(last_cum_log_g - jnp.log(jnp.maximum(dec_start_i, 1e-30)), -40.0, 40.0)
        ) * same_as_last[:, None, :]

        # Keep s_prev only if the last segment equals prev_seg (no document boundary reset)
        keep_prev = ((last_seg == prev_seg) & has_any_valid).astype(jnp.float32)
        carry_decay = jnp.where(
            has_any_valid[:, None],
            jnp.exp(jnp.clip(last_cum_log_g.squeeze(-1), -40.0, 40.0)) * keep_prev[:, None],
            jnp.ones((bsz, h_v), dtype=jnp.float32),
        )
        s_update = jnp.einsum("bhc,bhck,bhcd->bhkd", dec_to_end, k_i, u_i, precision=lax.Precision.HIGHEST)
        s_next = s_prev * carry_decay[:, :, None, None] + s_update

        return (s_next, last_seg), o_chunk.transpose(0, 2, 1, 3)

    chunk_xs = (
        jnp.swapaxes(wy_inv, 0, 1),
        jnp.swapaxes(qk_hv, 0, 1),
        jnp.swapaxes(decay_mat, 0, 1),
        jnp.swapaxes(decay_from_start, 0, 1),
        jnp.swapaxes(q_hv, 0, 1),
        jnp.swapaxes(k_hv, 0, 1),
        jnp.swapaxes(v_hv, 0, 1),
        jnp.swapaxes(b_hv, 0, 1),
        jnp.swapaxes(seg_c, 0, 1),
        jnp.swapaxes(chunk_valid, 0, 1),
    )
    (s_final, _), o_chunks = lax.scan(scan_chunks, (s0, prev_seg0), chunk_xs)
    o_full = jnp.swapaxes(o_chunks, 0, 1).reshape(bsz, n_chunks * c, h_v, d)[:, :seq_len]
    return o_full.astype(v.dtype), s_final
