"""Pure-JAX Qwen3.5-9B text backbone matching XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B.

Architecture:
  - 32 layers in a 3:1 hybrid layout (24 Gated DeltaNet + 8 Gated Full Attention).
  - Exact Qwen3.5 parameter layout: fused `in_proj_qkv`, `conv1d`, `A_log`, `dt_bias`,
    gated `norm`, fused `q_proj` (query + output gate), and zero-centered `1 + w` RMSNorm.
  - TPU-scale kernels: Pallas Splash Attention on TPU (tiled Flash-style scan fallback on
    CPU/GPU or Prefix-DAG suffixes so dense SxS matrices are never materialized) and
    chunkwise Gated DeltaNet recurrence with strict `segment_ids` resets.
  - Implements both Stage A `SFTModelAdapter` and Stage B `PolicyAdapter` (with exact
    Prefix-DAG carry state across GDN recurrent + conv1d states and Full-Attn KV cache).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp

from rl.gspo_loss import chunked_token_logprobs
from training.sharding import RematPolicy, apply_remat

QuantMode = Literal["bf16", "aqt_int8_fwd_bf16_bwd", "aqt_int8_fwdbwd"]


@dataclass(frozen=True)
class Qwen35Config:
    """Architecture config for MiMo-V2.6-Distill-Qwen-9B text backbone."""

    vocab_size: int = 248320
    hidden_size: int = 4096
    intermediate_size: int = 12288
    num_hidden_layers: int = 32
    full_attention_interval: int = 4
    attn_q_heads: int = 16
    attn_kv_heads: int = 4
    attn_head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    gdn_k_heads: int = 16
    gdn_v_heads: int = 32
    gdn_head_dim: int = 128
    gdn_conv_kernel: int = 4
    gdn_chunk_size: int = 128
    attn_block_size: int = 256
    rms_norm_eps: float = 1e-6
    quant_mode: QuantMode = "bf16"
    remat_policy: RematPolicy = "none"
    vocab_chunk_size: int = 16384

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) % self.full_attention_interval == 0

    @classmethod
    def from_hf_config(
        cls,
        path_or_dir: str | Path,
        *,
        quant_mode: QuantMode = "bf16",
        remat_policy: RematPolicy = "none",
        gdn_chunk_size: int = 128,
        vocab_chunk_size: int = 16384,
    ) -> Qwen35Config:
        """Load exact text backbone dimensions from a Hugging Face config.json."""
        p = Path(path_or_dir)
        cfg_file = p / "config.json" if p.is_dir() else p
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        tc = raw.get("text_config", raw)
        rope = tc.get("rope_parameters", {})
        return cls(
            vocab_size=int(tc.get("vocab_size", 248320)),
            hidden_size=int(tc.get("hidden_size", 4096)),
            intermediate_size=int(tc.get("intermediate_size", 12288)),
            num_hidden_layers=int(tc.get("num_hidden_layers", 32)),
            full_attention_interval=int(tc.get("full_attention_interval", 4)),
            attn_q_heads=int(tc.get("num_attention_heads", 16)),
            attn_kv_heads=int(tc.get("num_key_value_heads", 4)),
            attn_head_dim=int(tc.get("head_dim", 256)),
            partial_rotary_factor=float(
                rope.get("partial_rotary_factor", tc.get("partial_rotary_factor", 0.25))
            ),
            rope_theta=float(rope.get("rope_theta", tc.get("rope_theta", 10_000_000.0))),
            gdn_k_heads=int(tc.get("linear_num_key_heads", 16)),
            gdn_v_heads=int(tc.get("linear_num_value_heads", 32)),
            gdn_head_dim=int(tc.get("linear_key_head_dim", 128)),
            gdn_conv_kernel=int(tc.get("linear_conv_kernel_dim", 4)),
            gdn_chunk_size=gdn_chunk_size,
            rms_norm_eps=float(tc.get("rms_norm_eps", 1e-6)),
            quant_mode=quant_mode,
            remat_policy=remat_policy,
            vocab_chunk_size=vocab_chunk_size,
        )


def _rmsnorm_qwen35(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    """Zero-centered Qwen3.5 RMSNorm: rmsnorm(x) * (1.0 + weight)."""
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms * (1.0 + weight.astype(jnp.float32))).astype(x.dtype)


def _rmsnorm_plain(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(jnp.square(x_f32), axis=-1, keepdims=True) + eps)
    return (x_f32 * inv_rms * weight.astype(jnp.float32)).astype(x.dtype)


def _linear(x: jax.Array, w: jax.Array, quant_mode: QuantMode) -> jax.Array:
    if quant_mode == "bf16":
        return jnp.matmul(x, w, preferred_element_type=jnp.float32).astype(x.dtype)

    x_f32 = x.astype(jnp.float32)
    w_f32 = w.astype(jnp.float32)
    a_scale = jnp.maximum(jnp.max(jnp.abs(x_f32), axis=-1, keepdims=True), 1e-6) / 127.0
    w_scale = jnp.maximum(jnp.max(jnp.abs(w_f32), axis=0, keepdims=True), 1e-6) / 127.0
    a_q = jnp.clip(jnp.round(x_f32 / a_scale), -127.0, 127.0)
    w_q = jnp.clip(jnp.round(w_f32 / w_scale), -127.0, 127.0)

    a_ste = x_f32 + jax.lax.stop_gradient(a_q * a_scale - x_f32)
    w_ste = w_f32 + jax.lax.stop_gradient(w_q * w_scale - w_f32)
    if quant_mode == "aqt_int8_fwdbwd":
        return (a_ste @ w_ste).astype(x.dtype)

    y_quant = (a_q.astype(jnp.int8) @ w_q.astype(jnp.int8)).astype(jnp.float32) * (
        a_scale * w_scale
    )
    y_bf16 = x_f32 @ w_f32
    return (y_bf16 + jax.lax.stop_gradient(y_quant - y_bf16)).astype(x.dtype)


def _apply_partial_rope(
    x: jax.Array,
    position_ids: jax.Array,
    *,
    rotary_dim: int,
    theta: float,
) -> jax.Array:
    """Apply RoPE to the first `rotary_dim` channels of `[B, S, H, D]`."""
    if rotary_dim <= 0:
        return x
    x_rot = x[..., :rotary_dim].astype(jnp.float32)
    x_pass = x[..., rotary_dim:]
    inv_freq = 1.0 / (theta ** (jnp.arange(0, rotary_dim, 2, dtype=jnp.float32) / rotary_dim))
    angles = position_ids.astype(jnp.float32)[..., None] * inv_freq[None, None, :]
    cos = jnp.cos(angles)[:, :, None, :]
    sin = jnp.sin(angles)[:, :, None, :]
    x1, x2 = x_rot[..., ::2], x_rot[..., 1::2]
    rotated = jnp.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1).reshape(x_rot.shape)
    return jnp.concatenate([rotated.astype(x.dtype), x_pass], axis=-1)


def _swiglu_ffn(
    x: jax.Array,
    layer: dict[str, jax.Array],
    *,
    eps: float,
    quant_mode: QuantMode,
) -> jax.Array:
    h = _rmsnorm_qwen35(x, layer["post_attention_layernorm"], eps)
    gate = jax.nn.silu(_linear(h, layer["mlp_gate_proj"], quant_mode))
    up = _linear(h, layer["mlp_up_proj"], quant_mode)
    return x + _linear(gate * up, layer["mlp_down_proj"], quant_mode)


def _causal_depthwise_conv1d_segmented(
    x: jax.Array,
    weight: jax.Array,
    segment_ids: jax.Array,
    init_conv_state: tuple[jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    """Causal depthwise conv1d (`[B, S, C]`, weight `[C, K]`) with strict segment isolation."""
    bsz, seq_len, channels = x.shape
    k_size = weight.shape[1]
    pad_len = k_size - 1

    if init_conv_state is not None:
        prev_x, prev_seg = init_conv_state
    else:
        prev_x = jnp.zeros((bsz, pad_len, channels), dtype=x.dtype)
        prev_seg = jnp.zeros((bsz, pad_len), dtype=segment_ids.dtype)

    x_ext = jnp.concatenate([prev_x, x], axis=1)
    seg_ext = jnp.concatenate([prev_seg, segment_ids], axis=1)

    w_f32 = weight.astype(jnp.float32)
    acc = jnp.zeros((bsz, seq_len, channels), dtype=jnp.float32)
    for tap in range(k_size):
        shifted_x = x_ext[:, tap : tap + seq_len, :].astype(jnp.float32)
        shifted_seg = seg_ext[:, tap : tap + seq_len]
        same = ((shifted_seg == segment_ids) & (segment_ids > 0))[..., None]
        acc = acc + jnp.where(same, shifted_x * w_f32[None, None, :, tap], 0.0)

    out = jax.nn.silu(acc).astype(x.dtype)
    next_conv_state = (x_ext[:, -pad_len:, :], seg_ext[:, -pad_len:])
    return out, next_conv_state


def _gdn_layer_forward(
    x: jax.Array,
    segment_ids: jax.Array,
    layer: dict[str, jax.Array],
    cfg: Qwen35Config,
    carry_state: tuple[jax.Array, jax.Array, tuple[jax.Array, jax.Array]] | None = None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, tuple[jax.Array, jax.Array]]]:
    """Chunkwise Gated DeltaNet layer with conv1d, A_log/dt_bias decay, and segment resets."""
    bsz, seq_len, _ = x.shape
    h = _rmsnorm_qwen35(x, layer["input_layernorm"], cfg.rms_norm_eps)

    qkv = _linear(h, layer["in_proj_qkv"], "bf16")
    z = _linear(h, layer["in_proj_z"], "bf16").reshape(bsz, seq_len, cfg.gdn_v_heads, cfg.gdn_head_dim)
    b_raw = _linear(h, layer["in_proj_b"], "bf16").astype(jnp.float32)
    a_raw = _linear(h, layer["in_proj_a"], "bf16").astype(jnp.float32)

    prev_rec = carry_state[0] if carry_state is not None else None
    prev_last_seg = carry_state[1] if carry_state is not None else None
    prev_conv = carry_state[2] if carry_state is not None else None

    qkv_conv, next_conv = _causal_depthwise_conv1d_segmented(
        qkv, layer["conv1d"], segment_ids, init_conv_state=prev_conv
    )

    k_dim = cfg.gdn_k_heads * cfg.gdn_head_dim
    v_dim = cfg.gdn_v_heads * cfg.gdn_head_dim
    q = qkv_conv[:, :, :k_dim].reshape(bsz, seq_len, cfg.gdn_k_heads, cfg.gdn_head_dim).astype(jnp.float32)
    k = qkv_conv[:, :, k_dim : 2 * k_dim].reshape(bsz, seq_len, cfg.gdn_k_heads, cfg.gdn_head_dim).astype(jnp.float32)
    v = qkv_conv[:, :, 2 * k_dim : 2 * k_dim + v_dim].reshape(bsz, seq_len, cfg.gdn_v_heads, cfg.gdn_head_dim).astype(jnp.float32)

    q = q * jax.lax.rsqrt(jnp.sum(jnp.square(q), axis=-1, keepdims=True) + 1e-6)
    k = k * jax.lax.rsqrt(jnp.sum(jnp.square(k), axis=-1, keepdims=True) + 1e-6)

    repeat = cfg.gdn_v_heads // cfg.gdn_k_heads
    q_v = jnp.repeat(q, repeat, axis=2)
    k_v = jnp.repeat(k, repeat, axis=2)

    beta = jax.nn.sigmoid(b_raw)
    a_log = layer["A_log"].astype(jnp.float32)[None, None, :]
    dt_bias = layer["dt_bias"].astype(jnp.float32)[None, None, :]
    decay = jnp.exp(-jnp.exp(a_log) * jax.nn.softplus(a_raw + dt_bias))

    if prev_rec is None:
        state0 = jnp.zeros(
            (bsz, cfg.gdn_v_heads, cfg.gdn_head_dim, cfg.gdn_head_dim), dtype=jnp.float32
        )
        first_prev_seg = jnp.zeros((bsz, 1), dtype=segment_ids.dtype)
    else:
        state0 = prev_rec.astype(jnp.float32)
        first_prev_seg = prev_last_seg[:, None]  # type: ignore[index]

    prev_seg = jnp.concatenate([first_prev_seg, segment_ids[:, :-1]], axis=1)
    reset_mask = (segment_ids != prev_seg) | (segment_ids == 0)

    # Chunkwise outer scan keeps XLA compile graph bounded and TPU MXU-friendly.
    chunk_size = max(1, min(cfg.gdn_chunk_size, seq_len))
    pad = (-seq_len) % chunk_size
    if pad:
        q_v = jnp.pad(q_v, ((0, 0), (0, pad), (0, 0), (0, 0)))
        k_v = jnp.pad(k_v, ((0, 0), (0, pad), (0, 0), (0, 0)))
        v = jnp.pad(v, ((0, 0), (0, pad), (0, 0), (0, 0)))
        beta = jnp.pad(beta, ((0, 0), (0, pad), (0, 0)))
        decay = jnp.pad(decay, ((0, 0), (0, pad), (0, 0)), constant_values=1.0)
        reset_mask = jnp.pad(reset_mask, ((0, 0), (0, pad)), constant_values=True)

    n_chunks = q_v.shape[1] // chunk_size
    q_c = q_v.reshape(bsz, n_chunks, chunk_size, cfg.gdn_v_heads, cfg.gdn_head_dim)
    k_c = k_v.reshape(bsz, n_chunks, chunk_size, cfg.gdn_v_heads, cfg.gdn_head_dim)
    v_c = v.reshape(bsz, n_chunks, chunk_size, cfg.gdn_v_heads, cfg.gdn_head_dim)
    b_c = beta.reshape(bsz, n_chunks, chunk_size, cfg.gdn_v_heads)
    d_c = decay.reshape(bsz, n_chunks, chunk_size, cfg.gdn_v_heads)
    r_c = reset_mask.reshape(bsz, n_chunks, chunk_size)

    def _run_chunk(state: jax.Array, chunk_xs: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        qc, kc, vc, bc, dc, rc = chunk_xs

        def _inner(st: jax.Array, step_xs: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
            qt, kt, vt, bt, dt, rt = step_xs
            st = jnp.where(rt[:, None, None, None], 0.0, st)
            st = st * dt[:, :, None, None]
            v_pred = jnp.einsum("bhkd,bhk->bhd", st, kt)
            delta = (vt - v_pred) * bt[:, :, None]
            st = st + jnp.einsum("bhk,bhd->bhkd", kt, delta)
            out_t = jnp.einsum("bhkd,bhk->bhd", st, qt)
            return st, out_t

        return jax.lax.scan(
            _inner,
            state,
            (
                qc.transpose(1, 0, 2, 3),
                kc.transpose(1, 0, 2, 3),
                vc.transpose(1, 0, 2, 3),
                bc.transpose(1, 0, 2),
                dc.transpose(1, 0, 2),
                rc.transpose(1, 0),
            ),
        )

    final_state, out_chunks = jax.lax.scan(
        _run_chunk,
        state0,
        (
            q_c.transpose(1, 0, 2, 3, 4),
            k_c.transpose(1, 0, 2, 3, 4),
            v_c.transpose(1, 0, 2, 3, 4),
            b_c.transpose(1, 0, 2, 3),
            d_c.transpose(1, 0, 2, 3),
            r_c.transpose(1, 0, 2),
        ),
    )
    # out_chunks: [n_chunks, chunk_size, B, H_v, d] -> [B, S, H_v, d]
    out_seq = out_chunks.transpose(2, 0, 1, 3, 4).reshape(
        bsz, n_chunks * chunk_size, cfg.gdn_v_heads, cfg.gdn_head_dim
    )[:, :seq_len, :, :]
    out_normed = _rmsnorm_plain(out_seq, layer["norm"], cfg.rms_norm_eps) * jax.nn.silu(z)
    attn_out = _linear(
        out_normed.reshape(bsz, seq_len, v_dim),
        layer["out_proj"],
        cfg.quant_mode,
    )
    x = x + attn_out
    x = _swiglu_ffn(x, layer, eps=cfg.rms_norm_eps, quant_mode=cfg.quant_mode)
    return x, (final_state, segment_ids[:, -1], next_conv)


def _tiled_segmented_attention(
    q: jax.Array,
    k_all: jax.Array,
    v_all: jax.Array,
    seg_q: jax.Array,
    seg_k: jax.Array,
    *,
    prefix_len: int,
    scale: float,
    block_size: int,
) -> jax.Array:
    """Memory-bounded online-softmax attention tiled over query and key blocks.

    Never materializes a dense `[B, H, S_q, S_k]` matrix; peak score memory is
    `O(B * H * block_size^2)`.
    """
    bsz, s_q, h_q, d = q.shape
    s_k = k_all.shape[1]
    bq = max(1, min(block_size, s_q))
    bk = max(1, min(block_size, s_k))

    pad_q = (-s_q) % bq
    pad_k = (-s_k) % bk
    q_pad = jnp.pad(q, ((0, 0), (0, pad_q), (0, 0), (0, 0))) if pad_q else q
    k_pad = jnp.pad(k_all, ((0, 0), (0, pad_k), (0, 0), (0, 0))) if pad_k else k_all
    v_pad = jnp.pad(v_all, ((0, 0), (0, pad_k), (0, 0), (0, 0))) if pad_k else v_all
    sq_pad = jnp.pad(seg_q, ((0, 0), (0, pad_q))) if pad_q else seg_q
    sk_pad = jnp.pad(seg_k, ((0, 0), (0, pad_k))) if pad_k else seg_k

    nq = q_pad.shape[1] // bq
    nk = k_pad.shape[1] // bk

    q_blocks = q_pad.reshape(bsz, nq, bq, h_q, d)
    k_blocks = k_pad.reshape(bsz, nk, bk, h_q, d)
    v_blocks = v_pad.reshape(bsz, nk, bk, h_q, d)
    sq_blocks = sq_pad.reshape(bsz, nq, bq)
    sk_blocks = sk_pad.reshape(bsz, nk, bk)

    @jax.checkpoint
    def _q_step(_, q_xs):
        qb, sqb, qi = q_xs
        q_pos = prefix_len + qi * bq + jnp.arange(bq, dtype=jnp.int32)[:, None]

        @jax.checkpoint
        def _k_step(carry, k_xs):
            m_acc, l_acc, o_acc = carry
            kb, vb, skb, ki = k_xs
            k_pos = ki * bk + jnp.arange(bk, dtype=jnp.int32)[None, :]
            causal = k_pos <= q_pos
            same_seg = (sqb[:, :, None] == skb[:, None, :]) & (sqb[:, :, None] > 0)
            valid_k = k_pos < s_k
            mask = (causal & valid_k)[None, None, :, :] & same_seg[:, None, :, :]

            scores = (
                jnp.einsum("bqhd,bkhd->bhqk", qb.astype(jnp.float32), kb.astype(jnp.float32))
                * scale
            )
            scores = jnp.where(mask, scores, -1e30)
            blk_max = jnp.max(scores, axis=-1)
            new_m = jnp.maximum(m_acc, blk_max)
            alpha = jnp.exp(m_acc - new_m)
            p = jnp.where(mask, jnp.exp(scores - new_m[..., None]), 0.0)
            new_l = l_acc * alpha + jnp.sum(p, axis=-1)
            new_o = o_acc * alpha[..., None] + jnp.einsum(
                "bhqk,bkhd->bhqd", p, vb.astype(jnp.float32)
            )
            return (new_m, new_l, new_o), None

        init_carry = (
            jnp.full((bsz, h_q, bq), -1e30, dtype=jnp.float32),
            jnp.zeros((bsz, h_q, bq), dtype=jnp.float32),
            jnp.zeros((bsz, h_q, bq, d), dtype=jnp.float32),
        )
        (_, l_fin, o_fin), _ = jax.lax.scan(
            _k_step,
            init_carry,
            (
                k_blocks.transpose(1, 0, 2, 3, 4),
                v_blocks.transpose(1, 0, 2, 3, 4),
                sk_blocks.transpose(1, 0, 2),
                jnp.arange(nk, dtype=jnp.int32),
            ),
        )
        out_blk = (o_fin / jnp.maximum(l_fin[..., None], 1e-30)).transpose(0, 2, 1, 3)
        return None, out_blk.astype(q.dtype)

    _, out_blocks = jax.lax.scan(
        _q_step,
        None,
        (
            q_blocks.transpose(1, 0, 2, 3, 4),
            sq_blocks.transpose(1, 0, 2),
            jnp.arange(nq, dtype=jnp.int32),
        ),
    )
    return out_blocks.transpose(1, 0, 2, 3, 4).reshape(bsz, nq * bq, h_q, d)[:, :s_q, :, :]


def _tpu_splash_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    segment_ids: jax.Array,
    *,
    scale: float,
) -> jax.Array:
    """Block-skipping Pallas Splash Attention for Cloud TPU training."""
    from jax.experimental.pallas.ops.tpu.splash_attention import (
        CausalMask,
        MultiHeadMask,
        SegmentIds,
        make_splash_mha,
    )

    bsz, seq_len, h_q, _ = q.shape
    mask = MultiHeadMask([CausalMask((seq_len, seq_len)) for _ in range(h_q)])
    splash_fn = make_splash_mha(mask, head_shards=1, q_seq_shards=1)

    q_s = (q.transpose(0, 2, 1, 3) * scale).astype(jnp.bfloat16)
    k_s = k.transpose(0, 2, 1, 3).astype(jnp.bfloat16)
    v_s = v.transpose(0, 2, 1, 3).astype(jnp.bfloat16)

    def _per_example(qe, ke, ve, se):
        return splash_fn(qe, ke, ve, SegmentIds(q=se, kv=se))

    out = jax.vmap(_per_example)(q_s, k_s, v_s, segment_ids)
    return out.transpose(0, 2, 1, 3).astype(q.dtype)


def _full_attn_layer_forward(
    x: jax.Array,
    segment_ids: jax.Array,
    position_ids: jax.Array,
    layer: dict[str, jax.Array],
    cfg: Qwen35Config,
    kv_cache: tuple[jax.Array, jax.Array, jax.Array] | None = None,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
    """Gated GQA Full Attention using fused q_proj (query + gate) and Splash/tiled SDPA."""
    bsz, seq_len, _ = x.shape
    h = _rmsnorm_qwen35(x, layer["input_layernorm"], cfg.rms_norm_eps)

    qg = _linear(h, layer["q_proj"], cfg.quant_mode).reshape(
        bsz, seq_len, cfg.attn_q_heads, cfg.attn_head_dim * 2
    )
    q = qg[..., : cfg.attn_head_dim]
    gate = jax.nn.sigmoid(qg[..., cfg.attn_head_dim :])

    k = _linear(h, layer["k_proj"], cfg.quant_mode).reshape(
        bsz, seq_len, cfg.attn_kv_heads, cfg.attn_head_dim
    )
    v = _linear(h, layer["v_proj"], cfg.quant_mode).reshape(
        bsz, seq_len, cfg.attn_kv_heads, cfg.attn_head_dim
    )

    q = _rmsnorm_qwen35(q, layer["q_norm"], cfg.rms_norm_eps)
    k = _rmsnorm_qwen35(k, layer["k_norm"], cfg.rms_norm_eps)

    rotary_dim = int(cfg.attn_head_dim * cfg.partial_rotary_factor)
    q = _apply_partial_rope(q, position_ids, rotary_dim=rotary_dim, theta=cfg.rope_theta)
    k = _apply_partial_rope(k, position_ids, rotary_dim=rotary_dim, theta=cfg.rope_theta)

    if kv_cache is not None:
        k_prev, v_prev, seg_prev = kv_cache
        k_all = jnp.concatenate([k_prev, k], axis=1)
        v_all = jnp.concatenate([v_prev, v], axis=1)
        seg_k = jnp.concatenate([seg_prev, segment_ids], axis=1)
        prefix_len = k_prev.shape[1]
    else:
        k_all, v_all, seg_k = k, v, segment_ids
        prefix_len = 0

    repeat = cfg.attn_q_heads // cfg.attn_kv_heads
    k_rep = jnp.repeat(k_all, repeat, axis=2)
    v_rep = jnp.repeat(v_all, repeat, axis=2)
    scale = cfg.attn_head_dim**-0.5

    on_tpu = jax.devices()[0].platform == "tpu"
    # Multi-device SPMD jit cannot auto-partition Mosaic splash_attention without shard_map;
    # use tiled segmented attention on multi-chip meshes until shard_map splash is enabled.
    use_splash = on_tpu and len(jax.devices()) == 1 and kv_cache is None and seq_len >= 128 and seq_len % 128 == 0
    if use_splash:
        ctx = _tpu_splash_attention(q, k_rep, v_rep, segment_ids, scale=scale)
    else:
        ctx = _tiled_segmented_attention(
            q,
            k_rep,
            v_rep,
            segment_ids,
            seg_k,
            prefix_len=prefix_len,
            scale=scale,
            block_size=cfg.attn_block_size,
        )

    ctx = (ctx * gate).reshape(bsz, seq_len, cfg.attn_q_heads * cfg.attn_head_dim)
    x = x + _linear(ctx, layer["o_proj"], cfg.quant_mode)
    x = _swiglu_ffn(x, layer, eps=cfg.rms_norm_eps, quant_mode=cfg.quant_mode)
    return x, (k_all, v_all, seg_k)


class Qwen35Model:
    """Real Qwen3.5-9B text backbone implementing SFTModelAdapter and PolicyAdapter."""

    def __init__(self, config: Qwen35Config | None = None) -> None:
        self.config = config or Qwen35Config()

    def init_params(self, rng: jax.Array) -> dict[str, Any]:
        cfg = self.config
        keys = jax.random.split(rng, cfg.num_hidden_layers + 3)
        d, ffn = cfg.hidden_size, cfg.intermediate_size
        scale = d**-0.5

        def _w(k: jax.Array, shape: tuple[int, ...], s: float = scale) -> jax.Array:
            return (jax.random.normal(k, shape, dtype=jnp.float32) * s).astype(jnp.bfloat16)

        layers: list[dict[str, jax.Array]] = []
        for idx in range(cfg.num_hidden_layers):
            lk = jax.random.split(keys[idx + 1], 12)
            base: dict[str, jax.Array] = {
                "input_layernorm": jnp.zeros((d,), dtype=jnp.bfloat16),
                "post_attention_layernorm": jnp.zeros((d,), dtype=jnp.bfloat16),
                "mlp_gate_proj": _w(lk[0], (d, ffn)),
                "mlp_up_proj": _w(lk[1], (d, ffn)),
                "mlp_down_proj": _w(lk[2], (ffn, d), ffn**-0.5),
            }
            if cfg.is_full_attention_layer(idx):
                q_dim = cfg.attn_q_heads * cfg.attn_head_dim
                kv_dim = cfg.attn_kv_heads * cfg.attn_head_dim
                base.update(
                    {
                        "q_proj": _w(lk[3], (d, q_dim * 2)),
                        "k_proj": _w(lk[4], (d, kv_dim)),
                        "v_proj": _w(lk[5], (d, kv_dim)),
                        "o_proj": _w(lk[6], (q_dim, d), q_dim**-0.5),
                        "q_norm": jnp.zeros((cfg.attn_head_dim,), dtype=jnp.bfloat16),
                        "k_norm": jnp.zeros((cfg.attn_head_dim,), dtype=jnp.bfloat16),
                    }
                )
            else:
                k_dim = cfg.gdn_k_heads * cfg.gdn_head_dim
                v_dim = cfg.gdn_v_heads * cfg.gdn_head_dim
                conv_dim = 2 * k_dim + v_dim
                base.update(
                    {
                        "in_proj_qkv": _w(lk[3], (d, conv_dim)),
                        "in_proj_z": _w(lk[4], (d, v_dim)),
                        "in_proj_b": _w(lk[5], (d, cfg.gdn_v_heads)),
                        "in_proj_a": _w(lk[6], (d, cfg.gdn_v_heads)),
                        "conv1d": _w(lk[7], (conv_dim, cfg.gdn_conv_kernel), 0.1),
                        "A_log": jnp.zeros((cfg.gdn_v_heads,), dtype=jnp.float32),
                        "dt_bias": jnp.zeros((cfg.gdn_v_heads,), dtype=jnp.bfloat16),
                        "norm": jnp.ones((cfg.gdn_head_dim,), dtype=jnp.bfloat16),
                        "out_proj": _w(lk[8], (v_dim, d), v_dim**-0.5),
                    }
                )
            layers.append(base)

        return {
            "embed_tokens": _w(keys[0], (cfg.vocab_size, d), 0.02),
            "layers": layers,
            "final_norm": jnp.zeros((d,), dtype=jnp.bfloat16),
            "lm_head": _w(keys[-1], (d, cfg.vocab_size), scale),
        }

    def lm_head_weight(self, params: dict[str, Any]) -> jax.Array:
        return params["lm_head"]

    def _forward_with_state(
        self,
        params: dict[str, Any],
        input_ids: jax.Array,
        segment_ids: jax.Array,
        position_ids: jax.Array,
        carry_layers: list[Any] | None = None,
    ) -> tuple[jax.Array, list[Any]]:
        cfg = self.config
        x = params["embed_tokens"][input_ids]
        new_states: list[Any] = []

        for idx, layer in enumerate(params["layers"]):
            prev_st = carry_layers[idx] if carry_layers is not None else None
            if cfg.is_full_attention_layer(idx):
                fn = apply_remat(
                    lambda h, seg, pos, lyr, st: _full_attn_layer_forward(h, seg, pos, lyr, cfg, st),
                    cfg.remat_policy,
                )
                x, st = fn(x, segment_ids, position_ids, layer, prev_st)
            else:
                fn = apply_remat(
                    lambda h, seg, lyr, st: _gdn_layer_forward(h, seg, lyr, cfg, st),
                    cfg.remat_policy,
                )
                x, st = fn(x, segment_ids, layer, prev_st)
            new_states.append(st)

        hidden = _rmsnorm_qwen35(x, params["final_norm"], cfg.rms_norm_eps)
        return hidden, new_states

    def forward_hidden(
        self,
        params: dict[str, Any],
        input_ids: jax.Array,
        segment_ids: jax.Array,
        position_ids: jax.Array,
    ) -> jax.Array:
        """Compute causal next-token hidden states `[B, S, D]` for Stage A SFT."""
        hidden, _ = self._forward_with_state(params, input_ids, segment_ids, position_ids)
        return jnp.where((segment_ids > 0)[..., None], hidden, 0.0)

    def _logprobs_from_hidden(
        self,
        params: dict[str, Any],
        pred_hidden: jax.Array,
        target_ids: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        bsz, seq_len, dim = pred_hidden.shape
        lp_flat, ent_flat = chunked_token_logprobs(
            pred_hidden.reshape(bsz * seq_len, dim),
            params["lm_head"],
            target_ids.reshape(bsz * seq_len),
            vocab_chunk_size=self.config.vocab_chunk_size,
        )
        return lp_flat.reshape(bsz, seq_len), ent_flat.reshape(bsz, seq_len)

    def flat_logprobs(
        self, params: dict[str, Any], token_ids: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Compute shifted autoregressive log-probs and entropy over `[B, S]`."""
        bsz, seq_len = token_ids.shape
        seg = jnp.ones((bsz, seq_len), dtype=jnp.int32)
        pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (bsz, seq_len))
        hidden, _ = self._forward_with_state(params, token_ids, seg, pos)
        zero_h = jnp.zeros((bsz, 1, self.config.hidden_size), dtype=hidden.dtype)
        pred_h = jnp.concatenate([zero_h, hidden[:, :-1, :]], axis=1)
        return self._logprobs_from_hidden(params, pred_h, token_ids)

    def prefix_forward(
        self, params: dict[str, Any], prefix_ids: jax.Array
    ) -> tuple[jax.Array, jax.Array, dict[str, Any]]:
        """Forward shared prefix `[1, L_p]` once and checkpoint GDN + conv1d + KV state."""
        bsz, seq_len = prefix_ids.shape
        seg = jnp.ones((bsz, seq_len), dtype=jnp.int32)
        pos = jnp.broadcast_to(jnp.arange(seq_len, dtype=jnp.int32)[None, :], (bsz, seq_len))
        hidden, layer_states = self._forward_with_state(params, prefix_ids, seg, pos)
        zero_h = jnp.zeros((bsz, 1, self.config.hidden_size), dtype=hidden.dtype)
        pred_h = jnp.concatenate([zero_h, hidden[:, :-1, :]], axis=1)
        lp, ent = self._logprobs_from_hidden(params, pred_h, prefix_ids)
        carry = {
            "layer_states": layer_states,
            "last_hidden": hidden[:, -1:, :],
            "prefix_len": jnp.full((bsz,), seq_len, dtype=jnp.int32),
        }
        return lp, ent, carry

    def suffix_forward(
        self, params: dict[str, Any], suffix_ids: jax.Array, carry_state: dict[str, Any]
    ) -> tuple[jax.Array, jax.Array]:
        """Forward `[G, L_s]` suffixes from broadcast prefix carry state."""
        bsz, seq_len = suffix_ids.shape
        seg = jnp.ones((bsz, seq_len), dtype=jnp.int32)
        pos_offset = carry_state["prefix_len"][:, None]
        pos = pos_offset + jnp.arange(seq_len, dtype=jnp.int32)[None, :]
        hidden, _ = self._forward_with_state(
            params,
            suffix_ids,
            seg,
            pos,
            carry_layers=carry_state["layer_states"],
        )
        pred_h = jnp.concatenate([carry_state["last_hidden"], hidden[:, :-1, :]], axis=1)
        return self._logprobs_from_hidden(params, pred_h, suffix_ids)
