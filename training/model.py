from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from training.config import LoRAConfig, ModelConfig
from training.kernels.lora import LoRAPair, apply_lora_linear, init_lora_pair
from training.kernels.tokamax_gdn import tokamax_or_chunkwise_gdn


def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    x_f = x.astype(jnp.float32)
    inv_rms = jax.lax.rsqrt(jnp.mean(x_f * x_f, axis=-1, keepdims=True) + eps)
    return (x_f * inv_rms * weight.astype(jnp.float32)).astype(x.dtype)


def _apply_partial_rope(
    x: jax.Array,
    position_ids: jax.Array,
    rotary_dim: int,
    rope_theta: float,
) -> jax.Array:
    """Apply rotary position embeddings to the first rotary_dim channels of [B, S, H, D]."""
    x_rot = x[..., :rotary_dim].astype(jnp.float32)
    x_pass = x[..., rotary_dim:]

    half = rotary_dim // 2
    inv_freq = 1.0 / (rope_theta ** (jnp.arange(0, half, dtype=jnp.float32) * 2.0 / rotary_dim))
    angles = position_ids.astype(jnp.float32)[..., None] * inv_freq[None, None, :]
    cos = jnp.cos(angles)[:, :, None, :]
    sin = jnp.sin(angles)[:, :, None, :]

    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    rotated = jnp.concatenate([y1, y2], axis=-1).astype(x.dtype)
    return jnp.concatenate([rotated, x_pass], axis=-1)


def _segment_causal_conv1d(
    x: jax.Array,
    weight: jax.Array,
    segment_ids: jax.Array,
) -> jax.Array:
    """Depthwise causal conv1d [B, S, C] with exact document-boundary reset on segment_ids."""
    k_size = weight.shape[0]
    bsz, seq_len, channels = x.shape
    x_f = x.astype(jnp.float32)
    w_f = weight.astype(jnp.float32)
    seg = segment_ids.astype(jnp.int32)

    acc = jnp.zeros((bsz, seq_len, channels), dtype=jnp.float32)
    for lag in range(k_size):
        if lag == 0:
            x_shift = x_f
            same_seg = (seg > 0).astype(jnp.float32)
        else:
            x_shift = jnp.pad(x_f[:, :-lag, :], ((0, 0), (lag, 0), (0, 0)))
            seg_shift = jnp.pad(seg[:, :-lag], ((0, 0), (lag, 0)))
            same_seg = ((seg == seg_shift) & (seg > 0)).astype(jnp.float32)
        acc = acc + x_shift * (same_seg[:, :, None] * w_f[lag][None, None, :])

    return jax.nn.silu(acc).astype(x.dtype)


def init_model_params(
    key: jax.Array,
    cfg: ModelConfig,
    dtype: jnp.dtype = jnp.bfloat16,
) -> dict[str, Any]:
    """Initialize text-only Qwen3.5 3:1 hybrid parameters (vision tower stripped)."""
    d = cfg.hidden_size
    ff = cfg.intermediate_size

    def _w(k: jax.Array, shape: tuple[int, ...], std: float = 0.02) -> jax.Array:
        return (jax.random.normal(k, shape, dtype=jnp.float32) * std).astype(dtype)

    # Xavier-scaled GDN value init prevents 50x RMSNorm backward gradient amplification;
    # residual output projections scale by 1/sqrt(2 * num_layers).
    gdn_v_std = float(1.0 / jnp.sqrt(float(d)))
    resid_std = float(0.02 / jnp.sqrt(float(2 * max(cfg.num_hidden_layers, 1))))

    keys = jax.random.split(key, 4 + cfg.num_hidden_layers * 12)
    ki = 0

    params: dict[str, Any] = {
        "embed_tokens": _w(keys[ki], (cfg.vocab_size, d)),
        "final_norm": jnp.ones((d,), dtype=dtype),
        "lm_head": _w(keys[ki + 1], (d, cfg.vocab_size)),
        "layers": [],
    }
    ki += 2

    for layer_idx in range(cfg.num_hidden_layers):
        layer: dict[str, Any] = {
            "pre_norm": jnp.ones((d,), dtype=dtype),
            "post_norm": jnp.ones((d,), dtype=dtype),
            "ffn": {
                "gate": _w(keys[ki], (d, ff)),
                "up": _w(keys[ki + 1], (d, ff)),
                "down": _w(keys[ki + 2], (ff, d), std=resid_std),
            },
        }
        ki += 3

        if cfg.is_full_attention_layer(layer_idx):
            q_dim = cfg.attn_q_heads * cfg.attn_head_dim
            kv_dim = cfg.attn_kv_heads * cfg.attn_head_dim
            layer["attn"] = {
                "q_proj": _w(keys[ki], (d, q_dim)),
                "q_gate": _w(keys[ki + 1], (d, q_dim)),
                "k_proj": _w(keys[ki + 2], (d, kv_dim)),
                "v_proj": _w(keys[ki + 3], (d, kv_dim)),
                "o_proj": _w(keys[ki + 4], (q_dim, d), std=resid_std),
            }
            ki += 5
        else:
            k_dim = cfg.gdn_k_heads * cfg.gdn_head_dim
            v_dim = cfg.gdn_v_heads * cfg.gdn_head_dim
            layer["gdn"] = {
                "q_proj": _w(keys[ki], (d, k_dim), std=gdn_v_std),
                "k_proj": _w(keys[ki + 1], (d, k_dim), std=gdn_v_std),
                "v_proj": _w(keys[ki + 2], (d, v_dim), std=gdn_v_std),
                "z_proj": _w(keys[ki + 3], (d, v_dim)),
                "beta_proj": _w(keys[ki + 4], (d, cfg.gdn_v_heads)),
                "decay_proj": _w(keys[ki + 5], (d, cfg.gdn_v_heads)),
                "conv_w": jnp.ones((cfg.gdn_conv_kernel, k_dim), dtype=dtype) * (1.0 / cfg.gdn_conv_kernel),
                "out_norm": jnp.ones((v_dim,), dtype=dtype),
                "o_proj": _w(keys[ki + 6], (v_dim, d), std=resid_std),
            }
            ki += 7

        params["layers"].append(layer)

    return params


def init_lora_params(
    key: jax.Array,
    cfg: ModelConfig,
    lora_cfg: LoRAConfig,
    dtype: jnp.dtype = jnp.bfloat16,
) -> dict[str, Any]:
    """Initialize all-linear LoRA adapters for GSPO (zero step-0 delta, toggleable for free ref pass)."""
    d = cfg.hidden_size
    ff = cfg.intermediate_size
    r = lora_cfg.rank

    keys = jax.random.split(key, cfg.num_hidden_layers * 10)
    ki = 0
    layers: list[dict[str, Any]] = []

    for layer_idx in range(cfg.num_hidden_layers):
        layer_lora: dict[str, Any] = {
            "ffn": {
                "gate": init_lora_pair(keys[ki], d, ff, r, dtype),
                "up": init_lora_pair(keys[ki + 1], d, ff, r, dtype),
                "down": init_lora_pair(keys[ki + 2], ff, d, r, dtype),
            }
        }
        ki += 3

        if cfg.is_full_attention_layer(layer_idx):
            q_dim = cfg.attn_q_heads * cfg.attn_head_dim
            kv_dim = cfg.attn_kv_heads * cfg.attn_head_dim
            layer_lora["attn"] = {
                "q_proj": init_lora_pair(keys[ki], d, q_dim, r, dtype),
                "k_proj": init_lora_pair(keys[ki + 1], d, kv_dim, r, dtype),
                "v_proj": init_lora_pair(keys[ki + 2], d, kv_dim, r, dtype),
                "o_proj": init_lora_pair(keys[ki + 3], q_dim, d, r, dtype),
            }
            ki += 4
        else:
            k_dim = cfg.gdn_k_heads * cfg.gdn_head_dim
            v_dim = cfg.gdn_v_heads * cfg.gdn_head_dim
            layer_lora["gdn"] = {
                "q_proj": init_lora_pair(keys[ki], d, k_dim, r, dtype),
                "k_proj": init_lora_pair(keys[ki + 1], d, k_dim, r, dtype),
                "v_proj": init_lora_pair(keys[ki + 2], d, v_dim, r, dtype),
                "o_proj": init_lora_pair(keys[ki + 3], v_dim, d, r, dtype),
            }
            ki += 4

        layers.append(layer_lora)

    return {"layers": layers}


def _full_attention_block(
    h: jax.Array,
    attn_params: dict[str, jax.Array],
    attn_lora: dict[str, LoRAPair] | None,
    segment_ids: jax.Array,
    position_ids: jax.Array,
    cfg: ModelConfig,
    lora_scale: float,
    lora_enabled: bool,
) -> jax.Array:
    bsz, seq_len, _ = h.shape
    q_mode = cfg.quantization_mode

    q = apply_lora_linear(
        h, attn_params["q_proj"], attn_lora["q_proj"] if attn_lora else None, lora_scale, q_mode, lora_enabled
    )
    q_gate = jax.nn.sigmoid(jnp.matmul(h, attn_params["q_gate"], preferred_element_type=jnp.float32)).astype(h.dtype)
    k = apply_lora_linear(
        h, attn_params["k_proj"], attn_lora["k_proj"] if attn_lora else None, lora_scale, q_mode, lora_enabled
    )
    v = apply_lora_linear(
        h, attn_params["v_proj"], attn_lora["v_proj"] if attn_lora else None, lora_scale, q_mode, lora_enabled
    )

    q = q.reshape(bsz, seq_len, cfg.attn_q_heads, cfg.attn_head_dim)
    k = k.reshape(bsz, seq_len, cfg.attn_kv_heads, cfg.attn_head_dim)
    v = v.reshape(bsz, seq_len, cfg.attn_kv_heads, cfg.attn_head_dim)

    rotary_dim = max(2, int(cfg.attn_head_dim * cfg.partial_rotary_factor) // 2 * 2)
    q = _apply_partial_rope(q, position_ids, rotary_dim, cfg.rope_theta)
    k = _apply_partial_rope(k, position_ids, rotary_dim, cfg.rope_theta)

    repeats = cfg.attn_q_heads // cfg.attn_kv_heads
    k_rep = jnp.repeat(k, repeats, axis=2)
    v_rep = jnp.repeat(v, repeats, axis=2)

    scale = 1.0 / jnp.sqrt(float(cfg.attn_head_dim))
    scores = jnp.einsum("bshd,bthd->bhst", q.astype(jnp.float32), k_rep.astype(jnp.float32)) * scale

    pos_i = jnp.arange(seq_len)[:, None]
    pos_j = jnp.arange(seq_len)[None, :]
    causal = pos_i >= pos_j
    same_seg = (segment_ids[:, None, :, None] == segment_ids[:, None, None, :]) & (
        segment_ids[:, None, :, None] > 0
    )
    mask = causal[None, None, :, :] & same_seg
    scores = jnp.where(mask, scores, -1e30)

    weights = jax.nn.softmax(scores, axis=-1)
    weights = jnp.where(mask, weights, 0.0)
    out = jnp.einsum("bhst,bthd->bshd", weights, v_rep.astype(jnp.float32)).astype(h.dtype)
    out = out.reshape(bsz, seq_len, cfg.attn_q_heads * cfg.attn_head_dim) * q_gate

    return apply_lora_linear(
        out, attn_params["o_proj"], attn_lora["o_proj"] if attn_lora else None, lora_scale, q_mode, lora_enabled
    )


def _gdn_block(
    h: jax.Array,
    gdn_params: dict[str, jax.Array],
    gdn_lora: dict[str, LoRAPair] | None,
    segment_ids: jax.Array,
    cfg: ModelConfig,
    lora_scale: float,
    lora_enabled: bool,
) -> jax.Array:
    bsz, seq_len, _ = h.shape
    q_mode = cfg.quantization_mode

    q_lin = apply_lora_linear(
        h, gdn_params["q_proj"], gdn_lora["q_proj"] if gdn_lora else None, lora_scale, q_mode, lora_enabled
    )
    k_lin = apply_lora_linear(
        h, gdn_params["k_proj"], gdn_lora["k_proj"] if gdn_lora else None, lora_scale, q_mode, lora_enabled
    )
    v_lin = apply_lora_linear(
        h, gdn_params["v_proj"], gdn_lora["v_proj"] if gdn_lora else None, lora_scale, q_mode, lora_enabled
    )
    z = jax.nn.silu(jnp.matmul(h, gdn_params["z_proj"], preferred_element_type=jnp.float32)).astype(h.dtype)

    k_conv = _segment_causal_conv1d(k_lin, gdn_params["conv_w"], segment_ids)

    q = q_lin.reshape(bsz, seq_len, cfg.gdn_k_heads, cfg.gdn_head_dim)
    k = k_conv.reshape(bsz, seq_len, cfg.gdn_k_heads, cfg.gdn_head_dim)
    v = v_lin.reshape(bsz, seq_len, cfg.gdn_v_heads, cfg.gdn_head_dim)

    # L2-normalize q and k per head to keep DeltaNet state eigenvalues bounded
    q = q * jax.lax.rsqrt(jnp.sum(q.astype(jnp.float32) ** 2, axis=-1, keepdims=True) + 1e-6).astype(h.dtype)
    k = k * jax.lax.rsqrt(jnp.sum(k.astype(jnp.float32) ** 2, axis=-1, keepdims=True) + 1e-6).astype(h.dtype)

    beta = jax.nn.sigmoid(jnp.matmul(h, gdn_params["beta_proj"], preferred_element_type=jnp.float32))
    decay = jax.nn.sigmoid(jnp.matmul(h, gdn_params["decay_proj"], preferred_element_type=jnp.float32) + 2.0)

    gdn_out, _ = tokamax_or_chunkwise_gdn(
        q,
        k,
        v,
        beta=beta,
        decay=decay,
        segment_ids=segment_ids,
        chunk_size=cfg.gdn_chunk_size,
        use_tokamax=True,
    )
    gdn_flat = gdn_out.reshape(bsz, seq_len, cfg.gdn_v_heads * cfg.gdn_head_dim)
    gated = rms_norm(gdn_flat, gdn_params["out_norm"], cfg.rms_norm_eps) * z

    return apply_lora_linear(
        gated, gdn_params["o_proj"], gdn_lora["o_proj"] if gdn_lora else None, lora_scale, q_mode, lora_enabled
    )


def _swiglu_ffn(
    h: jax.Array,
    ffn_params: dict[str, jax.Array],
    ffn_lora: dict[str, LoRAPair] | None,
    cfg: ModelConfig,
    lora_scale: float,
    lora_enabled: bool,
) -> jax.Array:
    q_mode = cfg.quantization_mode
    gate = apply_lora_linear(
        h, ffn_params["gate"], ffn_lora["gate"] if ffn_lora else None, lora_scale, q_mode, lora_enabled
    )
    up = apply_lora_linear(
        h, ffn_params["up"], ffn_lora["up"] if ffn_lora else None, lora_scale, q_mode, lora_enabled
    )
    mid = jax.nn.silu(gate.astype(jnp.float32)).astype(h.dtype) * up
    return apply_lora_linear(
        mid, ffn_params["down"], ffn_lora["down"] if ffn_lora else None, lora_scale, q_mode, lora_enabled
    )


def forward_hidden(
    params: dict[str, Any],
    input_ids: jax.Array,
    segment_ids: jax.Array,
    position_ids: jax.Array,
    cfg: ModelConfig,
    lora_params: dict[str, Any] | None = None,
    lora_scale: float = 1.0,
    lora_enabled: bool = True,
) -> jax.Array:
    """Forward pass returning final normalized hidden states [B, S, D] (never dense logits)."""
    h = params["embed_tokens"][input_ids]

    for layer_idx, layer_p in enumerate(params["layers"]):
        layer_lora = lora_params["layers"][layer_idx] if lora_params is not None else None
        is_full_attn = cfg.is_full_attention_layer(layer_idx)

        def _layer_fn(x_in, lp, ll):
            normed = rms_norm(x_in, lp["pre_norm"], cfg.rms_norm_eps)
            if is_full_attn:
                mixed = _full_attention_block(
                    normed,
                    lp["attn"],
                    ll["attn"] if ll else None,
                    segment_ids,
                    position_ids,
                    cfg,
                    lora_scale,
                    lora_enabled,
                )
            else:
                mixed = _gdn_block(
                    normed,
                    lp["gdn"],
                    ll["gdn"] if ll else None,
                    segment_ids,
                    cfg,
                    lora_scale,
                    lora_enabled,
                )
            x_mid = x_in + mixed
            ffn_out = _swiglu_ffn(
                rms_norm(x_mid, lp["post_norm"], cfg.rms_norm_eps),
                lp["ffn"],
                ll["ffn"] if ll else None,
                cfg,
                lora_scale,
                lora_enabled,
            )
            return x_mid + ffn_out

        if cfg.remat_policy == "full":
            h = jax.checkpoint(_layer_fn)(h, layer_p, layer_lora)
        elif cfg.remat_policy == "selective" and is_full_attn:
            h = jax.checkpoint(_layer_fn)(h, layer_p, layer_lora)
        else:
            h = _layer_fn(h, layer_p, layer_lora)

    return rms_norm(h, params["final_norm"], cfg.rms_norm_eps)


def count_parameters(params: dict[str, Any]) -> int:
    return int(sum(leaf.size for leaf in jax.tree_util.tree_leaves(params)))
