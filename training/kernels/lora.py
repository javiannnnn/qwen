from __future__ import annotations

from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import lax


class LoRAPair(NamedTuple):
    a: jax.Array
    b: jax.Array


def init_lora_pair(
    key: jax.Array,
    in_features: int,
    out_features: int,
    rank: int,
    dtype: jnp.dtype = jnp.bfloat16,
) -> LoRAPair:
    """Initialize LoRA A (Kaiming) and B (exact zero) so step-0 policy matches base model."""
    a = jax.random.normal(key, (in_features, rank), dtype=jnp.float32) * (1.0 / jnp.sqrt(float(in_features)))
    b = jnp.zeros((rank, out_features), dtype=jnp.float32)
    return LoRAPair(a=a.astype(dtype), b=b.astype(dtype))


def _int8_quantize_per_channel(x: jax.Array, axis: int) -> tuple[jax.Array, jax.Array]:
    abs_max = jnp.maximum(jnp.max(jnp.abs(x.astype(jnp.float32)), axis=axis, keepdims=True), 1e-8)
    scale = abs_max / 127.0
    q = jnp.clip(jnp.round(x.astype(jnp.float32) / scale), -127.0, 127.0).astype(jnp.int8)
    return q, scale


def _aqt_int8_matmul(x: jax.Array, w: jax.Array, quantize_bwd: bool) -> jax.Array:
    """Native INT8 MXU matmul with Straight-Through Estimator for TPU v6e/v5e."""

    @jax.custom_vjp
    def _fn(x_in: jax.Array, w_in: jax.Array) -> jax.Array:
        qx, sx = _int8_quantize_per_channel(x_in, axis=-1)
        qw, sw = _int8_quantize_per_channel(w_in, axis=0)
        acc = lax.dot_general(
            qx,
            qw,
            dimension_numbers=(((x_in.ndim - 1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        return (acc.astype(jnp.float32) * sx * sw).astype(x_in.dtype)

    def _fwd(x_in: jax.Array, w_in: jax.Array):
        return _fn(x_in, w_in), (x_in, w_in)

    def _bwd(res, g: jax.Array):
        x_in, w_in = res
        if quantize_bwd:
            qg, sg = _int8_quantize_per_channel(g, axis=-1)
            qwt, swt = _int8_quantize_per_channel(w_in.T, axis=0)
            dx = (
                lax.dot_general(
                    qg,
                    qwt,
                    dimension_numbers=(((g.ndim - 1,), (0,)), ((), ())),
                    preferred_element_type=jnp.int32,
                ).astype(jnp.float32)
                * sg
                * swt
            ).astype(x_in.dtype)
        else:
            dx = jnp.matmul(g, w_in.T, preferred_element_type=jnp.float32).astype(x_in.dtype)

        x_2d = x_in.reshape(-1, x_in.shape[-1])
        g_2d = g.reshape(-1, g.shape[-1])
        dw = jnp.matmul(x_2d.T, g_2d, preferred_element_type=jnp.float32).astype(w_in.dtype)
        return dx, dw

    _fn.defvjp(_fwd, _bwd)
    return _fn(x, w)


def quantized_dense(
    x: jax.Array,
    w: jax.Array,
    mode: Literal["bf16", "aqt_int8_fwd", "aqt_int8_fwdbwd"] = "bf16",
) -> jax.Array:
    if mode == "bf16":
        return jnp.matmul(x, w, preferred_element_type=jnp.float32).astype(x.dtype)
    if mode == "aqt_int8_fwd":
        return _aqt_int8_matmul(x, w, quantize_bwd=False)
    if mode == "aqt_int8_fwdbwd":
        return _aqt_int8_matmul(x, w, quantize_bwd=True)
    raise ValueError(f"Unknown quantization mode: {mode}")


def apply_lora_linear(
    x: jax.Array,
    base_weight: jax.Array,
    lora_pair: LoRAPair | None,
    scale: float,
    quantization_mode: Literal["bf16", "aqt_int8_fwd", "aqt_int8_fwdbwd"] = "bf16",
    lora_enabled: bool = True,
) -> jax.Array:
    """Apply quantized base linear projection plus optional toggleable LoRA adapter."""
    out = quantized_dense(x, base_weight, mode=quantization_mode)
    if lora_pair is None or not lora_enabled:
        return out
    low_rank = jnp.matmul(x, lora_pair.a, preferred_element_type=jnp.float32)
    delta = jnp.matmul(low_rank, lora_pair.b, preferred_element_type=jnp.float32) * scale
    return (out.astype(jnp.float32) + delta).astype(out.dtype)


def merge_lora_weight(base_weight: jax.Array, lora_pair: LoRAPair, scale: float) -> jax.Array:
    delta = jnp.matmul(lora_pair.a, lora_pair.b, preferred_element_type=jnp.float32) * scale
    return (base_weight.astype(jnp.float32) + delta).astype(base_weight.dtype)
