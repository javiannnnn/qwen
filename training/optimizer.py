"""BF16 + Kahan Summation AdamW optimizer for low-LR TPU post-training.

At RL learning rates (1e-6 to 5e-6), standard BF16 weight updates underflow
because BF16 ULP (~1.56e-4 at |w|=0.02) is 30x-150x larger than the step size.
Kahan summation tracks the BF16 rounding residual in a second BF16 buffer so
updates match FP32 AdamW without paying for FP32 master weights.
"""

from __future__ import annotations

import math
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp

from training.config import OptimizerConfig


class KahanAdamWState(NamedTuple):
    """Optimizer state for BF16 Kahan AdamW."""

    step: jax.Array
    comp: Any
    m: Any
    v: Any
    m_scale: Any
    v_scale: Any


def cosine_warmup_schedule(
    *,
    peak_lr: float,
    total_steps: int,
    warmup_fraction: float = 0.05,
    min_lr_ratio: float = 0.1,
) -> Callable[[int | jax.Array], jax.Array]:
    """Linear warmup followed by cosine decay to peak_lr * min_lr_ratio."""
    total = max(int(total_steps), 1)
    warmup = max(int(round(total * warmup_fraction)), 1) if warmup_fraction > 0 else 0
    min_lr = peak_lr * min_lr_ratio

    def schedule(step: int | jax.Array) -> jax.Array:
        s = jnp.asarray(step, dtype=jnp.float32)
        if warmup > 0:
            warmup_lr = peak_lr * (s + 1.0) / float(warmup)
            progress = jnp.clip(
                (s - float(warmup)) / float(max(total - warmup, 1)), 0.0, 1.0
            )
            cosine_lr = min_lr + 0.5 * (peak_lr - min_lr) * (
                1.0 + jnp.cos(math.pi * progress)
            )
            return jnp.where(s < float(warmup), warmup_lr, cosine_lr)
        progress = jnp.clip(s / float(total), 0.0, 1.0)
        return min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + jnp.cos(math.pi * progress))

    return schedule


def _quantize_signed_blockwise(
    x: jax.Array, block_size: int
) -> tuple[jax.Array, jax.Array]:
    """Symmetric blockwise INT8 quantization for signed first moment m."""
    flat = x.reshape(-1).astype(jnp.float32)
    pad = (-flat.shape[0]) % block_size
    if pad:
        flat = jnp.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size)
    scales = jnp.maximum(jnp.max(jnp.abs(blocks), axis=-1, keepdims=True) / 127.0, 1e-12)
    q = jnp.clip(jnp.round(blocks / scales), -127.0, 127.0).astype(jnp.int8)
    return q, scales.squeeze(-1).astype(jnp.float32)


def _dequantize_signed_blockwise(
    q: jax.Array, scales: jax.Array, shape: tuple[int, ...]
) -> jax.Array:
    n = math.prod(shape) if shape else 1
    return (q.astype(jnp.float32) * scales[:, None]).reshape(-1)[:n].reshape(shape)


def _quantize_nonneg_blockwise(
    x: jax.Array, block_size: int
) -> tuple[jax.Array, jax.Array]:
    """Blockwise UINT8 quantization for non-negative second moment v."""
    flat = jnp.maximum(x.reshape(-1).astype(jnp.float32), 0.0)
    pad = (-flat.shape[0]) % block_size
    if pad:
        flat = jnp.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size)
    scales = jnp.maximum(jnp.max(blocks, axis=-1, keepdims=True) / 255.0, 1e-12)
    q = jnp.clip(jnp.round(blocks / scales), 0.0, 255.0).astype(jnp.uint8)
    return q, scales.squeeze(-1).astype(jnp.float32)


def _dequantize_nonneg_blockwise(
    q: jax.Array, scales: jax.Array, shape: tuple[int, ...]
) -> jax.Array:
    n = math.prod(shape) if shape else 1
    return (q.astype(jnp.float32) * scales[:, None]).reshape(-1)[:n].reshape(shape)


def global_grad_norm(grads: Any) -> jax.Array:
    """Compute global L2 norm of a gradient PyTree in FP32."""
    leaves = jax.tree_util.tree_leaves(grads)
    if not leaves:
        return jnp.asarray(0.0, dtype=jnp.float32)
    sq_sum = sum(jnp.sum(jnp.square(g.astype(jnp.float32))) for g in leaves)
    return jnp.sqrt(jnp.maximum(sq_sum, 0.0))


def clip_grads_by_global_norm(grads: Any, max_norm: float) -> tuple[Any, jax.Array]:
    """Clip gradient PyTree by global L2 norm; returns (clipped_grads, raw_norm)."""
    norm = global_grad_norm(grads)
    if max_norm <= 0.0:
        return grads, norm
    scale = jnp.minimum(1.0, float(max_norm) / (norm + 1e-8))
    clipped = jax.tree_util.tree_map(lambda g: g * scale.astype(g.dtype), grads)
    return clipped, norm


def _unpack_tuple_tree(results: Any, arity: int) -> list[Any]:
    return [
        jax.tree_util.tree_map(
            lambda r, idx=i: r[idx], results, is_leaf=lambda x: isinstance(x, tuple)
        )
        for i in range(arity)
    ]


def _zero_int8_blocks(param: jax.Array, block_size: int, dtype: Any) -> tuple[jax.Array, jax.Array]:
    n_blocks = max(1, (param.size + block_size - 1) // block_size)
    return (
        jnp.zeros((n_blocks, block_size), dtype=dtype),
        jnp.full((n_blocks,), 1e-12, dtype=jnp.float32),
    )


def _kahan_adamw_leaf_update(
    w: jax.Array,
    g: jax.Array,
    c: jax.Array,
    m_leaf: jax.Array,
    v_leaf: jax.Array,
    ms_leaf: jax.Array | None,
    vs_leaf: jax.Array | None,
    *,
    lr: jax.Array,
    bc1: jax.Array,
    bc2: jax.Array,
    config: OptimizerConfig,
    use_int8_moments: bool,
) -> tuple[Any, ...]:
    w_f32 = w.astype(jnp.float32)
    g_f32 = g.astype(jnp.float32)
    c_f32 = c.astype(jnp.float32)

    if use_int8_moments:
        assert ms_leaf is not None and vs_leaf is not None
        m_f32 = _dequantize_signed_blockwise(m_leaf, ms_leaf, w.shape)
        v_f32 = _dequantize_nonneg_blockwise(v_leaf, vs_leaf, w.shape)
    else:
        m_f32 = m_leaf.astype(jnp.float32)
        v_f32 = v_leaf.astype(jnp.float32)

    m_new_f32 = config.beta1 * m_f32 + (1.0 - config.beta1) * g_f32
    v_new_f32 = config.beta2 * v_f32 + (1.0 - config.beta2) * jnp.square(g_f32)

    m_hat = m_new_f32 / bc1
    v_hat = v_new_f32 / bc2

    wd = config.weight_decay if w.ndim >= 2 else 0.0
    delta = -lr * (m_hat / (jnp.sqrt(v_hat) + config.eps) + wd * w_f32)

    y = delta - c_f32
    w_new_bf16 = (w_f32 + y).astype(jnp.bfloat16)
    c_new_bf16 = ((w_new_bf16.astype(jnp.float32) - w_f32) - y).astype(jnp.bfloat16)

    if use_int8_moments:
        m_q, m_s = _quantize_signed_blockwise(m_new_f32, config.block_size)
        v_q, v_s = _quantize_nonneg_blockwise(v_new_f32, config.block_size)
        return w_new_bf16, c_new_bf16, m_q, v_q, m_s, v_s
    return (
        w_new_bf16,
        c_new_bf16,
        m_new_f32.astype(jnp.bfloat16),
        v_new_f32.astype(jnp.float32),
    )


def create_kahan_adamw(
    config: OptimizerConfig,
    *,
    total_steps: int,
) -> tuple[
    Callable[[Any], KahanAdamWState],
    Callable[[Any, Any, KahanAdamWState], tuple[Any, KahanAdamWState, dict[str, jax.Array]]],
]:
    """Build (init_fn, update_fn) for BF16 Kahan AdamW."""
    lr_schedule = cosine_warmup_schedule(
        peak_lr=config.peak_lr,
        total_steps=total_steps,
        warmup_fraction=config.warmup_fraction,
    )
    use_int8_moments = config.moment_precision == "int8_blockwise_mv"
    block_size = config.block_size

    def init_fn(params: Any) -> KahanAdamWState:
        comp = jax.tree_util.tree_map(
            lambda p: jnp.zeros_like(p, dtype=jnp.bfloat16), params
        )
        if use_int8_moments:
            m_pairs = jax.tree_util.tree_map(
                lambda p: _zero_int8_blocks(p, block_size, jnp.int8), params
            )
            v_pairs = jax.tree_util.tree_map(
                lambda p: _zero_int8_blocks(p, block_size, jnp.uint8), params
            )
            m_q, m_s = _unpack_tuple_tree(m_pairs, 2)
            v_q, v_s = _unpack_tuple_tree(v_pairs, 2)
            return KahanAdamWState(
                step=jnp.asarray(0, dtype=jnp.int32),
                comp=comp,
                m=m_q,
                v=v_q,
                m_scale=m_s,
                v_scale=v_s,
            )

        return KahanAdamWState(
            step=jnp.asarray(0, dtype=jnp.int32),
            comp=comp,
            m=jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.bfloat16), params),
            v=jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params),
            m_scale=None,
            v_scale=None,
        )

    def update_fn(
        params: Any, grads: Any, state: KahanAdamWState
    ) -> tuple[Any, KahanAdamWState, dict[str, jax.Array]]:
        clipped_grads, grad_norm = clip_grads_by_global_norm(grads, config.grad_clip_norm)
        step_next = state.step + jnp.asarray(1, dtype=jnp.int32)
        lr = lr_schedule(state.step)
        t = step_next.astype(jnp.float32)
        bc1 = 1.0 - (config.beta1**t)
        bc2 = 1.0 - (config.beta2**t)

        if use_int8_moments:
            results = jax.tree_util.tree_map(
                lambda w, g, c, m_l, v_l, ms_l, vs_l: _kahan_adamw_leaf_update(
                    w, g, c, m_l, v_l, ms_l, vs_l,
                    lr=lr, bc1=bc1, bc2=bc2, config=config, use_int8_moments=True,
                ),
                params, clipped_grads, state.comp, state.m, state.v, state.m_scale, state.v_scale,
            )
            new_params, new_comp, new_m, new_v, new_ms, new_vs = _unpack_tuple_tree(results, 6)
        else:
            results = jax.tree_util.tree_map(
                lambda w, g, c, m_l, v_l: _kahan_adamw_leaf_update(
                    w, g, c, m_l, v_l, None, None,
                    lr=lr, bc1=bc1, bc2=bc2, config=config, use_int8_moments=False,
                ),
                params, clipped_grads, state.comp, state.m, state.v,
            )
            new_params, new_comp, new_m, new_v = _unpack_tuple_tree(results, 4)
            new_ms, new_vs = None, None

        new_state = KahanAdamWState(
            step=step_next,
            comp=new_comp,
            m=new_m,
            v=new_v,
            m_scale=new_ms,
            v_scale=new_vs,
        )
        return new_params, new_state, {"grad_norm": grad_norm, "learning_rate": lr}

    return init_fn, update_fn
