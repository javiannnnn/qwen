from __future__ import annotations

from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax


class _LeafStepResult:
    __slots__ = ("applied", "comp", "m", "v", "ms", "vs")

    def __init__(self, applied, comp, m, v, ms, vs):
        self.applied = applied
        self.comp = comp
        self.m = m
        self.v = v
        self.ms = ms
        self.vs = vs


class KahanAdamWState(NamedTuple):
    count: jax.Array
    comp: optax.Updates
    m: optax.Updates
    v: optax.Updates
    m_scale: optax.Updates
    v_scale: optax.Updates


def _zero_blockwise_int8(shape: tuple[int, ...], block_size: int = 128) -> tuple[jax.Array, jax.Array]:
    n = 1
    for dim in shape:
        n *= dim
    n_blocks = (n + block_size - 1) // block_size
    return jnp.zeros((n_blocks, block_size), dtype=jnp.int8), jnp.zeros((n_blocks,), dtype=jnp.float16)


def _quantize_blockwise_int8(x: jax.Array, block_size: int = 128) -> tuple[jax.Array, jax.Array]:
    flat = x.astype(jnp.float32).reshape(-1)
    n = flat.shape[0]
    pad = (block_size - (n % block_size)) % block_size
    if pad > 0:
        flat = jnp.pad(flat, (0, pad))
    blocks = flat.reshape(-1, block_size)
    scale = jnp.maximum(jnp.max(jnp.abs(blocks), axis=-1), 1e-12) / 127.0
    q = jnp.clip(jnp.round(blocks / scale[:, None]), -127, 127).astype(jnp.int8)
    return q, scale.astype(jnp.float16)


def _dequantize_blockwise_int8(q: jax.Array, scale: jax.Array, orig_shape: tuple[int, ...]) -> jax.Array:
    n = 1
    for dim in orig_shape:
        n *= dim
    vals = (q.astype(jnp.float32) * scale.astype(jnp.float32)[:, None]).reshape(-1)[:n]
    return vals.reshape(orig_shape)


def bf16_kahan_adamw(
    learning_rate: optax.ScalarOrSchedule,
    b1: float = 0.9,
    b2: float = 0.95,
    eps: float = 1e-8,
    weight_decay: float = 0.01,
    moment_precision: Literal["bf16_m_fp32_v", "int8_blockwise_mv"] = "bf16_m_fp32_v",
    block_size: int = 128,
) -> optax.GradientTransformation:
    """BF16 master-weight AdamW with BF16 Kahan error compensation.

    Eliminates FP32 master weights (35.8 GiB saved on 9B) while avoiding BF16 ULP freeze
    at small post-training learning rates (e.g. 5e-6).
    """

    def init_fn(params: optax.Params) -> KahanAdamWState:
        comp = jax.tree.map(lambda p: jnp.zeros_like(p, dtype=jnp.bfloat16), params)
        if moment_precision == "int8_blockwise_mv":
            m_q = jax.tree.map(lambda p: _zero_blockwise_int8(p.shape, block_size)[0], params)
            m_s = jax.tree.map(lambda p: _zero_blockwise_int8(p.shape, block_size)[1], params)
            v_q = jax.tree.map(lambda p: _zero_blockwise_int8(p.shape, block_size)[0], params)
            v_s = jax.tree.map(lambda p: _zero_blockwise_int8(p.shape, block_size)[1], params)
            return KahanAdamWState(jnp.zeros((), dtype=jnp.int32), comp, m_q, v_q, m_s, v_s)

        m = jax.tree.map(lambda p: jnp.zeros_like(p, dtype=jnp.bfloat16), params)
        v = jax.tree.map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params)
        empty = jax.tree.map(lambda _: jnp.zeros((), dtype=jnp.float16), params)
        return KahanAdamWState(jnp.zeros((), dtype=jnp.int32), comp, m, v, empty, empty)

    def update_fn(
        updates: optax.Updates,
        state: KahanAdamWState,
        params: optax.Params | None = None,
    ) -> tuple[optax.Updates, KahanAdamWState]:
        if params is None:
            raise ValueError("bf16_kahan_adamw requires params to compute Kahan residuals.")

        count = state.count + jnp.int32(1)
        lr = learning_rate(state.count) if callable(learning_rate) else jnp.asarray(learning_rate, dtype=jnp.float32)
        lr = jnp.asarray(lr, dtype=jnp.float32)
        bc1 = 1.0 - (b1 ** count.astype(jnp.float32))
        bc2 = 1.0 - (b2 ** count.astype(jnp.float32))

        def _update_array(g, p, c_prev, m_prev, v_prev, ms_prev, vs_prev):
            g_f = g.astype(jnp.float32)
            p_bf16 = p.astype(jnp.bfloat16)
            p_f = p_bf16.astype(jnp.float32)
            c_f = c_prev.astype(jnp.float32)

            if moment_precision == "int8_blockwise_mv":
                m_f = _dequantize_blockwise_int8(m_prev, ms_prev, p.shape)
                v_f = jnp.maximum(_dequantize_blockwise_int8(v_prev, vs_prev, p.shape), 0.0)
            else:
                m_f = m_prev.astype(jnp.float32)
                v_f = v_prev.astype(jnp.float32)

            m_new_f = b1 * m_f + (1.0 - b1) * g_f
            v_new_f = b2 * v_f + (1.0 - b2) * (g_f * g_f)

            m_hat = m_new_f / bc1
            v_hat = v_new_f / bc2

            decay_term = weight_decay * p_f if p.ndim >= 2 else 0.0
            delta = -lr * (m_hat / (jnp.sqrt(v_hat) + eps) + decay_term)

            y = delta - c_f
            p_next_bf16 = (p_f + y).astype(jnp.bfloat16)
            comp_next = ((p_next_bf16.astype(jnp.float32) - p_f) - y).astype(jnp.bfloat16)
            applied_update = (p_next_bf16 - p_bf16).astype(p.dtype)

            if moment_precision == "int8_blockwise_mv":
                m_out, ms_out = _quantize_blockwise_int8(m_new_f, block_size)
                v_out, vs_out = _quantize_blockwise_int8(v_new_f, block_size)
            else:
                m_out, ms_out = m_new_f.astype(jnp.bfloat16), ms_prev
                v_out, vs_out = v_new_f.astype(jnp.float32), vs_prev

            return applied_update, comp_next, m_out, v_out, ms_out, vs_out

        def step_leaf(g, p, c_prev, m_prev, v_prev, ms_prev, vs_prev):
            # Chunk large unsharded tensors (>64M elements, e.g. embed_tokens/lm_head) via lax.scan
            # to avoid 18+ GiB FP32 temporary HBM spikes during blockwise dequantization.
            if moment_precision == "int8_blockwise_mv" and p.size > 64_000_000 and p.ndim == 2:
                n_chunks = 16
                if p.shape[0] % n_chunks == 0 and (p.size // n_chunks) % block_size == 0:
                    rows_per = p.shape[0] // n_chunks
                    blocks_per = (rows_per * p.shape[1]) // block_size
                    xs = (
                        g.reshape(n_chunks, rows_per, p.shape[1]),
                        p.reshape(n_chunks, rows_per, p.shape[1]),
                        c_prev.reshape(n_chunks, rows_per, p.shape[1]),
                        m_prev.reshape(n_chunks, blocks_per, block_size),
                        v_prev.reshape(n_chunks, blocks_per, block_size),
                        ms_prev.reshape(n_chunks, blocks_per),
                        vs_prev.reshape(n_chunks, blocks_per),
                    )

                    def _scan_body(_, chunk):
                        return None, _update_array(*chunk)

                    _, outs = jax.lax.scan(_scan_body, None, xs)
                    return _LeafStepResult(
                        outs[0].reshape(p.shape),
                        outs[1].reshape(p.shape),
                        outs[2].reshape(m_prev.shape),
                        outs[3].reshape(v_prev.shape),
                        outs[4].reshape(ms_prev.shape),
                        outs[5].reshape(vs_prev.shape),
                    )

            return _LeafStepResult(*_update_array(g, p, c_prev, m_prev, v_prev, ms_prev, vs_prev))

        leaves_out = jax.tree.map(
            step_leaf,
            updates,
            params,
            state.comp,
            state.m,
            state.v,
            state.m_scale,
            state.v_scale,
        )
        is_res = lambda x: isinstance(x, _LeafStepResult)
        applied_updates = jax.tree.map(lambda x: x.applied, leaves_out, is_leaf=is_res)
        new_comp = jax.tree.map(lambda x: x.comp, leaves_out, is_leaf=is_res)
        new_m = jax.tree.map(lambda x: x.m, leaves_out, is_leaf=is_res)
        new_v = jax.tree.map(lambda x: x.v, leaves_out, is_leaf=is_res)
        new_ms = jax.tree.map(lambda x: x.ms, leaves_out, is_leaf=is_res)
        new_vs = jax.tree.map(lambda x: x.vs, leaves_out, is_leaf=is_res)

        new_state = KahanAdamWState(count, new_comp, new_m, new_v, new_ms, new_vs)
        return applied_updates, new_state

    return optax.GradientTransformation(init_fn, update_fn)


def split_grad_norms(grads: optax.Updates) -> dict[str, jax.Array]:
    """Compute separate L2 gradient norms for GDN, full attention, FFN, and lm_head."""
    buckets = {
        "gdn": jnp.zeros((), dtype=jnp.float32),
        "attention": jnp.zeros((), dtype=jnp.float32),
        "ffn": jnp.zeros((), dtype=jnp.float32),
        "lm_head": jnp.zeros((), dtype=jnp.float32),
        "other": jnp.zeros((), dtype=jnp.float32),
    }

    for path, leaf in jax.tree_util.tree_leaves_with_path(grads):
        key_str = "/".join(str(p) for p in path).lower()
        sq = jnp.sum(leaf.astype(jnp.float32) ** 2)
        if "gdn" in key_str:
            buckets["gdn"] = buckets["gdn"] + sq
        elif "attn" in key_str:
            buckets["attention"] = buckets["attention"] + sq
        elif "ffn" in key_str:
            buckets["ffn"] = buckets["ffn"] + sq
        elif "lm_head" in key_str or "embed" in key_str:
            buckets["lm_head"] = buckets["lm_head"] + sq
        else:
            buckets["other"] = buckets["other"] + sq

    total_sq = sum(buckets.values(), jnp.zeros((), dtype=jnp.float32))
    out = {f"grad_norm_{k}": jnp.sqrt(jnp.maximum(v, 0.0)) for k, v in buckets.items() if k != "other"}
    out["grad_norm_total"] = jnp.sqrt(jnp.maximum(total_sq, 0.0))
    return out
