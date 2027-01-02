"""Cloud TPU v6e-1 smoke test: real MFU, HBM, and component bottleneck profiler for MiMo-V2.6-Distill-Qwen-9B.

Benchmarks 1 complete 4-layer 3:1 hybrid block (3x Gated DeltaNet + 1x Full Gated Attention)
plus untied embed_tokens and lm_head (V=248,320) at exact Qwen3.5-9B dimensions on a single
TPU v6e-1 chip (918 BF16 TFLOPS / 1,836 INT8 TOPS, 31.25 GiB HBM).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from typing import Any

import jax
import jax.numpy as jnp

from data_pipeline.pack import active_cap_for_bucket

# Exact MiMo-V2.6-Distill-Qwen-9B (Qwen3_5ForConditionalGeneration) text backbone dims
D_MODEL = 4096
D_FF = 12288
VOCAB_SIZE = 248320
ATTN_Q_HEADS = 16
ATTN_KV_HEADS = 4
ATTN_HEAD_DIM = 256
GDN_K_HEADS = 16
GDN_V_HEADS = 32
GDN_HEAD_DIM = 128

V6E_PEAK_BF16_TFLOPS = 918.0
V6E_PEAK_INT8_TOPS = 1836.0


def rmsnorm(x: jax.Array, w: jax.Array, eps: float = 1e-6) -> jax.Array:
    x_f32 = x.astype(jnp.float32)
    var = jnp.mean(x_f32 * x_f32, axis=-1, keepdims=True)
    return (x_f32 * jax.lax.rsqrt(var + eps)).astype(x.dtype) * w


def swiglu_ffn_bf16(x: jax.Array, w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array) -> jax.Array:
    gate = jax.nn.silu(x @ w_gate)
    up = x @ w_up
    return (gate * up) @ w_down


def swiglu_ffn_int8(x: jax.Array, w_gate: jax.Array, w_up: jax.Array, w_down: jax.Array) -> jax.Array:
    """Dynamic per-channel W8A8 INT8 linear matmuls targeting v6e native 1,836 INT8 TOPS MXU."""
    def _int8_linear(a: jax.Array, w: jax.Array) -> jax.Array:
        a_scale = jnp.maximum(jnp.max(jnp.abs(a), axis=-1, keepdims=True), 1e-6) / 127.0
        w_scale = jnp.maximum(jnp.max(jnp.abs(w), axis=0, keepdims=True), 1e-6) / 127.0
        a_q = jnp.clip(jnp.round(a / a_scale), -127, 127).astype(jnp.int8)
        w_q = jnp.clip(jnp.round(w / w_scale), -127, 127).astype(jnp.int8)
        acc = jax.lax.dot_general(
            a_q,
            w_q,
            dimension_numbers=(((a.ndim - 1,), (0,)), ((), ())),
            preferred_element_type=jnp.int32,
        )
        return (acc.astype(jnp.float32) * (a_scale.astype(jnp.float32) * w_scale.astype(jnp.float32))).astype(a.dtype)

    gate = jax.nn.silu(_int8_linear(x, w_gate))
    up = _int8_linear(x, w_up)
    return _int8_linear(gate * up, w_down)


def _ffn_residual(x: jax.Array, params: dict[str, jax.Array], use_int8_ffn: bool) -> jax.Array:
    h2 = rmsnorm(x, params["norm2"])
    ffn = swiglu_ffn_int8 if use_int8_ffn else swiglu_ffn_bf16
    return x + ffn(h2, params["w_gate"], params["w_up"], params["w_down"])


def chunkwise_gdn_layer(
    x: jax.Array,
    segment_ids: jax.Array,
    params: dict[str, jax.Array],
    chunk_size: int,
    use_int8_ffn: bool,
) -> jax.Array:
    """Chunkwise Gated DeltaNet layer with GQA shared K-head gram and segment_ids reset."""
    b, s, _ = x.shape
    num_chunks = s // chunk_size

    h = rmsnorm(x, params["norm1"])
    # Projections: q/k (H_k=16, d=128 -> 2048), v/z (H_v=32, d=128 -> 4096)
    q = (h @ params["w_q"]).reshape(b, num_chunks, chunk_size, GDN_K_HEADS, GDN_HEAD_DIM)
    k = (h @ params["w_k"]).reshape(b, num_chunks, chunk_size, GDN_K_HEADS, GDN_HEAD_DIM)
    v = (h @ params["w_v"]).reshape(b, num_chunks, chunk_size, GDN_V_HEADS, GDN_HEAD_DIM)
    z = jax.nn.silu(h @ params["w_z"]).reshape(b, s, GDN_V_HEADS, GDN_HEAD_DIM)
    beta = jax.nn.sigmoid(h @ params["w_beta"]).reshape(b, num_chunks, chunk_size, GDN_V_HEADS, 1)
    decay = jax.nn.sigmoid(h @ params["w_decay"]).reshape(b, num_chunks, chunk_size, GDN_V_HEADS, 1)

    # Normalize q, k for stability
    q = q * jax.lax.rsqrt(jnp.sum(q * q, axis=-1, keepdims=True) + 1e-6)
    k = k * jax.lax.rsqrt(jnp.sum(k * k, axis=-1, keepdims=True) + 1e-6)

    # Shared key-head intra-chunk Gram Q @ K^T on H_k=16, then broadcast to H_v=32
    seg_chunks = segment_ids.reshape(b, num_chunks, chunk_size)
    same_seg = (seg_chunks[:, :, :, None] == seg_chunks[:, :, None, :])
    tril = jnp.tril(jnp.ones((chunk_size, chunk_size), dtype=jnp.bool_))
    chunk_mask = same_seg & tril[None, None, :, :]

    # [B, N, H_k, C, C]
    qk = jnp.einsum("bnihd,bnjhd->bnhij", q, k, preferred_element_type=jnp.float32)
    qk = jnp.where(chunk_mask[:, :, None, :, :], qk, 0.0).astype(jnp.bfloat16)
    # Broadcast H_k=16 -> H_v=32 (2x repeat)
    qk_v = jnp.repeat(qk, GDN_V_HEADS // GDN_K_HEADS, axis=2)

    # Chunk-level recurrent state carry [B, H_v, d, d] with segment boundary reset
    k_v = jnp.repeat(k, GDN_V_HEADS // GDN_K_HEADS, axis=3)
    q_v = jnp.repeat(q, GDN_V_HEADS // GDN_K_HEADS, axis=3)
    v_gated = v * beta

    def _chunk_step(state: jax.Array, inputs: tuple[jax.Array, ...]) -> tuple[jax.Array, jax.Array]:
        q_c, k_c, v_c, qk_c, dec_c, seg_c, prev_seg_end = inputs
        # Reset recurrent state when segment changes at chunk boundary
        keep_mask = (seg_c[:, 0] == prev_seg_end)[:, None, None, None].astype(state.dtype)
        state = state * keep_mask
        # Intra-chunk output + inter-chunk state read
        intra = jnp.einsum("bhij,bjhd->bihd", qk_c, v_c, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        inter = jnp.einsum("bihd,bhde->bihe", q_c, state, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        out_c = intra + inter
        # State decay + chunk KV update
        chunk_decay = jnp.mean(dec_c, axis=1, keepdims=False).transpose(0, 1, 2)[:, :, :, None]
        kv_update = jnp.einsum("bihd,bihe->bhde", k_c, v_c, preferred_element_type=jnp.float32)
        new_state = state * chunk_decay.astype(jnp.float32) + kv_update
        return new_state, out_c

    init_state = jnp.zeros((b, GDN_V_HEADS, GDN_HEAD_DIM, GDN_HEAD_DIM), dtype=jnp.float32)
    prev_seg_ends = jnp.concatenate([seg_chunks[:, :1, 0:1], seg_chunks[:, :-1, -1:]], axis=1).squeeze(-1)
    scan_inputs = (
        jnp.swapaxes(q_v, 0, 1),
        jnp.swapaxes(k_v, 0, 1),
        jnp.swapaxes(v_gated, 0, 1),
        jnp.swapaxes(qk_v, 0, 1),
        jnp.swapaxes(decay, 0, 1),
        jnp.swapaxes(seg_chunks, 0, 1),
        jnp.swapaxes(prev_seg_ends, 0, 1),
    )
    _, y_chunks = jax.lax.scan(_chunk_step, init_state, scan_inputs)
    y = jnp.swapaxes(y_chunks, 0, 1).reshape(b, s, GDN_V_HEADS, GDN_HEAD_DIM)
    y = (y * z).reshape(b, s, D_MODEL)
    x = x + (y @ params["w_o"])
    return _ffn_residual(x, params, use_int8_ffn)


def full_gated_attn_layer(
    x: jax.Array,
    segment_ids: jax.Array,
    params: dict[str, jax.Array],
    use_int8_ffn: bool,
) -> jax.Array:
    """Full Gated GQA Attention layer (H_q=16, H_kv=4, d_head=256) with packed segment masking."""
    b, s, _ = x.shape
    h = rmsnorm(x, params["norm1"])
    q = (h @ params["w_q"]).reshape(b, s, ATTN_Q_HEADS, ATTN_HEAD_DIM)
    q_gate = jax.nn.sigmoid(h @ params["w_q_gate"]).reshape(b, s, ATTN_Q_HEADS, ATTN_HEAD_DIM)
    k = (h @ params["w_k"]).reshape(b, s, ATTN_KV_HEADS, ATTN_HEAD_DIM)
    v = (h @ params["w_v"]).reshape(b, s, ATTN_KV_HEADS, ATTN_HEAD_DIM)

    same_seg = (segment_ids[:, None, :, None] == segment_ids[:, None, None, :])
    attn_out = jax.nn.dot_product_attention(
        q,
        k,
        v,
        mask=same_seg,
        is_causal=True,
    )
    attn_out = (attn_out * q_gate).reshape(b, s, D_MODEL)
    x = x + (attn_out @ params["w_o"])
    return _ffn_residual(x, params, use_int8_ffn)


def active_compacted_cce(
    hidden: jax.Array,
    targets: jax.Array,
    loss_mask: jax.Array,
    lm_head: jax.Array,
    *,
    active_cap: int,
    token_chunk: int = 1024,
    vocab_chunk: int = 16384,
) -> jax.Array:
    """Active-Token Compacted Cut Cross-Entropy with static XLA capacity buffer."""
    flat_h = hidden.reshape(-1, D_MODEL)
    flat_t = targets.reshape(-1)
    flat_m = loss_mask.reshape(-1) > 0

    idx = jnp.nonzero(flat_m, size=active_cap, fill_value=0)[0]
    valid = jnp.arange(active_cap) < jnp.sum(flat_m)

    comp_h = flat_h[idx]  # [active_cap, D]
    comp_t = flat_t[idx]  # [active_cap]

    num_t_chunks = active_cap // token_chunk
    num_v_chunks = math.ceil(VOCAB_SIZE / vocab_chunk)
    pad_v = num_v_chunks * vocab_chunk - VOCAB_SIZE
    lm_head_padded = (
        jnp.pad(lm_head, ((0, 0), (0, pad_v))) if pad_v > 0 else lm_head
    )

    h_chunks = comp_h.reshape(num_t_chunks, token_chunk, D_MODEL)
    t_chunks = comp_t.reshape(num_t_chunks, token_chunk)
    v_chunks = valid.reshape(num_t_chunks, token_chunk)
    w_v_chunks = lm_head_padded.reshape(D_MODEL, num_v_chunks, vocab_chunk).transpose(1, 0, 2)

    @jax.checkpoint
    def _token_chunk_loss(carry: jax.Array, tc_in: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, None]:
        hc, tc, vc = tc_in

        def _vocab_step(acc: tuple[jax.Array, jax.Array, jax.Array], vc_in: tuple[jax.Array, jax.Array]) -> tuple[tuple[jax.Array, jax.Array, jax.Array], None]:
            m_prev, l_prev, tgt_logit = acc
            w_vc, v_idx = vc_in
            logits = jnp.matmul(hc, w_vc, preferred_element_type=jnp.float32)
            v_start = v_idx * vocab_chunk
            v_ids = v_start + jnp.arange(vocab_chunk)
            logits = jnp.where(v_ids[None, :] < VOCAB_SIZE, logits, -1e9)
            m_cur = jnp.max(logits, axis=-1)
            m_new = jnp.maximum(m_prev, m_cur)
            l_new = l_prev * jnp.exp(m_prev - m_new) + jnp.sum(jnp.exp(logits - m_new[:, None]), axis=-1)

            in_chunk = (tc >= v_start) & (tc < v_start + vocab_chunk)
            local_t = jnp.clip(tc - v_start, 0, vocab_chunk - 1)
            gathered = logits[jnp.arange(token_chunk), local_t]
            tgt_logit = jnp.where(in_chunk, gathered, tgt_logit)
            return (m_new, l_new, tgt_logit), None

        init_acc = (
            jnp.full((token_chunk,), -1e9, dtype=jnp.float32),
            jnp.zeros((token_chunk,), dtype=jnp.float32),
            jnp.zeros((token_chunk,), dtype=jnp.float32),
        )
        (m_final, l_final, tgt_final), _ = jax.lax.scan(
            _vocab_step,
            init_acc,
            (w_v_chunks, jnp.arange(num_v_chunks)),
        )
        lse = m_final + jnp.log(l_final + 1e-12)
        nll = jnp.where(vc, lse - tgt_final, 0.0)
        return carry + jnp.sum(nll), None

    total_nll, _ = jax.lax.scan(_token_chunk_loss, jnp.array(0.0, dtype=jnp.float32), (h_chunks, t_chunks, v_chunks))
    return total_nll / jnp.maximum(jnp.sum(valid).astype(jnp.float32), 1.0)


def init_block_params(key: jax.Array) -> dict[str, Any]:
    """Initialize 1 complete 4-layer 3:1 hybrid block + embed + lm_head in BF16."""
    keys = jax.random.split(key, 64)
    ki = 0

    def _w(shape: tuple[int, ...], scale: float = 0.02) -> jax.Array:
        nonlocal ki
        ki += 1
        return (jax.random.normal(keys[ki], shape, dtype=jnp.bfloat16) * scale)

    gdn_layers = []
    for _ in range(3):
        gdn_layers.append(
            {
                "norm1": jnp.ones((D_MODEL,), dtype=jnp.bfloat16),
                "norm2": jnp.ones((D_MODEL,), dtype=jnp.bfloat16),
                "w_q": _w((D_MODEL, GDN_K_HEADS * GDN_HEAD_DIM)),
                "w_k": _w((D_MODEL, GDN_K_HEADS * GDN_HEAD_DIM)),
                "w_v": _w((D_MODEL, GDN_V_HEADS * GDN_HEAD_DIM)),
                "w_z": _w((D_MODEL, GDN_V_HEADS * GDN_HEAD_DIM)),
                "w_beta": _w((D_MODEL, GDN_V_HEADS)),
                "w_decay": _w((D_MODEL, GDN_V_HEADS)),
                "w_o": _w((D_MODEL, D_MODEL)),
                "w_gate": _w((D_MODEL, D_FF)),
                "w_up": _w((D_MODEL, D_FF)),
                "w_down": _w((D_FF, D_MODEL)),
            }
        )

    attn_layer = {
        "norm1": jnp.ones((D_MODEL,), dtype=jnp.bfloat16),
        "norm2": jnp.ones((D_MODEL,), dtype=jnp.bfloat16),
        "w_q": _w((D_MODEL, ATTN_Q_HEADS * ATTN_HEAD_DIM)),
        "w_q_gate": _w((D_MODEL, ATTN_Q_HEADS * ATTN_HEAD_DIM)),
        "w_k": _w((D_MODEL, ATTN_KV_HEADS * ATTN_HEAD_DIM)),
        "w_v": _w((D_MODEL, ATTN_KV_HEADS * ATTN_HEAD_DIM)),
        "w_o": _w((D_MODEL, D_MODEL)),
        "w_gate": _w((D_MODEL, D_FF)),
        "w_up": _w((D_MODEL, D_FF)),
        "w_down": _w((D_FF, D_MODEL)),
    }

    return {
        "embed": _w((VOCAB_SIZE, D_MODEL)),
        "gdn": gdn_layers,
        "attn": attn_layer,
        "final_norm": jnp.ones((D_MODEL,), dtype=jnp.bfloat16),
        "lm_head": _w((D_MODEL, VOCAB_SIZE)),
    }


def kahan_adamw_update(
    params: Any,
    grads: Any,
    comp: Any,
    m: Any,
    v: Any,
    step: jax.Array,
    lr: float = 7e-6,
    beta1: float = 0.9,
    beta2: float = 0.95,
    wd: float = 0.01,
    eps: float = 1e-8,
) -> tuple[Any, Any, Any, Any]:
    """BF16 Master Weights + BF16 Kahan Compensation + BF16 m + FP32 v AdamW."""
    bc1 = 1.0 - beta1**step
    bc2 = 1.0 - beta2**step

    def _upd(p: jax.Array, g: jax.Array, c: jax.Array, m_i: jax.Array, v_i: jax.Array):
        g_f32 = g.astype(jnp.float32)
        m_new = (beta1 * m_i.astype(jnp.float32) + (1.0 - beta1) * g_f32).astype(jnp.bfloat16)
        v_new = beta2 * v_i + (1.0 - beta2) * (g_f32 * g_f32)
        m_hat = m_new.astype(jnp.float32) / bc1
        v_hat = v_new / bc2
        delta = -lr * (m_hat / (jnp.sqrt(v_hat) + eps) + wd * p.astype(jnp.float32))
        y = delta - c.astype(jnp.float32)
        p_new = (p.astype(jnp.float32) + y).astype(jnp.bfloat16)
        c_new = ((p_new.astype(jnp.float32) - p.astype(jnp.float32)) - y).astype(jnp.bfloat16)
        return p_new, c_new, m_new, v_new

    leaves_p, treedef = jax.tree_util.tree_flatten(params)
    leaves_g = jax.tree_util.tree_leaves(grads)
    leaves_c = jax.tree_util.tree_leaves(comp)
    leaves_m = jax.tree_util.tree_leaves(m)
    leaves_v = jax.tree_util.tree_leaves(v)

    res = [_upd(p, g, c, mi, vi) for p, g, c, mi, vi in zip(leaves_p, leaves_g, leaves_c, leaves_m, leaves_v)]
    new_p = treedef.unflatten([r[0] for r in res])
    new_c = treedef.unflatten([r[1] for r in res])
    new_m = treedef.unflatten([r[2] for r in res])
    new_v = treedef.unflatten([r[3] for r in res])
    return new_p, new_c, new_m, new_v


def exact_4layer_step_flops(seq_len: int, active_cap: int, *, remat: bool = True) -> dict[str, float]:
    """Exact theoretical FLOPs for 1 forward+backward step of the 4-layer block + AC-CCE."""
    # Fwd matmul FLOPs per token: 2 * params_matmul
    # 3x GDN: q(4096*2048)+k(4096*2048)+v(4096*4096)+z(4096*4096)+o(4096*4096) + 3*4096*12288 FFN
    gdn_proj_params = (2 * D_MODEL * 2048 + 3 * D_MODEL * D_MODEL)
    ffn_params = 3 * D_MODEL * D_FF
    attn_proj_params = (2 * D_MODEL * D_MODEL + 2 * D_MODEL * (ATTN_KV_HEADS * ATTN_HEAD_DIM) + D_MODEL * D_MODEL)

    fwd_dense = 2.0 * seq_len * (3 * (gdn_proj_params + ffn_params) + (attn_proj_params + ffn_params))
    # Full attention causal SDPA: 2 * H_q * S^2 * d_head (causal halves 4*H*S^2*d to 2*H*S^2*d)
    fwd_sdpa = 2.0 * ATTN_Q_HEADS * (seq_len**2) * ATTN_HEAD_DIM
    fwd_lm = 2.0 * active_cap * D_MODEL * VOCAB_SIZE
    mult_layers = 4.0 if remat else 3.0
    total = mult_layers * (fwd_dense + fwd_sdpa) + 3.0 * fwd_lm
    return {
        "fwd_dense_tflops": fwd_dense / 1e12,
        "fwd_sdpa_tflops": fwd_sdpa / 1e12,
        "fwd_lm_tflops": fwd_lm / 1e12,
        "step_total_tflops": total / 1e12,
    }


def _time_fn(fn: Any, args: tuple[Any, ...], warmups: int = 2, trials: int = 7) -> dict[str, Any]:
    t0 = time.perf_counter()
    out = fn(*args)
    jax.block_until_ready(out)
    compile_s = time.perf_counter() - t0

    for _ in range(max(0, warmups - 1)):
        out = fn(*args)
        jax.block_until_ready(out)

    times_ms: list[float] = []
    for _ in range(trials):
        ts = time.perf_counter()
        out = fn(*args)
        jax.block_until_ready(out)
        times_ms.append((time.perf_counter() - ts) * 1000.0)

    times_ms.sort()
    return {
        "compile_s": round(compile_s, 3),
        "p50_ms": round(times_ms[len(times_ms) // 2], 3),
        "min_ms": round(times_ms[0], 3),
        "max_ms": round(times_ms[-1], 3),
        "trials": trials,
        "last_out": out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="TPU v6e-1 MFU and bottleneck smoke test.")
    parser.add_argument("--seq-len", type=int, default=8192)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--trials", type=int, default=7)
    parser.add_argument("--out", type=str, default="tpu_v6e_smoke_results.json")
    args = parser.parse_args()

    devices = jax.devices()
    print(f"JAX {jax.__version__} | Devices: {devices}", flush=True)

    seq_len = args.seq_len
    active_cap = active_cap_for_bucket(seq_len)
    key = jax.random.PRNGKey(42)
    params = init_block_params(key)

    input_ids = jax.random.randint(key, (1, seq_len), 0, VOCAB_SIZE, dtype=jnp.int32)
    targets = jax.random.randint(key, (1, seq_len), 0, VOCAB_SIZE, dtype=jnp.int32)
    # 25% active assistant tokens in 4 packed documents
    loss_mask = (jnp.arange(seq_len)[None, :] % 4 == 0).astype(jnp.int8)
    segment_ids = (jnp.arange(seq_len)[None, :] // (seq_len // 4) + 1).astype(jnp.int32)

    results: dict[str, Any] = {
        "jax_version": jax.__version__,
        "devices": [str(d) for d in devices],
        "seq_len": seq_len,
        "active_cap": active_cap,
        "chunk_size": args.chunk_size,
        "v6e_peak_bf16_tflops": V6E_PEAK_BF16_TFLOPS,
        "v6e_peak_int8_tops": V6E_PEAK_INT8_TOPS,
        "components": {},
        "end_to_end": {},
    }

    # --- Component benchmarks (fwd+bwd isolated to name exact limiters) ---
    sample_h = jax.random.normal(key, (1, seq_len, D_MODEL), dtype=jnp.bfloat16)

    @jax.jit
    def bench_ffn_bf16(h, p):
        def _loss(pp):
            return jnp.mean(swiglu_ffn_bf16(h, pp["w_gate"], pp["w_up"], pp["w_down"]).astype(jnp.float32) ** 2)
        return jax.value_and_grad(_loss)(p)

    @jax.jit
    def bench_ffn_int8(h, p):
        def _loss(pp):
            return jnp.mean(swiglu_ffn_int8(h, pp["w_gate"], pp["w_up"], pp["w_down"]).astype(jnp.float32) ** 2)
        return jax.value_and_grad(_loss)(p)

    @jax.jit
    def bench_gdn_c128(h, seg, p):
        def _loss(pp):
            return jnp.mean(chunkwise_gdn_layer(h, seg, pp, 128, False).astype(jnp.float32) ** 2)
        return jax.value_and_grad(_loss)(p)

    @jax.jit
    def bench_gdn_c256(h, seg, p):
        def _loss(pp):
            return jnp.mean(chunkwise_gdn_layer(h, seg, pp, 256, False).astype(jnp.float32) ** 2)
        return jax.value_and_grad(_loss)(p)

    @jax.jit
    def bench_attn(h, seg, p):
        def _loss(pp):
            return jnp.mean(full_gated_attn_layer(h, seg, pp, False).astype(jnp.float32) ** 2)
        return jax.value_and_grad(_loss)(p)

    @jax.jit
    def bench_ac_cce(h, tgt, msk, lm_w):
        def _loss(w):
            return active_compacted_cce(h, tgt, msk, w, active_cap=active_cap)
        return jax.value_and_grad(_loss)(lm_w)

    @jax.jit
    def bench_full_cce(h, tgt, lm_w):
        def _loss(w):
            full_mask = jnp.ones((1, seq_len), dtype=jnp.int8)
            return active_compacted_cce(h, tgt, full_mask, w, active_cap=seq_len)
        return jax.value_and_grad(_loss)(lm_w)

    ffn_flops = 3.0 * (2.0 * seq_len * 3 * D_MODEL * D_FF) / 1e12  # fwd+bwd (3x)
    for name, fn, fn_args, comp_tflops in [
        ("ffn_bf16_1layer", bench_ffn_bf16, (sample_h, params["attn"]), ffn_flops),
        ("ffn_int8_1layer", bench_ffn_int8, (sample_h, params["attn"]), ffn_flops),
        ("gdn_chunk128_1layer", bench_gdn_c128, (sample_h, segment_ids, params["gdn"][0]), None),
        ("gdn_chunk256_1layer", bench_gdn_c256, (sample_h, segment_ids, params["gdn"][0]), None),
        ("full_attn_1layer", bench_attn, (sample_h, segment_ids, params["attn"]), None),
        ("ac_cce_active_cap", bench_ac_cce, (sample_h, targets, loss_mask, params["lm_head"]), 3.0 * 2.0 * active_cap * D_MODEL * VOCAB_SIZE / 1e12),
        ("full_cce_uncompacted", bench_full_cce, (sample_h, targets, params["lm_head"]), 3.0 * 2.0 * seq_len * D_MODEL * VOCAB_SIZE / 1e12),
    ]:
        try:
            t = _time_fn(fn, fn_args, trials=args.trials)
        except Exception as exc:
            entry = {"error": f"{type(exc).__name__}: {str(exc).splitlines()[0][:200]}"}
            results["components"][name] = entry
            print(f"[component] {name}: ERROR {entry['error']}", flush=True)
            continue
        entry = {k: v for k, v in t.items() if k != "last_out"}
        if comp_tflops is not None:
            achieved = comp_tflops / (entry["p50_ms"] / 1000.0)
            entry["achieved_tflops"] = round(achieved, 2)
            entry["bf16_mfu_pct"] = round(100.0 * achieved / V6E_PEAK_BF16_TFLOPS, 2)
        results["components"][name] = entry
        print(f"[component] {name}: p50={entry['p50_ms']}ms [{entry['min_ms']}, {entry['max_ms']}]" + (f" ({entry['achieved_tflops']} TFLOPS, {entry['bf16_mfu_pct']}% BF16 MFU)" if comp_tflops else ""), flush=True)

    # Allocate Kahan optimizer state only for end-to-end step benchmark
    comp = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.bfloat16), params)
    m = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.bfloat16), params)
    v = jax.tree_util.tree_map(lambda p: jnp.zeros_like(p, dtype=jnp.float32), params)

    # --- End-to-end 4-layer 3:1 hybrid block + AC-CCE + BF16 Kahan AdamW ---
    for mode_name, use_int8 in [("bf16_4layer_sft_step", False), ("int8_ffn_4layer_sft_step", True)]:
        @jax.jit
        def train_step(p, c, m_s, v_s, ids, tgt, msk, seg, step_idx):
            def _loss_fn(pp):
                x = pp["embed"][ids]
                for gi in range(3):
                    x = jax.checkpoint(
                        lambda xx, gp: chunkwise_gdn_layer(xx, seg, gp, args.chunk_size, use_int8)
                    )(x, pp["gdn"][gi])
                x = jax.checkpoint(
                    lambda xx, ap: full_gated_attn_layer(xx, seg, ap, use_int8)
                )(x, pp["attn"])
                x = rmsnorm(x, pp["final_norm"])
                return active_compacted_cce(x, tgt, msk, pp["lm_head"], active_cap=active_cap)

            loss, grads = jax.value_and_grad(_loss_fn)(p)
            grad_norm = jnp.sqrt(
                sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree_util.tree_leaves(grads))
            )
            new_p, new_c, new_m, new_v = kahan_adamw_update(p, grads, c, m_s, v_s, step_idx)
            return new_p, new_c, new_m, new_v, loss, grad_norm

        t = _time_fn(
            train_step,
            (params, comp, m, v, input_ids, targets, loss_mask, segment_ids, jnp.array(1.0, dtype=jnp.float32)),
            trials=args.trials,
        )
        new_p, _, _, _, loss_val, gnorm_val = t["last_out"]
        loss_f = float(loss_val)
        gnorm_f = float(gnorm_val)
        weight_diff = float(jnp.max(jnp.abs(new_p["attn"]["w_o"].astype(jnp.float32) - params["attn"]["w_o"].astype(jnp.float32))))
        assert math.isfinite(loss_f), f"Non-finite loss: {loss_f}"
        assert gnorm_f > 0.0, f"Zero grad norm: {gnorm_f}"

        flops = exact_4layer_step_flops(seq_len, active_cap, remat=True)
        step_s = t["p50_ms"] / 1000.0
        achieved_tflops = flops["step_total_tflops"] / step_s
        mfu_bf16 = 100.0 * achieved_tflops / V6E_PEAK_BF16_TFLOPS
        tok_s = seq_len / step_s

        ac_cce_ms = results["components"].get("ac_cce_active_cap", {}).get("p50_ms", 0.0)
        est_32l_single_ms = (t["p50_ms"] - ac_cce_ms) * 8.0 + ac_cce_ms
        est_v6e8_tok_s = (8.0 * seq_len / (est_32l_single_ms / 1000.0)) * 0.88 if est_32l_single_ms > 0 else 0.0

        mem_stats = devices[0].memory_stats() or {}
        entry = {
            "compile_s": t["compile_s"],
            "p50_ms": t["p50_ms"],
            "min_ms": t["min_ms"],
            "max_ms": t["max_ms"],
            "trials": t["trials"],
            "loss": round(loss_f, 4),
            "grad_norm": round(gnorm_f, 4),
            "max_weight_delta": weight_diff,
            "step_total_tflops": round(flops["step_total_tflops"], 3),
            "achieved_tflops": round(achieved_tflops, 2),
            "bf16_mfu_pct": round(mfu_bf16, 2),
            "tokens_per_sec_4layer_1chip": round(tok_s, 1),
            "extrapolated_32layer_v6e8_tok_s": round(est_v6e8_tok_s, 1),
            "peak_hbm_gib": round(mem_stats.get("peak_bytes_in_use", 0) / (1024**3), 2),
            "hbm_limit_gib": round(mem_stats.get("bytes_limit", 0) / (1024**3), 2),
        }
        results["end_to_end"][mode_name] = entry
        print(
            f"[e2e] {mode_name}: p50={entry['p50_ms']}ms achieved={entry['achieved_tflops']} TFLOPS "
            f"MFU={entry['bf16_mfu_pct']}% peak_hbm={entry['peak_hbm_gib']}/{entry['hbm_limit_gib']} GiB "
            f"loss={entry['loss']} gnorm={entry['grad_norm']}",
            flush=True,
        )

    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2, sort_keys=True)
    print(f"Saved results to {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
