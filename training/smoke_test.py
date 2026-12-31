from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import json
from pathlib import Path
import statistics
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from training.config import GSPOConfig, LoRAConfig, ModelConfig, OptimizerConfig
from training.gspo import (
    EntropyCircuitBreaker,
    PackedGSPOBatch,
    build_gspo_optimizer,
    create_gspo_state,
    make_gspo_train_step,
)
from training.model import count_parameters, init_lora_params, init_model_params
from training.sft import SFTBatch, build_sft_optimizer, create_sft_state, make_sft_train_step


V6E_1_BF16_PEAK_TFLOPS = 918.0
V6E_1_INT8_PEAK_TOPS = 1836.0
V6E_1_USABLE_HBM_GIB = 31.25


def _device_memory_gib() -> dict[str, float]:
    dev = jax.devices()[0]
    try:
        stats = dev.memory_stats()
        if stats:
            return {
                "bytes_in_use_gib": round(stats.get("bytes_in_use", 0) / (1024**3), 3),
                "peak_bytes_in_use_gib": round(stats.get("peak_bytes_in_use", 0) / (1024**3), 3),
                "bytes_limit_gib": round(stats.get("bytes_limit", 0) / (1024**3), 3),
            }
    except Exception:
        pass
    return {"bytes_in_use_gib": 0.0, "peak_bytes_in_use_gib": 0.0, "bytes_limit_gib": 0.0}


def _make_synthetic_sft_batch(
    key: jax.Array,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    active_ratio: float = 0.25,
) -> SFTBatch:
    k1, k2 = jax.random.split(key)
    input_ids = jax.random.randint(k1, (batch_size, seq_len), 1, vocab_size, dtype=jnp.int32)
    targets = jnp.roll(input_ids, -1, axis=-1).at[:, -1].set(-100)
    loss_mask = (jax.random.uniform(k2, (batch_size, seq_len)) < active_ratio).astype(jnp.int32)
    loss_mask = loss_mask.at[:, -1].set(0)
    half = seq_len // 2
    seg = jnp.concatenate(
        [jnp.ones((batch_size, half), dtype=jnp.int32), jnp.full((batch_size, seq_len - half), 2, dtype=jnp.int32)],
        axis=1,
    )
    pos = jnp.concatenate(
        [
            jnp.broadcast_to(jnp.arange(half, dtype=jnp.int32)[None, :], (batch_size, half)),
            jnp.broadcast_to(jnp.arange(seq_len - half, dtype=jnp.int32)[None, :], (batch_size, seq_len - half)),
        ],
        axis=1,
    )
    return SFTBatch(
        input_ids=input_ids,
        targets=targets,
        loss_mask=loss_mask,
        segment_ids=seg,
        position_ids=pos,
    )


def _make_synthetic_gspo_batch(
    key: jax.Array,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    active_ratio: float = 0.25,
) -> PackedGSPOBatch:
    sft = _make_synthetic_sft_batch(key, batch_size, seq_len, vocab_size, active_ratio)
    old_lp = jnp.full((batch_size, seq_len), -np.log(float(vocab_size)), dtype=jnp.float32)
    half = seq_len // 2
    adv = jnp.concatenate(
        [jnp.full((batch_size, half), 0.5, dtype=jnp.float32), jnp.full((batch_size, seq_len - half), -0.5, dtype=jnp.float32)],
        axis=1,
    )
    valid_seq = jnp.ones((batch_size, seq_len), dtype=jnp.int32)
    return PackedGSPOBatch(
        input_ids=sft.input_ids,
        targets=sft.targets,
        assistant_mask=sft.loss_mask,
        segment_ids=sft.segment_ids,
        position_ids=sft.position_ids,
        old_logprobs=old_lp,
        advantages=adv,
        valid_seq_mask=valid_seq,
    )


def _estimate_step_flops(
    n_non_embed_params: int,
    hidden_size: int,
    vocab_size: int,
    batch_size: int,
    seq_len: int,
    active_capacity: int,
) -> float:
    # 6 * N_non_embed * tokens (fwd + bwd) + 6 * active_cap * D * V (AC-CCE lm_head)
    backbone = 6.0 * float(n_non_embed_params) * float(batch_size * seq_len)
    lm_head = 6.0 * float(active_capacity) * float(hidden_size) * float(vocab_size)
    return backbone + lm_head


def _diagnose_bottlenecks(report: dict[str, Any]) -> list[str]:
    findings: list[str] = []
    sft = report["sft"]
    gspo_lora = report["gspo_lora"]
    platform = report["hardware"]["platform"]

    if platform == "tpu":
        if sft["mfu_bf16_pct"] < 30.0:
            findings.append(
                f"SFT MFU is {sft['mfu_bf16_pct']:.1f}% (<30%). Increase batch_size or seq_len, "
                "enable aqt_int8_fwdbwd, and verify Tokamax GDN Pallas kernel in XProf."
            )
        if sft["memory"]["peak_bytes_in_use_gib"] > 0.85 * V6E_1_USABLE_HBM_GIB:
            findings.append(
                f"Peak HBM is {sft['memory']['peak_bytes_in_use_gib']:.2f} GiB (>85% of 31.25 GiB). "
                "Switch moment_precision to int8_blockwise_mv or remat_policy to full."
            )
    if gspo_lora["clip_fraction"] > 0.15:
        findings.append(
            f"GSPO clip_fraction is {gspo_lora['clip_fraction']:.3f} (>0.15). "
            "Check rollout-vs-trainer log-prob drift or lower gspo_peak_lr."
        )
    if sft["compile_seconds"] > 60.0:
        findings.append(
            f"XLA compile took {sft['compile_seconds']:.1f}s. Keep JAX_COMPILATION_CACHE_DIR enabled on GCS."
        )
    if not findings:
        findings.append("No critical bottlenecks detected in smoke test metrics.")
    return findings


def run_smoke_test(
    profile: str = "auto",
    batch_size: int | None = None,
    seq_len: int | None = None,
    trials: int = 5,
    xprof_dir: str | None = None,
) -> dict[str, Any]:
    platform = jax.devices()[0].platform
    if profile == "auto":
        profile = "v6e1" if platform == "tpu" else "cpu"

    if profile == "v6e1":
        model_cfg = ModelConfig.smoke_v6e1()
        bsz = batch_size or 2
        s_len = seq_len or 2048
        active_cap = model_cfg.active_capacity(bsz * s_len, align=256)
    else:
        model_cfg = ModelConfig.tiny_unit()
        bsz = batch_size or 2
        s_len = seq_len or 64
        active_cap = model_cfg.active_capacity(bsz * s_len, align=32)

    key = jax.random.PRNGKey(42)
    k_init, k_lora, k_sft, k_gspo = jax.random.split(key, 4)

    params = init_model_params(k_init, model_cfg, dtype=jnp.bfloat16)
    total_params = count_parameters(params)
    embed_and_head = params["embed_tokens"].size + params["lm_head"].size
    non_embed_params = total_params - embed_and_head

    # 1. SFT benchmark
    moment_prec = "int8_blockwise_mv" if profile == "v6e1" else "bf16_m_fp32_v"
    opt_cfg = OptimizerConfig(peak_lr=7e-6, moment_precision=moment_prec)
    sft_tx = build_sft_optimizer(opt_cfg, total_steps=100)
    sft_state = create_sft_state(params, sft_tx)
    sft_step = make_sft_train_step(model_cfg, sft_tx, active_capacity=active_cap)
    sft_batch = _make_synthetic_sft_batch(k_sft, bsz, s_len, model_cfg.vocab_size)

    t0 = time.perf_counter()
    sft_state, sft_metrics = sft_step(sft_state, sft_batch)
    jax.block_until_ready(sft_metrics["loss"])
    sft_compile_s = time.perf_counter() - t0

    # 1 extra warmup before timed trials
    sft_state, sft_metrics = sft_step(sft_state, sft_batch)
    jax.block_until_ready(sft_metrics["loss"])

    sft_times_ms: list[float] = []
    for _ in range(trials):
        ts = time.perf_counter()
        sft_state, sft_metrics = sft_step(sft_state, sft_batch)
        jax.block_until_ready(sft_metrics["loss"])
        sft_times_ms.append((time.perf_counter() - ts) * 1000.0)

    sft_p50_ms = statistics.median(sft_times_ms)
    sft_flops = _estimate_step_flops(non_embed_params, model_cfg.hidden_size, model_cfg.vocab_size, bsz, s_len, active_cap)
    sft_tflops_s = (sft_flops / 1e12) / max(sft_p50_ms / 1000.0, 1e-9)
    sft_mfu_bf16 = 100.0 * sft_tflops_s / V6E_1_BF16_PEAK_TFLOPS
    sft_mem = _device_memory_gib()

    # Optional separate un-timed XProf trace capture
    if xprof_dir:
        Path(xprof_dir).mkdir(parents=True, exist_ok=True)
        with jax.profiler.trace(xprof_dir):
            sft_state, sft_metrics = sft_step(sft_state, sft_batch)
            jax.block_until_ready(sft_metrics["loss"])

    # 2. GSPO with r=64 all-linear LoRA + zero-HBM reference toggle
    lora_rank = 64 if profile == "v6e1" else 8
    gspo_cfg = GSPOConfig(
        lora=LoRAConfig(enabled=True, rank=lora_rank, alpha=float(lora_rank * 2)),
    )
    lora_params = init_lora_params(k_lora, model_cfg, gspo_cfg.lora, dtype=jnp.bfloat16)
    gspo_tx = build_gspo_optimizer(gspo_cfg)
    gspo_state = create_gspo_state(params, gspo_tx, lora_params=lora_params, initial_kl_coef=0.0)
    gspo_step = make_gspo_train_step(model_cfg, gspo_cfg, gspo_tx, active_capacity=active_cap, max_docs_per_pack=4)
    gspo_batch = _make_synthetic_gspo_batch(k_gspo, bsz, s_len, model_cfg.vocab_size)

    t0 = time.perf_counter()
    gspo_state, gspo_metrics = gspo_step(gspo_state, gspo_batch)
    jax.block_until_ready(gspo_metrics["loss"])
    gspo_compile_s = time.perf_counter() - t0

    gspo_times_ms: list[float] = []
    breaker = EntropyCircuitBreaker(gspo_cfg.entropy_breaker)
    for _ in range(trials):
        ts = time.perf_counter()
        gspo_state, gspo_metrics = gspo_step(gspo_state, gspo_batch)
        jax.block_until_ready(gspo_metrics["loss"])
        gspo_times_ms.append((time.perf_counter() - ts) * 1000.0)
        breaker.observe(float(gspo_metrics["token_entropy"]))

    gspo_p50_ms = statistics.median(gspo_times_ms)
    gspo_mem = _device_memory_gib()

    report: dict[str, Any] = {
        "hardware": {
            "platform": platform,
            "device_count": jax.device_count(),
            "devices": [str(d) for d in jax.devices()],
            "profile": profile,
        },
        "model": {
            "total_params": total_params,
            "non_embed_params": non_embed_params,
            "lora_params": count_parameters(lora_params),
            "batch_size": bsz,
            "seq_len": s_len,
            "active_capacity": active_cap,
            "config": asdict(model_cfg),
        },
        "sft": {
            "compile_seconds": round(sft_compile_s, 3),
            "step_ms_p50": round(sft_p50_ms, 2),
            "step_ms_min": round(min(sft_times_ms), 2),
            "step_ms_max": round(max(sft_times_ms), 2),
            "tokens_per_sec": round((bsz * s_len) / max(sft_p50_ms / 1000.0, 1e-9), 1),
            "achieved_tflops_s": round(sft_tflops_s, 2),
            "mfu_bf16_pct": round(sft_mfu_bf16, 2),
            "loss": round(float(sft_metrics["loss"]), 4),
            "token_entropy": round(float(sft_metrics["token_entropy"]), 4),
            "grad_norm_gdn": round(float(sft_metrics["grad_norm_gdn"]), 4),
            "grad_norm_attention": round(float(sft_metrics["grad_norm_attention"]), 4),
            "grad_norm_ffn": round(float(sft_metrics["grad_norm_ffn"]), 4),
            "memory": sft_mem,
        },
        "gspo_lora": {
            "compile_seconds": round(gspo_compile_s, 3),
            "step_ms_p50": round(gspo_p50_ms, 2),
            "step_ms_min": round(min(gspo_times_ms), 2),
            "step_ms_max": round(max(gspo_times_ms), 2),
            "tokens_per_sec": round((bsz * s_len) / max(gspo_p50_ms / 1000.0, 1e-9), 1),
            "loss": round(float(gspo_metrics["loss"]), 5),
            "clip_fraction": round(float(gspo_metrics["clip_fraction"]), 4),
            "mean_logprob_gap": round(float(gspo_metrics["mean_logprob_gap"]), 4),
            "token_entropy": round(float(gspo_metrics["token_entropy"]), 4),
            "kl_div": round(float(gspo_metrics["kl_div"]), 6),
            "memory": gspo_mem,
        },
    }
    report["bottleneck_diagnosis"] = _diagnose_bottlenecks(report)
    return report


def run_mfu_sweep(
    profile: str = "auto",
    trials: int = 7,
    sustained_seconds: float = 900.0,
    xprof_dir: str | None = None,
) -> dict[str, Any]:
    """Run a 30-to-45 minute MFU matrix sweep + sustained stability run on TPU v6e-1 (or CPU)."""
    platform = jax.devices()[0].platform
    if profile == "auto":
        profile = "v6e1" if platform == "tpu" else "cpu"

    if profile == "v6e1":
        configs = [
            ("bf16_c64_b2s4096", "bf16", 64, "full", 2, 4096),
            ("int8fwd_c64_b2s4096", "aqt_int8_fwd", 64, "full", 2, 4096),
            ("int8fwdbwd_c64_b2s4096", "aqt_int8_fwdbwd", 64, "full", 2, 4096),
            ("int8fwdbwd_c128_b2s4096", "aqt_int8_fwdbwd", 128, "full", 2, 4096),
            ("int8fwdbwd_c64_b4s4096", "aqt_int8_fwdbwd", 64, "full", 4, 4096),
        ]
        base_cfg = ModelConfig.smoke_v6e1()
        align = 256
    else:
        configs = [
            ("bf16_c16_s64", "bf16", 16, "none", 2, 64),
            ("int8fwd_c16_s64", "aqt_int8_fwd", 16, "none", 2, 64),
        ]
        base_cfg = ModelConfig.tiny_unit()
        align = 32

    sweep_rows: list[dict[str, Any]] = []
    best_row: dict[str, Any] | None = None
    best_cfg_tuple = configs[0]

    for label, q_mode, c_size, remat, bsz, s_len in configs:
        cfg = ModelConfig(
            **{
                **asdict(base_cfg),
                "quantization_mode": q_mode,
                "gdn_chunk_size": c_size,
                "remat_policy": remat,
            }
        )
        active_cap = cfg.active_capacity(bsz * s_len, align=align)
        key = jax.random.PRNGKey(42)
        k_init, k_batch = jax.random.split(key)
        try:
            params = init_model_params(k_init, cfg, dtype=jnp.bfloat16)
            total_p = count_parameters(params)
            non_embed_p = total_p - params["embed_tokens"].size - params["lm_head"].size
            moment_prec = "int8_blockwise_mv" if profile == "v6e1" else "bf16_m_fp32_v"
            tx = build_sft_optimizer(OptimizerConfig(peak_lr=7e-6, moment_precision=moment_prec), total_steps=500)
            st = create_sft_state(params, tx)
            step_fn = make_sft_train_step(cfg, tx, active_capacity=active_cap)
            batch = _make_synthetic_sft_batch(k_batch, bsz, s_len, cfg.vocab_size)

            t0 = time.perf_counter()
            st, metrics = step_fn(st, batch)
            jax.block_until_ready(metrics["loss"])
            compile_s = time.perf_counter() - t0

            st, metrics = step_fn(st, batch)
            jax.block_until_ready(metrics["loss"])

            times_ms: list[float] = []
            for _ in range(trials):
                ts = time.perf_counter()
                st, metrics = step_fn(st, batch)
                jax.block_until_ready(metrics["loss"])
                times_ms.append((time.perf_counter() - ts) * 1000.0)

            p50_ms = statistics.median(times_ms)
            flops = _estimate_step_flops(non_embed_p, cfg.hidden_size, cfg.vocab_size, bsz, s_len, active_cap)
            tflops_s = (flops / 1e12) / max(p50_ms / 1000.0, 1e-9)
            mfu = 100.0 * tflops_s / V6E_1_BF16_PEAK_TFLOPS
            row = {
                "label": label,
                "status": "ok",
                "compile_s": round(compile_s, 2),
                "step_ms_p50": round(p50_ms, 2),
                "tokens_per_sec": round((bsz * s_len) / max(p50_ms / 1000.0, 1e-9), 1),
                "achieved_tflops_s": round(tflops_s, 2),
                "mfu_bf16_pct": round(mfu, 2),
                "grad_norm_gdn": round(float(metrics["grad_norm_gdn"]), 4),
                "grad_norm_attention": round(float(metrics["grad_norm_attention"]), 4),
                "memory": _device_memory_gib(),
            }
            if best_row is None or row["achieved_tflops_s"] > best_row["achieved_tflops_s"]:
                best_row = row
                best_cfg_tuple = (label, q_mode, c_size, remat, bsz, s_len)
        except Exception as exc:
            row = {"label": label, "status": f"error: {type(exc).__name__}: {exc}"}
        finally:
            for _name in ("st", "params", "batch", "step_fn"):
                if _name in locals():
                    del locals()[_name]
            gc.collect()
        print(json.dumps(row), flush=True)
        sweep_rows.append(row)

    # Sustained stability + XProf capture on the winning configuration
    win_label, win_q, win_c, win_remat, win_bsz, win_slen = best_cfg_tuple
    win_cfg = ModelConfig(
        **{
            **asdict(base_cfg),
            "quantization_mode": win_q,
            "gdn_chunk_size": win_c,
            "remat_policy": win_remat,
        }
    )
    win_cap = win_cfg.active_capacity(win_bsz * win_slen, align=align)
    moment_prec = "int8_blockwise_mv" if profile == "v6e1" else "bf16_m_fp32_v"
    params = init_model_params(jax.random.PRNGKey(99), win_cfg, dtype=jnp.bfloat16)
    tx = build_sft_optimizer(OptimizerConfig(peak_lr=7e-6, moment_precision=moment_prec), total_steps=10_000)
    st = create_sft_state(params, tx)
    step_fn = make_sft_train_step(win_cfg, tx, active_capacity=win_cap)
    batch = _make_synthetic_sft_batch(jax.random.PRNGKey(100), win_bsz, win_slen, win_cfg.vocab_size)

    st, metrics = step_fn(st, batch)
    jax.block_until_ready(metrics["loss"])

    if xprof_dir:
        Path(xprof_dir).mkdir(parents=True, exist_ok=True)
        with jax.profiler.trace(xprof_dir):
            st, metrics = step_fn(st, batch)
            jax.block_until_ready(metrics["loss"])

    start_sustained = time.perf_counter()
    sustained_steps = 0
    step_times: list[float] = []
    first_loss = float(metrics["loss"])
    last_loss = first_loss
    while (time.perf_counter() - start_sustained) < sustained_seconds:
        ts = time.perf_counter()
        st, metrics = step_fn(st, batch)
        jax.block_until_ready(metrics["loss"])
        step_times.append((time.perf_counter() - ts) * 1000.0)
        last_loss = float(metrics["loss"])
        sustained_steps += 1

    sustained_mem = _device_memory_gib()
    del st, params, batch, step_fn
    gc.collect()

    # Also run GSPO LoRA smoke check
    gspo_report = run_smoke_test(profile=profile, batch_size=min(win_bsz, 2), seq_len=min(win_slen, 4096 if profile == "v6e1" else 64), trials=trials)

    return {
        "hardware": gspo_report["hardware"],
        "sweep": sweep_rows,
        "best_config": win_label,
        "sustained_sft": {
            "duration_s": round(time.perf_counter() - start_sustained, 1),
            "steps_completed": sustained_steps,
            "step_ms_p50": round(statistics.median(step_times), 2) if step_times else 0.0,
            "step_ms_p95": round(sorted(step_times)[int(0.95 * (len(step_times) - 1))], 2) if step_times else 0.0,
            "first_loss": round(first_loss, 4),
            "last_loss": round(last_loss, 4),
            "memory": sustained_mem,
        },
        "gspo_lora": gspo_report["gspo_lora"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="TPU v6e-1 / CPU SFT + GSPO smoke test and profiler.")
    parser.add_argument("--profile", choices=["auto", "v6e1", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--sweep", action="store_true", help="Run full MFU matrix sweep + sustained run.")
    parser.add_argument("--sustained-seconds", type=float, default=900.0)
    parser.add_argument("--xprof-dir", type=str, default=None)
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    if args.sweep:
        report = run_mfu_sweep(
            profile=args.profile,
            trials=args.trials,
            sustained_seconds=args.sustained_seconds,
            xprof_dir=args.xprof_dir,
        )
    else:
        report = run_smoke_test(
            profile=args.profile,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            trials=args.trials,
            xprof_dir=args.xprof_dir,
        )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
