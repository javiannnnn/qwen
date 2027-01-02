"""Convert trained JAX/Orbax checkpoints to HF Safetensors + GGUF and verify RX 6800 XT fit."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Literal

import jax

from training.checkpoint import CheckpointManager
from training.hf_weights import export_jax_to_hf_safetensors
from training.qwen3_5_model import Qwen35Config, Qwen35Model

WeightQuant = Literal["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"]
KvQuant = Literal["fp16", "q8_0", "q8_0_q4_0", "q4_0"]

_WEIGHT_GIB: dict[WeightQuant, float] = {
    "Q4_K_M": 5.7,
    "Q5_K_M": 6.5,
    "Q6_K": 7.1,
    "Q8_0": 9.6,
}
_KV_BYTES_PER_ELEM: dict[KvQuant, float] = {
    "fp16": 2.0,
    "q8_0": 1.0625,
    "q8_0_q4_0": 0.8125,
    "q4_0": 0.5625,
}


def estimate_rx6800xt_vram_gib(
    weight_quant: WeightQuant = "Q4_K_M",
    kv_quant: KvQuant = "q8_0_q4_0",
    context_len: int = 262144,
    *,
    scratch_and_os_gib: float = 2.2,
) -> dict[str, float | bool]:
    """Compute exact Qwen3.5-9B VRAM budget on a 16 GiB AMD RX 6800 XT."""
    # 8 full-attention layers x 2 (K,V) x 4 kv_heads x 256 head_dim = 16,384 elems/token.
    kv_bytes = context_len * 16384 * _KV_BYTES_PER_ELEM[kv_quant]
    kv_gib = kv_bytes / (1024**3)
    # 24 Gated DeltaNet layers have a fixed 49.12 MiB FP32 recurrent state.
    gdn_state_gib = 49.12 / 1024.0
    weights_gib = _WEIGHT_GIB[weight_quant]
    total_gib = weights_gib + kv_gib + gdn_state_gib + scratch_and_os_gib
    return {
        "weights_gib": round(weights_gib, 3),
        "kv_cache_gib": round(kv_gib, 3),
        "gdn_state_gib": round(gdn_state_gib, 4),
        "scratch_and_os_gib": round(scratch_and_os_gib, 3),
        "total_vram_gib": round(total_gib, 3),
        "fits_16gb_rx6800xt": total_gib <= 15.5,
    }


def _copy_hf_metadata(base_hf_dir: Path, out_dir: Path) -> list[str]:
    copied: list[str] = []
    for name in (
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    ):
        src = base_hf_dir / name
        if src.is_file():
            shutil.copy2(src, out_dir / name)
            copied.append(name)
    return copied


def export_checkpoint_to_hf(
    checkpoint_uri: str | Path,
    out_dir: str | Path,
    *,
    config: Qwen35Config | None = None,
    base_hf_dir: str | Path | None = None,
    reattach_vision: bool = False,
    gcp_project: str | None = None,
) -> dict[str, object]:
    """Restore a JAX checkpoint and write Hugging Face Safetensors + metadata files."""
    cfg = config or Qwen35Config()
    model = Qwen35Model(cfg)
    template = model.init_params(jax.random.PRNGKey(0))
    mgr = CheckpointManager(Path(checkpoint_uri).parent, gcp_project=gcp_project)
    params, _, ckpt_meta = mgr.restore(checkpoint_uri, template, None)

    out_path = Path(out_dir)
    vision_src = base_hf_dir if (reattach_vision and base_hf_dir is not None) else None
    export_stats = export_jax_to_hf_safetensors(
        params, cfg, out_path, vision_source_dir=vision_src
    )
    copied_meta = _copy_hf_metadata(Path(base_hf_dir), out_path) if base_hf_dir else []
    return {
        "out_dir": str(out_path),
        "source_step": ckpt_meta.get("step"),
        "copied_metadata": copied_meta,
        **export_stats,
    }


def convert_hf_to_gguf(
    hf_dir: str | Path,
    gguf_out: str | Path,
    *,
    llama_cpp_dir: str | Path,
    quant_type: WeightQuant = "Q4_K_M",
) -> Path:
    """Invoke llama.cpp convert_hf_to_gguf.py and llama-quantize."""
    llama_root = Path(llama_cpp_dir)
    converter = llama_root / "convert_hf_to_gguf.py"
    if not converter.is_file():
        raise FileNotFoundError(f"llama.cpp converter not found: {converter}")

    out_path = Path(gguf_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    f16_path = out_path.with_suffix(".f16.gguf")
    subprocess.run(
        ["python", str(converter), str(hf_dir), "--outfile", str(f16_path), "--outtype", "bf16"],
        check=True,
    )
    quant_bin = shutil.which("llama-quantize") or str(llama_root / "build" / "bin" / "llama-quantize")
    subprocess.run([quant_bin, str(f16_path), str(out_path), quant_type], check=True)
    if f16_path.exists():
        f16_path.unlink()
    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export JAX checkpoint to HF Safetensors / GGUF.")
    parser.add_argument("--checkpoint-uri", type=str, default=None)
    parser.add_argument("--hf-out", type=Path, default=Path("exports/hf_model"))
    parser.add_argument("--base-hf-dir", type=Path, default=None)
    parser.add_argument("--reattach-vision", action="store_true")
    parser.add_argument("--llama-cpp-dir", type=Path, default=None)
    parser.add_argument("--gguf-out", type=Path, default=None)
    parser.add_argument("--quant", choices=["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"], default="Q4_K_M")
    parser.add_argument("--kv-quant", choices=["fp16", "q8_0", "q8_0_q4_0", "q4_0"], default="q8_0_q4_0")
    parser.add_argument("--check-vram-only", action="store_true")
    args = parser.parse_args(argv)

    vram_report = estimate_rx6800xt_vram_gib(args.quant, args.kv_quant, 262144)
    if args.check_vram_only:
        print(json.dumps({"rx6800xt_262k_vram": vram_report}, indent=2, sort_keys=True))
        return 0
    if not args.checkpoint_uri:
        raise ValueError("--checkpoint-uri is required unless --check-vram-only is set")

    result = export_checkpoint_to_hf(
        args.checkpoint_uri,
        args.hf_out,
        base_hf_dir=args.base_hf_dir,
        reattach_vision=args.reattach_vision,
    )
    if args.gguf_out and args.llama_cpp_dir:
        gguf_path = convert_hf_to_gguf(
            args.hf_out, args.gguf_out, llama_cpp_dir=args.llama_cpp_dir, quant_type=args.quant
        )
        result["gguf_path"] = str(gguf_path)
    result["rx6800xt_262k_vram"] = vram_report
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
