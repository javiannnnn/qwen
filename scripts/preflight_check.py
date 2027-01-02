"""Pre-flight validator verifying configs, model weights, SFT packs, RL tasks, and evals before TRC launch."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from rl.train_gspo import load_rl_tasks
from sft.dataloader import open_packed_dataset
from sft.schema import SFTConfig
from training.config import load_yaml_dict
from training.hf_weights import _hf_layer_key_map, _iter_safetensor_files, is_vision_key
from training.qwen3_5_model import Qwen35Config


def inspect_hf_model_dir(model_dir: Path) -> dict[str, Any]:
    """Verify config.json and safetensors key coverage without loading weights into RAM."""
    if not model_dir.is_dir():
        return {"ok": False, "error": f"model directory not found: {model_dir}"}
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return {"ok": False, "error": f"missing config.json in {model_dir}"}

    q_cfg = Qwen35Config.from_hf_config(model_dir)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        available_keys = set(json.loads(index_path.read_text(encoding="utf-8")).get("weight_map", {}).keys())
    else:
        from safetensors import safe_open

        available_keys = set()
        for shard in _iter_safetensor_files(model_dir):
            with safe_open(str(shard), framework="numpy") as fh:
                available_keys.update(fh.keys())

    required: list[str] = [
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    ]
    for idx in range(q_cfg.num_hidden_layers):
        for hf_k, _ in _hf_layer_key_map(idx, q_cfg.is_full_attention_layer(idx)).values():
            required.append(hf_k)

    missing = [
        k for k in required
        if k not in available_keys and k.replace("model.language_model.", "model.", 1) not in available_keys
    ]
    vision_keys = sum(1 for k in available_keys if is_vision_key(k))
    return {
        "ok": len(missing) == 0,
        "num_layers": q_cfg.num_hidden_layers,
        "vocab_size": q_cfg.vocab_size,
        "rope_theta": q_cfg.rope_theta,
        "total_keys": len(available_keys),
        "vision_keys_to_strip": vision_keys,
        "missing_text_keys": missing[:10],
    }


def run_preflight(
    *,
    train_config: Path = Path("configs/high_perf_training_config.yaml"),
    data_config: Path = Path("configs/data_pipeline.yaml"),
    profile: str = "v6e_8_sft",
    model_dir: Path | None = None,
    sft_data_dir: str = "data/sft/processed/packed",
    rl_tasks_path: Path = Path("data/rl/rl_prompts.jsonl"),
    eval_path: Path = Path("data/eval/eval_locked.jsonl"),
) -> dict[str, Any]:
    """Run all local and pre-TPU checks and return a structured readiness report."""
    train_yaml = load_yaml_dict(train_config)
    data_yaml = load_yaml_dict(data_config)
    sft_cfg = SFTConfig.from_yaml(train_config, profile=profile)  # type: ignore[arg-type]

    checks: dict[str, Any] = {}
    cap_match = (
        float(train_yaml["kernels_and_numerics"]["cce_active_cap_ratio"])
        == float(data_yaml["packing"]["active_cap_ratio"])
    )
    has_64k = 65536 in sft_cfg.buckets
    xla_cache = str(train_yaml["xla_flags"]["JAX_COMPILATION_CACHE_DIR"])
    checks["configs"] = {
        "ok": cap_match and has_64k and ("<bucket>" not in xla_cache),
        "active_cap_ratio": sft_cfg.active_cap_ratio,
        "buckets": sorted(sft_cfg.buckets.keys()),
        "xla_cache_dir": xla_cache,
    }

    if model_dir is not None:
        checks["model"] = inspect_hf_model_dir(model_dir)
    else:
        checks["model"] = {"ok": True, "skipped": "pass --model-dir once weights are uploaded"}

    try:
        ds = open_packed_dataset(sft_data_dir)
        checks["sft_data"] = {
            "ok": ds.num_packs("train") > 0 and ds.num_packs("val") > 0,
            "train_packs": ds.num_packs("train"),
            "val_packs": ds.num_packs("val"),
            "train_buckets": ds.available_buckets("train"),
        }
    except Exception as exc:
        checks["sft_data"] = {"ok": False, "error": str(exc)}

    if rl_tasks_path.is_file():
        tpu_tasks = load_rl_tasks(rl_tasks_path, skip_cuda_only=True)
        all_tasks = load_rl_tasks(rl_tasks_path, skip_cuda_only=False)
        checks["rl_tasks"] = {
            "ok": len(tpu_tasks) > 0,
            "total_tasks": len(all_tasks),
            "tpu_executable_tasks": len(tpu_tasks),
            "skipped_cuda_only_tasks": len(all_tasks) - len(tpu_tasks),
        }
    else:
        checks["rl_tasks"] = {"ok": False, "error": f"missing {rl_tasks_path}"}

    checks["eval_locked"] = {
        "ok": eval_path.is_file() and eval_path.stat().st_size > 0,
        "path": str(eval_path),
    }

    all_ok = all(bool(v.get("ok")) for v in checks.values())
    return {"ready": all_ok, "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-flight check before TRC TPU training.")
    parser.add_argument("--profile", default="v6e_8_sft", choices=["v6e_8_sft", "v6e_4_sft", "v5e_8_sft", "v4_8_sft"])
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--sft-data-dir", type=str, default="data/sft/processed/packed")
    args = parser.parse_args(argv)

    report = run_preflight(
        profile=args.profile,
        model_dir=args.model_dir,
        sft_data_dir=args.sft_data_dir,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["ready"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
