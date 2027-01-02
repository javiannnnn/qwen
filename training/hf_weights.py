"""Hugging Face Safetensors <-> JAX Qwen3.5-9B weight loader, vision stripper, and exporter.

Verified against `XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B` `model.safetensors.index.json`
(760 total keys: 333 `model.visual.*` keys stripped when `strip_vision_tower=True`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as save_safetensors_np

from training.qwen3_5_model import Qwen35Config
from training.sharding import shard_pytree

_VISION_PREFIXES = ("visual.", "vision_tower.", "model.visual.", "model.vision_tower.")


def is_vision_key(key: str) -> bool:
    """Return True if a Hugging Face tensor name belongs to the ViT vision encoder."""
    return key.startswith(_VISION_PREFIXES)


def _iter_safetensor_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index = json.loads(index_path.read_text(encoding="utf-8"))
        shard_names = sorted(set(index.get("weight_map", {}).values()))
        return [model_dir / name for name in shard_names]
    single = model_dir / "model.safetensors"
    if single.is_file():
        return [single]
    shards = sorted(model_dir.glob("*.safetensors"))
    if not shards:
        raise FileNotFoundError(f"No .safetensors files found in {model_dir}")
    return shards


def _hf_layer_key_map(layer_idx: int, is_full_attn: bool) -> dict[str, tuple[str, str]]:
    """Map internal layer keys -> (hf_key, transform in {'none', 'transpose', 'conv1d', 'f32'})."""
    p = f"model.language_model.layers.{layer_idx}"
    mapping: dict[str, tuple[str, str]] = {
        "input_layernorm": (f"{p}.input_layernorm.weight", "none"),
        "post_attention_layernorm": (f"{p}.post_attention_layernorm.weight", "none"),
        "mlp_gate_proj": (f"{p}.mlp.gate_proj.weight", "transpose"),
        "mlp_up_proj": (f"{p}.mlp.up_proj.weight", "transpose"),
        "mlp_down_proj": (f"{p}.mlp.down_proj.weight", "transpose"),
    }
    if is_full_attn:
        mapping.update(
            {
                "q_proj": (f"{p}.self_attn.q_proj.weight", "transpose"),
                "k_proj": (f"{p}.self_attn.k_proj.weight", "transpose"),
                "v_proj": (f"{p}.self_attn.v_proj.weight", "transpose"),
                "o_proj": (f"{p}.self_attn.o_proj.weight", "transpose"),
                "q_norm": (f"{p}.self_attn.q_norm.weight", "none"),
                "k_norm": (f"{p}.self_attn.k_norm.weight", "none"),
            }
        )
    else:
        mapping.update(
            {
                "in_proj_qkv": (f"{p}.linear_attn.in_proj_qkv.weight", "transpose"),
                "in_proj_z": (f"{p}.linear_attn.in_proj_z.weight", "transpose"),
                "in_proj_b": (f"{p}.linear_attn.in_proj_b.weight", "transpose"),
                "in_proj_a": (f"{p}.linear_attn.in_proj_a.weight", "transpose"),
                "conv1d": (f"{p}.linear_attn.conv1d.weight", "conv1d"),
                "A_log": (f"{p}.linear_attn.A_log", "f32"),
                "dt_bias": (f"{p}.linear_attn.dt_bias", "none"),
                "norm": (f"{p}.linear_attn.norm.weight", "none"),
                "out_proj": (f"{p}.linear_attn.out_proj.weight", "transpose"),
            }
        )
    return mapping


def _load_raw_hf_tensors(
    model_dir: Path, *, strip_vision_tower: bool
) -> tuple[dict[str, np.ndarray], int]:
    raw: dict[str, np.ndarray] = {}
    stripped = 0
    for shard in _iter_safetensor_files(model_dir):
        with safe_open(str(shard), framework="numpy") as fh:
            for key in fh.keys():
                if strip_vision_tower and is_vision_key(key):
                    stripped += 1
                    continue
                raw[key] = fh.get_tensor(key)
    return raw, stripped


def load_hf_text_weights(
    model_dir: str | Path,
    config: Qwen35Config,
    *,
    strip_vision_tower: bool = True,
    mesh: Any | None = None,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Load HF Safetensors weights into a Qwen35Model JAX PyTree (stripping ViT keys)."""
    raw, stripped_vision = _load_raw_hf_tensors(
        Path(model_dir), strip_vision_tower=strip_vision_tower
    )

    def _to_host_or_jax(arr: np.ndarray, dtype: Any) -> Any:
        if mesh is not None:
            # Keep on host RAM until shard_pytree places each tensor directly across the mesh.
            return np.asarray(arr, dtype=np.float32 if dtype == jnp.float32 else np.float32)
        return jnp.asarray(arr, dtype=dtype)

    def _take(hf_key: str, transform: str = "none") -> Any:
        if hf_key not in raw:
            alt = hf_key.replace("model.language_model.", "model.", 1)
            if alt in raw:
                hf_key = alt
            else:
                raise KeyError(f"Missing required HF weight tensor: {hf_key}")
        arr = raw[hf_key]
        if transform == "transpose":
            arr = np.ascontiguousarray(arr.T)
            return _to_host_or_jax(arr, jnp.bfloat16)
        if transform == "conv1d":
            if arr.ndim == 3 and arr.shape[1] == 1:
                arr = arr[:, 0, :]
            return _to_host_or_jax(arr, jnp.bfloat16)
        if transform == "f32":
            return _to_host_or_jax(arr, jnp.float32)
        return _to_host_or_jax(arr, jnp.bfloat16)

    def _take_typed(hf_key: str, transform: str = "none") -> tuple[Any, Any]:
        dtype = jnp.float32 if transform == "f32" else jnp.bfloat16
        return _take(hf_key, transform), dtype

    layers: list[dict[str, Any]] = []
    layer_dtypes: list[dict[str, Any]] = []
    for idx in range(config.num_hidden_layers):
        kmap = _hf_layer_key_map(idx, config.is_full_attention_layer(idx))
        ld: dict[str, Any] = {}
        lt: dict[str, Any] = {}
        for k, (hf_k, tr) in kmap.items():
            ld[k], lt[k] = _take_typed(hf_k, tr)
        layers.append(ld)
        layer_dtypes.append(lt)

    e_val, e_dt = _take_typed("model.language_model.embed_tokens.weight", "none")
    n_val, n_dt = _take_typed("model.language_model.norm.weight", "none")
    h_val, h_dt = _take_typed("lm_head.weight", "transpose")
    params: dict[str, Any] = {
        "embed_tokens": e_val,
        "layers": layers,
        "final_norm": n_val,
        "lm_head": h_val,
    }
    if mesh is not None:
        from jax.sharding import NamedSharding
        from training.sharding import _partition_spec_for_leaf

        dtypes_tree: dict[str, Any] = {
            "embed_tokens": e_dt,
            "layers": layer_dtypes,
            "final_norm": n_dt,
            "lm_head": h_dt,
        }
        del raw
        params = jax.tree_util.tree_map(
            lambda x, dt: jax.device_put(
                jnp.asarray(x, dtype=dt),
                NamedSharding(mesh, _partition_spec_for_leaf(x, mesh)),
            ),
            params,
            dtypes_tree,
        )
        raw_count = -1
    else:
        raw_count = len(raw)
    stats = {
        "loaded_text_tensors": raw_count,
        "stripped_vision_tensors": stripped_vision,
        "num_layers": config.num_hidden_layers,
    }
    return params, stats


def export_jax_to_hf_safetensors(
    params: dict[str, Any],
    config: Qwen35Config,
    out_dir: str | Path,
    *,
    vision_source_dir: str | Path | None = None,
) -> dict[str, int]:
    """Export trained JAX Qwen35Model params to HF Safetensors, optionally re-attaching ViT."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {}

    def _put(hf_key: str, arr: jax.Array, transform: str = "none") -> None:
        arr_np = np.asarray(arr.astype(jnp.float32))
        if transform == "transpose":
            arr_np = np.ascontiguousarray(arr_np.T)
        elif transform == "conv1d" and arr_np.ndim == 2:
            arr_np = np.ascontiguousarray(arr_np[:, None, :])
        tensors[hf_key] = arr_np

    _put("model.language_model.embed_tokens.weight", params["embed_tokens"], "none")
    _put("model.language_model.norm.weight", params["final_norm"], "none")
    _put("lm_head.weight", params["lm_head"], "transpose")

    for idx, layer in enumerate(params["layers"]):
        kmap = _hf_layer_key_map(idx, config.is_full_attention_layer(idx))
        for local_k, (hf_k, tr) in kmap.items():
            _put(hf_k, layer[local_k], tr)

    reattached_vision = 0
    if vision_source_dir is not None:
        for shard in _iter_safetensor_files(Path(vision_source_dir)):
            with safe_open(str(shard), framework="numpy") as fh:
                for key in fh.keys():
                    if is_vision_key(key):
                        tensors[key] = fh.get_tensor(key)
                        reattached_vision += 1

    save_safetensors_np(tensors, str(out_path / "model.safetensors"))
    return {
        "exported_text_tensors": len(tensors) - reattached_vision,
        "reattached_vision_tensors": reattached_vision,
    }


def check_logit_parity(
    jax_logits: jax.Array,
    ref_logits: jax.Array,
    *,
    max_abs_tol: float = 2e-2,
) -> dict[str, float | bool]:
    """Compare JAX logits against PyTorch/reference logits for Day-1 bring-up parity."""
    diff = jnp.abs(jax_logits.astype(jnp.float32) - ref_logits.astype(jnp.float32))
    max_abs = float(jnp.max(diff))
    mean_abs = float(jnp.mean(diff))
    return {
        "max_abs_diff": max_abs,
        "mean_abs_diff": mean_abs,
        "passed": max_abs <= max_abs_tol,
    }
