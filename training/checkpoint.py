"""Atomic weight and optimizer checkpoint manager (Orbax on TPU, Safetensors fallback locally/GCS)."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from safetensors.numpy import load_file as load_safetensors_np
from safetensors.numpy import save_file as save_safetensors_np

from data_pipeline.schema import write_json_atomic
from data_pipeline.storage import parse_gcs_uri
from training.optimizer import KahanAdamWState

_DTYPE_MAP: dict[str, Any] = {
    "bfloat16": jnp.bfloat16,
    "float32": jnp.float32,
    "float16": jnp.float16,
    "int8": jnp.int8,
    "uint8": jnp.uint8,
    "int32": jnp.int32,
}


def _has_orbax() -> bool:
    try:
        import orbax.checkpoint  # noqa: F401

        return True
    except ImportError:
        return False


def _flatten_pytree(tree: Any, prefix: str = "") -> dict[str, jax.Array]:
    out: dict[str, jax.Array] = {}
    if isinstance(tree, dict):
        for k, v in tree.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten_pytree(v, key))
    elif isinstance(tree, (list, tuple)):
        for idx, v in enumerate(tree):
            key = f"{prefix}.{idx}" if prefix else str(idx)
            out.update(_flatten_pytree(v, key))
    elif tree is not None:
        out[prefix] = jnp.asarray(tree)
    return out


def _unflatten_to_template(template: Any, flat: dict[str, jax.Array], prefix: str = "") -> Any:
    if isinstance(template, dict):
        return {
            k: _unflatten_to_template(v, flat, f"{prefix}.{k}" if prefix else str(k))
            for k, v in template.items()
        }
    if isinstance(template, list):
        return [
            _unflatten_to_template(v, flat, f"{prefix}.{i}" if prefix else str(i))
            for i, v in enumerate(template)
        ]
    if isinstance(template, tuple):
        vals = [
            _unflatten_to_template(v, flat, f"{prefix}.{i}" if prefix else str(i))
            for i, v in enumerate(template)
        ]
        if hasattr(template, "_fields"):
            return type(template)(*vals)
        return tuple(vals)
    if template is None:
        return None
    return flat[prefix]


def _save_arrays_safetensors(flat: dict[str, jax.Array], path: Path) -> None:
    """Save JAX arrays (including bfloat16 via uint16 bitcast) atomically to safetensors."""
    np_dict: dict[str, np.ndarray] = {}
    dtype_meta: dict[str, str] = {}
    for key, arr in flat.items():
        dtype_name = str(arr.dtype)
        dtype_meta[key] = dtype_name
        if arr.dtype == jnp.bfloat16:
            np_dict[key] = np.asarray(jax.lax.bitcast_convert_type(arr, jnp.uint16))
        else:
            np_dict[key] = np.asarray(arr)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    save_safetensors_np(np_dict, str(tmp), metadata={"jax_dtypes": json.dumps(dtype_meta)})
    tmp.replace(path)


def _load_arrays_safetensors(path: Path) -> dict[str, jax.Array]:
    from safetensors import safe_open

    with safe_open(str(path), framework="numpy") as fh:
        raw_meta = fh.metadata() or {}
    dtype_meta = json.loads(raw_meta.get("jax_dtypes", "{}"))
    np_dict = load_safetensors_np(str(path))
    out: dict[str, jax.Array] = {}
    for key, arr in np_dict.items():
        target = dtype_meta.get(key)
        if target == "bfloat16":
            out[key] = jax.lax.bitcast_convert_type(jnp.asarray(arr, dtype=jnp.uint16), jnp.bfloat16)
        elif target in _DTYPE_MAP:
            out[key] = jnp.asarray(arr, dtype=_DTYPE_MAP[target])
        else:
            out[key] = jnp.asarray(arr)
    return out


class CheckpointManager:
    """Persists and restores model params + KahanAdamWState with rolling retention."""

    def __init__(
        self,
        root_uri: str | Path,
        *,
        max_to_keep: int = 2,
        gcp_project: str | None = None,
        prefer_orbax: bool = True,
    ) -> None:
        self.root_uri = str(root_uri)
        self.is_gcs = self.root_uri.startswith("gs://")
        self.max_to_keep = max(int(max_to_keep), 1)
        self.gcp_project = gcp_project
        self.use_orbax = bool(prefer_orbax and _has_orbax())
        self._best_metric: float | None = None
        if not self.is_gcs:
            Path(self.root_uri).mkdir(parents=True, exist_ok=True)

    def _gcs_client(self):
        from google.cloud import storage

        return storage.Client(project=self.gcp_project)

    def _upload_dir_to_gcs(self, local_dir: Path, rel_subdir: str) -> str:
        bucket_name, base_prefix = parse_gcs_uri(self.root_uri)
        client = self._gcs_client()
        bucket = client.bucket(bucket_name)
        prefix = f"{base_prefix}/{rel_subdir}".strip("/")
        for file_path in sorted(local_dir.rglob("*")):
            if file_path.is_file():
                rel = file_path.relative_to(local_dir).as_posix()
                bucket.blob(f"{prefix}/{rel}").upload_from_filename(str(file_path))
        return f"gs://{bucket_name}/{prefix}"

    def _download_dir_from_gcs(self, gcs_dir: str, local_dir: Path) -> Path:
        bucket_name, prefix = parse_gcs_uri(gcs_dir)
        client = self._gcs_client()
        bucket = client.bucket(bucket_name)
        prefix_slash = prefix.rstrip("/") + "/"
        found = False
        for blob in bucket.list_blobs(prefix=prefix_slash):
            rel = blob.name[len(prefix_slash) :]
            if not rel:
                continue
            target = local_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            blob.download_to_filename(str(target))
            found = True
        if not found:
            raise FileNotFoundError(f"No checkpoint blobs found under {gcs_dir}")
        return local_dir

    def _write_local_bundle(
        self,
        target_dir: Path,
        params: Any,
        opt_state: KahanAdamWState | None,
        metadata: dict[str, Any],
    ) -> None:
        target_dir.mkdir(parents=True, exist_ok=True)
        if self.use_orbax:
            import orbax.checkpoint as ocp

            checkpointer = ocp.StandardCheckpointer()
            state = {"params": params}
            if opt_state is not None:
                state["opt_state"] = opt_state
            checkpointer.save(target_dir / "orbax_state", state, force=True)
            checkpointer.wait_until_finished()
            backend = "orbax"
        else:
            _save_arrays_safetensors(_flatten_pytree(params), target_dir / "params.safetensors")
            if opt_state is not None:
                opt_flat = _flatten_pytree(
                    {
                        "step": opt_state.step,
                        "comp": opt_state.comp,
                        "m": opt_state.m,
                        "v": opt_state.v,
                        "m_scale": opt_state.m_scale,
                        "v_scale": opt_state.v_scale,
                    }
                )
                _save_arrays_safetensors(opt_flat, target_dir / "opt_state.safetensors")
            backend = "safetensors"
        write_json_atomic({**metadata, "checkpoint_backend": backend}, target_dir / "metadata.json")

    def _prune_old_steps(self) -> None:
        if self.is_gcs:
            bucket_name, base_prefix = parse_gcs_uri(self.root_uri)
            client = self._gcs_client()
            bucket = client.bucket(bucket_name)
            prefix = f"{base_prefix}/".lstrip("/")
            step_names: set[str] = set()
            for blob in bucket.list_blobs(prefix=prefix):
                rel = blob.name[len(prefix) :]
                head = rel.split("/", 1)[0]
                if head.startswith("step_"):
                    step_names.add(head)
            for stale in sorted(step_names)[: -self.max_to_keep]:
                for blob in bucket.list_blobs(prefix=f"{prefix}{stale}/"):
                    blob.delete()
            return

        root = Path(self.root_uri)
        step_dirs = sorted(d for d in root.iterdir() if d.is_dir() and d.name.startswith("step_"))
        for stale in step_dirs[: -self.max_to_keep]:
            shutil.rmtree(stale)

    def save(
        self,
        step: int,
        params: Any,
        opt_state: KahanAdamWState | None,
        metadata: dict[str, Any],
        *,
        val_metric: float | None = None,
    ) -> str:
        """Save params, opt_state, and metadata; update `best` if val_metric improves."""
        step_name = f"step_{step:06d}"
        is_best = val_metric is not None and (
            self._best_metric is None or val_metric < self._best_metric
        )
        if is_best:
            self._best_metric = val_metric

        if self.is_gcs:
            with tempfile.TemporaryDirectory(prefix="ckpt_") as tmp_str:
                local_dir = Path(tmp_str) / step_name
                self._write_local_bundle(local_dir, params, opt_state, metadata)
                uri = self._upload_dir_to_gcs(local_dir, step_name)
                if is_best:
                    self._upload_dir_to_gcs(local_dir, "best")
            self._prune_old_steps()
            return uri

        step_dir = Path(self.root_uri) / step_name
        self._write_local_bundle(step_dir, params, opt_state, metadata)
        if is_best:
            best_dir = Path(self.root_uri) / "best"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            shutil.copytree(step_dir, best_dir)
        self._prune_old_steps()
        return str(step_dir)

    def restore(
        self,
        checkpoint_uri: str | Path,
        params_template: Any,
        opt_state_template: KahanAdamWState | None = None,
    ) -> tuple[Any, KahanAdamWState | None, dict[str, Any]]:
        """Restore `(params, opt_state, metadata)` from a local or GCS checkpoint directory."""
        uri = str(checkpoint_uri)
        if uri.startswith("gs://"):
            with tempfile.TemporaryDirectory(prefix="ckpt_restore_") as tmp_str:
                local_dir = self._download_dir_from_gcs(uri, Path(tmp_str))
                return self._restore_local_bundle(local_dir, params_template, opt_state_template)
        return self._restore_local_bundle(Path(uri), params_template, opt_state_template)

    @staticmethod
    def _restore_local_bundle(
        ckpt_dir: Path,
        params_template: Any,
        opt_state_template: KahanAdamWState | None,
    ) -> tuple[Any, KahanAdamWState | None, dict[str, Any]]:
        meta_path = ckpt_dir / "metadata.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        if metadata.get("checkpoint_backend") == "orbax" or (ckpt_dir / "orbax_state").exists():
            import orbax.checkpoint as ocp

            target = {"params": params_template}
            if opt_state_template is not None:
                target["opt_state"] = opt_state_template
            restored = ocp.StandardCheckpointer().restore(ckpt_dir / "orbax_state", target)
            return restored["params"], restored.get("opt_state"), metadata

        params_flat = _load_arrays_safetensors(ckpt_dir / "params.safetensors")
        params = _unflatten_to_template(params_template, params_flat)

        opt_state: KahanAdamWState | None = None
        opt_path = ckpt_dir / "opt_state.safetensors"
        if opt_state_template is not None and opt_path.exists():
            opt_flat = _load_arrays_safetensors(opt_path)
            opt_template_dict = {
                "step": opt_state_template.step,
                "comp": opt_state_template.comp,
                "m": opt_state_template.m,
                "v": opt_state_template.v,
                "m_scale": opt_state_template.m_scale,
                "v_scale": opt_state_template.v_scale,
            }
            restored_dict = _unflatten_to_template(opt_template_dict, opt_flat)
            opt_state = KahanAdamWState(
                step=restored_dict["step"],
                comp=restored_dict["comp"],
                m=restored_dict["m"],
                v=restored_dict["v"],
                m_scale=restored_dict["m_scale"],
                v_scale=restored_dict["v_scale"],
            )
        return params, opt_state, metadata

    def latest_checkpoint(self) -> str | None:
        """Return the URI of the newest saved step checkpoint, or None."""
        if self.is_gcs:
            bucket_name, base_prefix = parse_gcs_uri(self.root_uri)
            prefix = f"{base_prefix}/".lstrip("/")
            names = {
                blob.name[len(prefix) :].split("/", 1)[0]
                for blob in self._gcs_client().bucket(bucket_name).list_blobs(prefix=prefix)
                if blob.name[len(prefix) :].startswith("step_")
            }
            if not names:
                return None
            return f"gs://{bucket_name}/{prefix}{sorted(names)[-1]}"
        step_dirs = sorted(
            d for d in Path(self.root_uri).iterdir() if d.is_dir() and d.name.startswith("step_")
        )
        return str(step_dirs[-1]) if step_dirs else None
