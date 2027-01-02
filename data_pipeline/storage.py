"""Sharded local and GCS storage boundary for streaming Parquet and JSON artifacts."""

from __future__ import annotations

import io
import json
import os
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol, TypeVar

import pyarrow as pa
import pyarrow.parquet as pq

from data_pipeline.schema import StorageConfig, write_json_atomic, write_parquet_atomic

T = TypeVar("T")


def parse_gcs_uri(uri: str) -> tuple[str, str]:
    """Split a gs://bucket/prefix URI into (bucket, normalized_prefix)."""
    if not uri.startswith("gs://"):
        raise ValueError(f"Expected gs:// URI, got: {uri}")
    remainder = uri[len("gs://") :].strip("/")
    if not remainder:
        raise ValueError(f"GCS URI missing bucket name: {uri}")
    parts = remainder.split("/", 1)
    bucket = parts[0]
    prefix = parts[1].strip("/") if len(parts) > 1 else ""
    return bucket, prefix


def shard_filename(shard_idx: int) -> str:
    """Return deterministic zero-padded Parquet shard filename."""
    return f"shard-{shard_idx:05d}.parquet"


class ShardStore(Protocol):
    """Storage boundary for streaming bounded Parquet shards and JSON manifests."""

    @property
    def root_uri(self) -> str: ...

    def uri_for(self, rel_path: str) -> str: ...

    def exists(self, rel_path: str) -> bool: ...

    def list_shards(self, prefix: str) -> list[str]: ...

    def clear_shards(self, prefix: str) -> int: ...

    def write_shard(self, prefix: str, shard_idx: int, table: pa.Table) -> str: ...

    def iter_shards(self, prefix: str) -> Iterator[pa.Table]: ...

    def read_json(self, rel_path: str) -> dict[str, Any]: ...

    def write_json(self, rel_path: str, data: dict[str, Any]) -> str: ...


class LocalShardStore:
    """Local filesystem ShardStore backed by PID-scoped atomic writes."""

    def __init__(self, root: str | Path) -> None:
        self._root = Path(root)
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root_uri(self) -> str:
        return str(self._root)

    def _resolve(self, rel_path: str) -> Path:
        clean = rel_path.strip("/").replace("\\", "/")
        return self._root / clean

    def uri_for(self, rel_path: str) -> str:
        return str(self._resolve(rel_path))

    def exists(self, rel_path: str) -> bool:
        return self._resolve(rel_path).exists()

    def list_shards(self, prefix: str) -> list[str]:
        directory = self._resolve(prefix)
        if not directory.exists():
            return []
        clean_prefix = prefix.strip("/")
        names = sorted(p.name for p in directory.glob("shard-*.parquet") if p.is_file())
        return [f"{clean_prefix}/{name}" if clean_prefix else name for name in names]

    def clear_shards(self, prefix: str) -> int:
        removed = 0
        for rel_path in self.list_shards(prefix):
            path = self._resolve(rel_path)
            if path.exists():
                path.unlink()
                removed += 1
        return removed

    def write_shard(self, prefix: str, shard_idx: int, table: pa.Table) -> str:
        clean_prefix = prefix.strip("/")
        rel_path = f"{clean_prefix}/{shard_filename(shard_idx)}" if clean_prefix else shard_filename(shard_idx)
        write_parquet_atomic(table, self._resolve(rel_path))
        return self.uri_for(rel_path)

    def iter_shards(self, prefix: str) -> Iterator[pa.Table]:
        for rel_path in self.list_shards(prefix):
            yield pq.read_table(self._resolve(rel_path))

    def read_json(self, rel_path: str) -> dict[str, Any]:
        return json.loads(self._resolve(rel_path).read_text(encoding="utf-8"))

    def write_json(self, rel_path: str, data: dict[str, Any]) -> str:
        target = self._resolve(rel_path)
        write_json_atomic(data, target)
        return str(target)


class GcsShardStore:
    """Google Cloud Storage ShardStore streaming zstd Parquet and JSON directly to GCS."""

    def __init__(
        self,
        uri: str,
        *,
        project: str | None = None,
        client: Any | None = None,
    ) -> None:
        bucket_name, base_prefix = parse_gcs_uri(uri)
        self._bucket_name = bucket_name
        self._base_prefix = base_prefix
        self._project = project
        self._client = client if client is not None else self._build_client(project)
        self._bucket = self._client.bucket(bucket_name)

    @staticmethod
    def _build_client(project: str | None) -> Any:
        try:
            from google.cloud import storage
        except ImportError as exc:
            raise ImportError(
                "google-cloud-storage is required for GCS streaming. "
                "Install it with: pip install google-cloud-storage"
            ) from exc
        try:
            return storage.Client(project=project)
        except Exception as exc:
            raise RuntimeError(
                "Failed to authenticate Google Cloud Storage client. "
                "Run 'gcloud auth application-default login' with javian67676767@gmail.com "
                "or set GOOGLE_APPLICATION_CREDENTIALS."
            ) from exc

    @property
    def root_uri(self) -> str:
        if self._base_prefix:
            return f"gs://{self._bucket_name}/{self._base_prefix}"
        return f"gs://{self._bucket_name}"

    def _blob_name(self, rel_path: str) -> str:
        clean = rel_path.strip("/")
        if self._base_prefix and clean:
            return f"{self._base_prefix}/{clean}"
        return self._base_prefix or clean

    def uri_for(self, rel_path: str) -> str:
        return f"gs://{self._bucket_name}/{self._blob_name(rel_path)}"

    def exists(self, rel_path: str) -> bool:
        return bool(self._bucket.blob(self._blob_name(rel_path)).exists())

    def list_shards(self, prefix: str) -> list[str]:
        clean_prefix = prefix.strip("/")
        gcs_prefix = self._blob_name(clean_prefix)
        if gcs_prefix and not gcs_prefix.endswith("/"):
            gcs_prefix += "/"
        blobs = self._client.list_blobs(self._bucket_name, prefix=gcs_prefix)
        matched: list[str] = []
        base_len = len(self._base_prefix) + 1 if self._base_prefix else 0
        for blob in blobs:
            name = str(blob.name)
            basename = os.path.basename(name)
            if basename.startswith("shard-") and basename.endswith(".parquet"):
                rel = name[base_len:] if base_len and name.startswith(f"{self._base_prefix}/") else name
                matched.append(rel)
        return sorted(matched)

    def clear_shards(self, prefix: str) -> int:
        removed = 0
        for rel_path in self.list_shards(prefix):
            self._bucket.blob(self._blob_name(rel_path)).delete()
            removed += 1
        return removed

    def write_shard(self, prefix: str, shard_idx: int, table: pa.Table) -> str:
        clean_prefix = prefix.strip("/")
        rel_path = f"{clean_prefix}/{shard_filename(shard_idx)}" if clean_prefix else shard_filename(shard_idx)
        buf = io.BytesIO()
        pq.write_table(table, buf, compression="zstd")
        buf.seek(0)
        blob = self._bucket.blob(self._blob_name(rel_path))
        blob.upload_from_file(buf, content_type="application/octet-stream")
        return self.uri_for(rel_path)

    def iter_shards(self, prefix: str) -> Iterator[pa.Table]:
        for rel_path in self.list_shards(prefix):
            blob = self._bucket.blob(self._blob_name(rel_path))
            raw = blob.download_as_bytes()
            yield pq.read_table(io.BytesIO(raw))

    def read_json(self, rel_path: str) -> dict[str, Any]:
        blob = self._bucket.blob(self._blob_name(rel_path))
        return json.loads(blob.download_as_text(encoding="utf-8"))

    def write_json(self, rel_path: str, data: dict[str, Any]) -> str:
        blob = self._bucket.blob(self._blob_name(rel_path))
        payload = json.dumps(data, indent=2, sort_keys=True)
        blob.upload_from_string(payload, content_type="application/json")
        return self.uri_for(rel_path)


def write_sharded_tables(
    store: ShardStore,
    prefix: str,
    items: Sequence[T],
    to_table: Callable[[list[T]], pa.Table],
    shard_max_rows: int,
) -> int:
    """Clear prior shards under prefix and write items in bounded Parquet shards."""
    store.clear_shards(prefix)
    if not items:
        store.write_shard(prefix, 0, to_table([]))
        return 1
    num_shards = 0
    for start in range(0, len(items), shard_max_rows):
        chunk = list(items[start : start + shard_max_rows])
        store.write_shard(prefix, num_shards, to_table(chunk))
        num_shards += 1
    return num_shards


def build_shard_store(
    storage_cfg: StorageConfig,
    *,
    output_dir_override: str | Path | None = None,
) -> ShardStore:
    """Instantiate LocalShardStore or GcsShardStore from config or CLI override."""
    if output_dir_override is not None:
        override_str = str(output_dir_override)
        if override_str.startswith("gs://"):
            return GcsShardStore(override_str, project=storage_cfg.gcp_project)
        return LocalShardStore(Path(override_str))
    if storage_cfg.backend == "gcs" or storage_cfg.uri.startswith("gs://"):
        return GcsShardStore(storage_cfg.uri, project=storage_cfg.gcp_project)
    return LocalShardStore(Path(storage_cfg.uri))
