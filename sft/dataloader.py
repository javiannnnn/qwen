"""Parquet dataset loader and short-to-long bucket curriculum scheduler for Stage A SFT."""

from __future__ import annotations

import math
from collections import OrderedDict, defaultdict
from pathlib import Path
from typing import Literal, Sequence

import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_pipeline.schema import PackedSequence, table_to_packed
from data_pipeline.storage import GcsShardStore, LocalShardStore, ShardStore
from sft.schema import BucketCurriculum, PackedBatch


class BucketCurriculumScheduler:
    """Select length buckets across training steps with short-to-long curriculum."""

    def __init__(
        self,
        curriculum: BucketCurriculum = "short_to_long",
        long_bucket_tail_fraction: float = 0.15,
        *,
        short_threshold: int = 32768,
    ) -> None:
        self.curriculum = curriculum
        self.long_bucket_tail_fraction = float(long_bucket_tail_fraction)
        self.short_threshold = int(short_threshold)

    def select_bucket(
        self,
        step: int,
        total_steps: int,
        available_buckets: Sequence[int],
        curriculum: BucketCurriculum | None = None,
        long_bucket_tail_fraction: float | None = None,
    ) -> int:
        """Select a bucket deterministically for `step` out of `total_steps`."""
        sorted_avail = sorted({int(b) for b in available_buckets})
        if not sorted_avail:
            raise ValueError("available_buckets cannot be empty")

        mode = self.curriculum if curriculum is None else curriculum
        tail_frac = (
            self.long_bucket_tail_fraction
            if long_bucket_tail_fraction is None
            else float(long_bucket_tail_fraction)
        )

        if mode == "none":
            pool = sorted_avail
        else:
            short_buckets = [b for b in sorted_avail if b <= self.short_threshold]
            long_buckets = [b for b in sorted_avail if b > self.short_threshold]
            total = max(int(total_steps), 1)
            short_steps = (
                total
                if tail_frac <= 0.0
                else (0 if tail_frac >= 1.0 else max(1, int(math.ceil(total * (1.0 - tail_frac)))))
            )
            in_tail = step >= short_steps
            pool = (long_buckets or short_buckets) if in_tail else (short_buckets or long_buckets)

        return pool[int(step) % len(pool)]


def packs_to_batch(packs: Sequence[PackedSequence]) -> PackedBatch:
    """Collate uniform-bucket PackedSequence records into a PackedBatch."""
    if not packs:
        raise ValueError("packs cannot be empty")
    bucket_size = packs[0].bucket_size
    if any(p.bucket_size != bucket_size for p in packs):
        raise ValueError("All packs in a microbatch must share the same bucket_size")

    return PackedBatch(
        input_ids=jnp.asarray([p.input_ids for p in packs], dtype=jnp.int32),
        labels=jnp.asarray([p.labels for p in packs], dtype=jnp.int32),
        loss_mask=jnp.asarray([p.loss_mask for p in packs], dtype=jnp.int32),
        segment_ids=jnp.asarray([p.segment_ids for p in packs], dtype=jnp.int32),
        position_ids=jnp.asarray([p.position_ids for p in packs], dtype=jnp.int32),
        bucket_size=bucket_size,
    )


class PackedParquetDataset:
    """Indexed PackedSequence dataset loaded from Parquet shards or memory."""

    def __init__(
        self,
        source: str | Path | Sequence[PackedSequence] | None = None,
        *,
        packs: Sequence[PackedSequence] | None = None,
        curriculum: BucketCurriculum = "short_to_long",
        long_bucket_tail_fraction: float = 0.15,
        seed: int = 42,
    ) -> None:
        self._index: dict[tuple[str, int], list[PackedSequence]] = defaultdict(list)
        self.scheduler = BucketCurriculumScheduler(
            curriculum=curriculum,
            long_bucket_tail_fraction=long_bucket_tail_fraction,
        )
        self.seed = int(seed)

        loaded_packs: list[PackedSequence] = []
        if packs is not None:
            loaded_packs.extend(packs)
        if source is not None:
            if isinstance(source, (str, Path)):
                loaded_packs.extend(self._load_from_path(Path(source)))
            else:
                loaded_packs.extend(source)

        for pack in loaded_packs:
            self._index[(pack.split, int(pack.bucket_size))].append(pack)

        for key in self._index:
            self._index[key].sort(key=lambda p: p.pack_id)

    @staticmethod
    def _load_from_path(path: Path) -> list[PackedSequence]:
        if path.is_file():
            shard_files = [path]
        elif path.is_dir():
            shard_files = sorted(path.glob("*.parquet"))
            if not shard_files:
                shard_files = sorted(path.rglob("*.parquet"))
        else:
            raise FileNotFoundError(f"Parquet path does not exist: {path}")

        if not shard_files:
            raise FileNotFoundError(f"No .parquet shard files found under: {path}")

        packs: list[PackedSequence] = []
        for shard in shard_files:
            table = pq.read_table(shard)
            packs.extend(table_to_packed(table))
        return packs

    @classmethod
    def from_packs(
        cls,
        packs: Sequence[PackedSequence],
        *,
        curriculum: BucketCurriculum = "short_to_long",
        long_bucket_tail_fraction: float = 0.15,
        seed: int = 42,
    ) -> PackedParquetDataset:
        """Construct an in-memory PackedParquetDataset from PackedSequence objects."""
        return cls(
            packs=packs,
            curriculum=curriculum,
            long_bucket_tail_fraction=long_bucket_tail_fraction,
            seed=seed,
        )

    def available_buckets(self, split: Literal["train", "val"] = "train") -> list[int]:
        """Return sorted bucket sizes present for `split`."""
        return sorted(b for (s, b), rows in self._index.items() if s == split and rows)

    def get_packs(
        self, split: Literal["train", "val"], bucket_size: int
    ) -> list[PackedSequence]:
        """Return all packs indexed under `(split, bucket_size)`."""
        return list(self._index.get((split, int(bucket_size)), []))

    def num_packs(self, split: Literal["train", "val"] | None = None) -> int:
        """Return total number of packs, optionally filtered by split."""
        if split is None:
            return sum(len(rows) for rows in self._index.values())
        return sum(len(rows) for (s, _), rows in self._index.items() if s == split)

    def sample_microbatches(
        self,
        step: int,
        total_steps: int,
        *,
        split: Literal["train", "val"] = "train",
        microbatch_size: int = 1,
        grad_accum_steps: int = 1,
        bucket_size: int | None = None,
    ) -> tuple[int, list[PackedBatch]]:
        """Sample `(bucket_size, microbatches)` deterministically for a step."""
        if microbatch_size <= 0 or grad_accum_steps <= 0:
            raise ValueError("microbatch_size and grad_accum_steps must be positive")

        avail = self.available_buckets(split)
        if not avail:
            raise ValueError(f"No packed sequences available for split '{split}'")

        if bucket_size is None:
            curriculum_mode: BucketCurriculum = (
                self.scheduler.curriculum if split == "train" else "none"
            )
            chosen_bucket = self.scheduler.select_bucket(
                step,
                total_steps,
                avail,
                curriculum=curriculum_mode,
            )
        else:
            chosen_bucket = int(bucket_size)

        bucket_packs = self._index.get((split, chosen_bucket), [])
        if not bucket_packs:
            raise ValueError(
                f"No packs found for split='{split}', bucket_size={chosen_bucket}"
            )

        n_packs = len(bucket_packs)
        per_step = microbatch_size * grad_accum_steps
        base_idx = step * per_step

        microbatches: list[PackedBatch] = []
        for acc_idx in range(grad_accum_steps):
            slice_packs = [
                bucket_packs[(base_idx + acc_idx * microbatch_size + b_idx + self.seed) % n_packs]
                for b_idx in range(microbatch_size)
            ]
            microbatches.append(packs_to_batch(slice_packs))

        return chosen_bucket, microbatches


class StreamingPackedDataset:
    """Memory-bounded Parquet shard loader supporting both local directories and gs:// URIs.

    Indexes only `(shard_key, row_idx)` metadata on init and streams Arrow slices directly
    to JAX `int32` arrays with an LRU cache of `max_cached_shards` shards.
    """

    def __init__(
        self,
        root_uri: str | Path,
        *,
        curriculum: BucketCurriculum = "short_to_long",
        long_bucket_tail_fraction: float = 0.15,
        seed: int = 42,
        gcp_project: str | None = None,
        max_cached_shards: int = 2,
    ) -> None:
        self.root_uri = str(root_uri)
        self.scheduler = BucketCurriculumScheduler(
            curriculum=curriculum,
            long_bucket_tail_fraction=long_bucket_tail_fraction,
        )
        self.seed = int(seed)
        self._max_cached = max(int(max_cached_shards), 1)
        self._cache: OrderedDict[str, pa.Table] = OrderedDict()
        self._index: dict[tuple[str, int], list[tuple[str, int]]] = defaultdict(list)

        self._store: ShardStore = (
            GcsShardStore(self.root_uri, project=gcp_project)
            if self.root_uri.startswith("gs://")
            else LocalShardStore(self.root_uri)
        )
        self._build_index()

    def _discover_shard_keys(self) -> list[str]:
        keys: list[str] = []
        for prefix in ("train", "val", ""):
            found = self._store.list_shards(prefix)
            if found:
                keys.extend(found)
        return sorted(set(keys))

    def _read_shard_table(self, shard_key: str, *, columns: list[str] | None = None) -> pa.Table:
        if isinstance(self._store, LocalShardStore):
            return pq.read_table(self._store._resolve(shard_key), columns=columns)
        assert isinstance(self._store, GcsShardStore)
        import io

        blob = self._store._bucket.blob(self._store._blob_name(shard_key))
        return pq.read_table(io.BytesIO(blob.download_as_bytes()), columns=columns)

    def _build_index(self) -> None:
        shard_keys = self._discover_shard_keys()
        if not shard_keys:
            raise FileNotFoundError(f"No packed Parquet shards found under: {self.root_uri}")

        for shard_key in shard_keys:
            meta = self._read_shard_table(shard_key, columns=["split", "bucket_size"])
            splits = meta.column("split").to_pylist()
            buckets = meta.column("bucket_size").to_pylist()
            for row_idx, (sp, b_size) in enumerate(zip(splits, buckets)):
                self._index[(str(sp), int(b_size))].append((shard_key, row_idx))

    def _get_shard(self, shard_key: str) -> pa.Table:
        cached = self._cache.get(shard_key)
        if cached is not None:
            self._cache.move_to_end(shard_key)
            return cached
        table = self._read_shard_table(
            shard_key,
            columns=["input_ids", "labels", "loss_mask", "segment_ids", "position_ids"],
        )
        self._cache[shard_key] = table
        if len(self._cache) > self._max_cached:
            self._cache.popitem(last=False)
        return table

    def available_buckets(self, split: Literal["train", "val"] = "train") -> list[int]:
        return sorted(b for (s, b), rows in self._index.items() if s == split and rows)

    def num_packs(self, split: Literal["train", "val"] | None = None) -> int:
        if split is None:
            return sum(len(rows) for rows in self._index.values())
        return sum(len(rows) for (s, _), rows in self._index.items() if s == split)

    def sample_microbatches(
        self,
        step: int,
        total_steps: int,
        *,
        split: Literal["train", "val"] = "train",
        microbatch_size: int = 1,
        grad_accum_steps: int = 1,
        bucket_size: int | None = None,
    ) -> tuple[int, list[PackedBatch]]:
        if microbatch_size <= 0 or grad_accum_steps <= 0:
            raise ValueError("microbatch_size and grad_accum_steps must be positive")

        avail = self.available_buckets(split)
        if not avail:
            raise ValueError(f"No packed sequences available for split '{split}'")

        if bucket_size is None:
            mode: BucketCurriculum = self.scheduler.curriculum if split == "train" else "none"
            chosen_bucket = self.scheduler.select_bucket(
                step, total_steps, avail, curriculum=mode
            )
        else:
            chosen_bucket = int(bucket_size)

        entries = self._index.get((split, chosen_bucket), [])
        if not entries:
            raise ValueError(
                f"No packs found for split='{split}', bucket_size={chosen_bucket}"
            )

        n_packs = len(entries)
        per_step = microbatch_size * grad_accum_steps
        base_idx = step * per_step

        microbatches: list[PackedBatch] = []
        for acc_idx in range(grad_accum_steps):
            rows_in: list[np.ndarray] = []
            rows_lbl: list[np.ndarray] = []
            rows_msk: list[np.ndarray] = []
            rows_seg: list[np.ndarray] = []
            rows_pos: list[np.ndarray] = []
            for b_idx in range(microbatch_size):
                shard_key, row_idx = entries[
                    (base_idx + acc_idx * microbatch_size + b_idx + self.seed) % n_packs
                ]
                tbl = self._get_shard(shard_key)
                rows_in.append(np.asarray(tbl.column("input_ids")[row_idx].as_py(), dtype=np.int32))
                rows_lbl.append(np.asarray(tbl.column("labels")[row_idx].as_py(), dtype=np.int32))
                rows_msk.append(np.asarray(tbl.column("loss_mask")[row_idx].as_py(), dtype=np.int32))
                rows_seg.append(np.asarray(tbl.column("segment_ids")[row_idx].as_py(), dtype=np.int32))
                rows_pos.append(np.asarray(tbl.column("position_ids")[row_idx].as_py(), dtype=np.int32))

            microbatches.append(
                PackedBatch(
                    input_ids=jnp.asarray(np.stack(rows_in), dtype=jnp.int32),
                    labels=jnp.asarray(np.stack(rows_lbl), dtype=jnp.int32),
                    loss_mask=jnp.asarray(np.stack(rows_msk), dtype=jnp.int32),
                    segment_ids=jnp.asarray(np.stack(rows_seg), dtype=jnp.int32),
                    position_ids=jnp.asarray(np.stack(rows_pos), dtype=jnp.int32),
                    bucket_size=chosen_bucket,
                )
            )

        return chosen_bucket, microbatches


def open_packed_dataset(
    uri: str | Path,
    *,
    curriculum: BucketCurriculum = "short_to_long",
    long_bucket_tail_fraction: float = 0.15,
    seed: int = 42,
    gcp_project: str | None = None,
) -> StreamingPackedDataset:
    """Open a local directory or gs:// packed Parquet dataset in streaming mode."""
    return StreamingPackedDataset(
        uri,
        curriculum=curriculum,
        long_bucket_tail_fraction=long_bucket_tail_fraction,
        seed=seed,
        gcp_project=gcp_project,
    )
