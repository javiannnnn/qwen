"""Low-memory streaming Cross-Bucket BFD packer using metadata-only bin assignment and Arrow/NumPy writes."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash

from data_pipeline.pack import (
    PackBin,
    assign_bfd_bins,
    split_by_group,
    summarize_pack_metrics,
)
from data_pipeline.schema import (
    PACKED_ARROW_SCHEMA,
    PipelineConfig,
    write_json_atomic,
    write_parquet_atomic,
)


@dataclass
class _DocMeta:
    shard_idx: int
    row_idx: int
    trajectory_id: str
    source: str
    domain: str
    group_key: str
    total_tokens: int
    active_tokens: int


def _split_meta(
    metas: list[_DocMeta],
    val_fraction: float,
    seed: int,
) -> tuple[list[_DocMeta], list[_DocMeta]]:
    return split_by_group(
        metas,
        group_key_fn=lambda m: m.group_key,
        item_id_fn=lambda m: m.trajectory_id,
        val_fraction=val_fraction,
        seed=seed,
    )


def _assign_bins(
    metas: list[_DocMeta],
    length_buckets: list[int],
    active_cap_ratio: float,
    active_cap_align: int,
    curriculum: str,
) -> list[PackBin[_DocMeta]]:
    return assign_bfd_bins(
        metas,
        total_tokens_fn=lambda m: m.total_tokens,
        active_tokens_fn=lambda m: m.active_tokens,
        item_id_fn=lambda m: m.trajectory_id,
        length_buckets=length_buckets,
        active_cap_ratio=active_cap_ratio,
        active_cap_align=active_cap_align,
        curriculum=curriculum,
    )


def _numpy_list_to_large_list(arrays: list[np.ndarray], arrow_type: pa.DataType) -> pa.Array:
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    if arrays:
        np.cumsum([len(a) for a in arrays], out=offsets[1:])
        flat = np.concatenate(arrays)
    else:
        flat = np.empty(0, dtype=arrow_type.to_pandas_dtype())
    return pa.LargeListArray.from_arrays(
        pa.array(offsets, type=pa.int64()),
        pa.array(flat, type=arrow_type),
    )


def _pack_chunk_to_table(
    chunk_bins: list[PackBin[_DocMeta]],
    start_idx: int,
    shard_files: list[Path],
    split: Literal["train", "val"],
    pad_token_id: int,
) -> tuple[pa.Table, int]:
    needed_shards = sorted({d.shard_idx for b in chunk_bins for d in b.docs})
    shard_cache: dict[int, tuple[pa.Array, pa.Array]] = {}
    for si in needed_shards:
        tbl = pq.read_table(shard_files[si], columns=["input_ids", "loss_mask"])
        shard_cache[si] = (tbl["input_ids"], tbl["loss_mask"])

    pack_ids: list[str] = []
    splits: list[str] = []
    bucket_sizes: list[int] = []
    arr_input_ids: list[np.ndarray] = []
    arr_labels: list[np.ndarray] = []
    arr_loss_mask: list[np.ndarray] = []
    arr_segment_ids: list[np.ndarray] = []
    arr_position_ids: list[np.ndarray] = []
    real_tokens_col: list[int] = []
    active_tokens_col: list[int] = []
    num_docs_col: list[int] = []
    doc_ids_col: list[list[str]] = []
    overflows = 0

    for local_i, b in enumerate(chunk_bins):
        if b.used_active > b.active_cap or b.used_tokens > b.bucket_size:
            overflows += 1

        bs = b.bucket_size
        inp = np.full(bs, pad_token_id, dtype=np.int32)
        msk = np.zeros(bs, dtype=np.int8)
        seg = np.zeros(bs, dtype=np.int32)
        pos = np.zeros(bs, dtype=np.int32)

        cursor = 0
        doc_ids: list[str] = []
        for doc_idx, d in enumerate(b.docs, start=1):
            col_in, col_mk = shard_cache[d.shard_idx]
            doc_in = np.asarray(col_in[d.row_idx].as_py(), dtype=np.int32)
            doc_mk = np.asarray(col_mk[d.row_idx].as_py(), dtype=np.int8)
            n = len(doc_in)
            inp[cursor : cursor + n] = doc_in
            msk[cursor : cursor + n] = doc_mk
            seg[cursor : cursor + n] = doc_idx
            pos[cursor : cursor + n] = np.arange(n, dtype=np.int32)
            cursor += n
            doc_ids.append(d.trajectory_id)

        pack_ids.append(f"{split}_{bs}_{start_idx + local_i:06d}")
        splits.append(split)
        bucket_sizes.append(bs)
        arr_input_ids.append(inp)
        arr_labels.append(np.where(msk == 1, inp, np.int32(-100)))
        arr_loss_mask.append(msk)
        arr_segment_ids.append(seg)
        arr_position_ids.append(pos)
        real_tokens_col.append(b.used_tokens)
        active_tokens_col.append(b.used_active)
        num_docs_col.append(len(b.docs))
        doc_ids_col.append(doc_ids)

    shard_cache.clear()
    table = pa.table(
        {
            "pack_id": pa.array(pack_ids, type=pa.string()),
            "split": pa.array(splits, type=pa.string()),
            "bucket_size": pa.array(bucket_sizes, type=pa.int32()),
            "input_ids": _numpy_list_to_large_list(arr_input_ids, pa.int32()),
            "labels": _numpy_list_to_large_list(arr_labels, pa.int32()),
            "loss_mask": _numpy_list_to_large_list(arr_loss_mask, pa.int8()),
            "segment_ids": _numpy_list_to_large_list(arr_segment_ids, pa.int32()),
            "position_ids": _numpy_list_to_large_list(arr_position_ids, pa.int32()),
            "total_real_tokens": pa.array(real_tokens_col, type=pa.int32()),
            "active_tokens": pa.array(active_tokens_col, type=pa.int32()),
            "num_docs": pa.array(num_docs_col, type=pa.int32()),
            "doc_ids": pa.array(doc_ids_col, type=pa.list_(pa.string())),
        },
        schema=PACKED_ARROW_SCHEMA,
    )
    return table, overflows


def _write_split_shards(
    bins: list[PackBin[_DocMeta]],
    shard_files: list[Path],
    out_dir: Path,
    split: Literal["train", "val"],
    pad_token_id: int,
    length_buckets: list[int],
    shard_max_rows: int,
) -> tuple[int, dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard-*.parquet"):
        old.unlink()

    sorted_buckets = sorted(length_buckets)
    per_bucket_counts = {str(b): 0 for b in sorted_buckets}
    per_bucket_real_tokens = {str(b): 0 for b in sorted_buckets}
    overflows = 0
    total_real = 0
    total_container = 0
    total_active = 0
    total_docs = 0

    if not bins:
        empty = pa.table({c.name: [] for c in PACKED_ARROW_SCHEMA}, schema=PACKED_ARROW_SCHEMA)
        write_parquet_atomic(empty, out_dir / "shard-00000.parquet")
        return 1, summarize_pack_metrics(
            split,
            sorted_buckets,
            num_packs=0,
            num_docs=0,
            total_real_tokens=0,
            total_container_tokens=0,
            total_active_tokens=0,
            per_bucket_counts=per_bucket_counts,
            per_bucket_real_tokens=per_bucket_real_tokens,
            overflows=0,
        )

    num_shards = 0
    for out_idx, start in enumerate(range(0, len(bins), shard_max_rows)):
        chunk_bins = bins[start : start + shard_max_rows]
        table, chunk_overflows = _pack_chunk_to_table(
            chunk_bins, start, shard_files, split, pad_token_id
        )
        overflows += chunk_overflows
        for b in chunk_bins:
            key = str(b.bucket_size)
            per_bucket_counts[key] += 1
            per_bucket_real_tokens[key] += b.used_tokens
            total_real += b.used_tokens
            total_container += b.bucket_size
            total_active += b.used_active
            total_docs += len(b.docs)

        write_parquet_atomic(table, out_dir / f"shard-{out_idx:05d}.parquet")
        num_shards += 1
        print(f"[pack:{split}] wrote shard-{out_idx:05d}.parquet ({len(chunk_bins)} packs)", flush=True)

    return num_shards, summarize_pack_metrics(
        split,
        sorted_buckets,
        num_packs=len(bins),
        num_docs=total_docs,
        total_real_tokens=total_real,
        total_container_tokens=total_container,
        total_active_tokens=total_active,
        per_bucket_counts=per_bucket_counts,
        per_bucket_real_tokens=per_bucket_real_tokens,
        overflows=overflows,
    )


def _domain_token_summary(metas: list[_DocMeta]) -> dict[str, dict[str, Any]]:
    by_dom: dict[str, list[_DocMeta]] = {}
    total_toks = sum(m.total_tokens for m in metas) or 1
    for m in metas:
        by_dom.setdefault(m.domain, []).append(m)
    out: dict[str, dict[str, Any]] = {}
    for dom, items in sorted(by_dom.items()):
        toks = sum(m.total_tokens for m in items)
        out[dom] = {
            "docs": len(items),
            "total_tokens": toks,
            "active_tokens": sum(m.active_tokens for m in items),
            "token_share_pct": round(100.0 * toks / total_toks, 2),
        }
    return out


def _downsample_domain(items: list[_DocMeta], target_toks: int, seed: int) -> list[_DocMeta]:
    by_src: dict[str, list[_DocMeta]] = {}
    for m in items:
        by_src.setdefault(m.source, []).append(m)
    for src_items in by_src.values():
        src_items.sort(
            key=lambda m: xxhash.xxh3_64_intdigest(f"{seed}:sub:{m.trajectory_id}".encode("utf-8"))
        )
    src_names = sorted(by_src.keys())
    cursors = {s: 0 for s in src_names}
    picked: list[_DocMeta] = []
    picked_toks = 0
    while picked_toks < target_toks:
        progressed = False
        for s in src_names:
            idx = cursors[s]
            if idx >= len(by_src[s]):
                continue
            doc = by_src[s][idx]
            cursors[s] = idx + 1
            picked.append(doc)
            picked_toks += doc.total_tokens
            progressed = True
            if picked_toks >= target_toks:
                break
        if not progressed:
            break
    return picked


def _upsample_domain(items: list[_DocMeta], target_toks: int, max_rep: int, seed: int) -> list[_DocMeta]:
    ordered = sorted(
        items,
        key=lambda m: xxhash.xxh3_64_intdigest(f"{seed}:up:{m.trajectory_id}".encode("utf-8")),
    )
    picked = list(ordered)
    picked_toks = sum(m.total_tokens for m in ordered)
    rep = 1
    while picked_toks < target_toks and rep < max_rep:
        rep += 1
        for doc in ordered:
            if picked_toks >= target_toks:
                break
            picked.append(
                _DocMeta(
                    shard_idx=doc.shard_idx,
                    row_idx=doc.row_idx,
                    trajectory_id=f"{doc.trajectory_id}#r{rep}",
                    source=doc.source,
                    domain=doc.domain,
                    group_key=doc.group_key,
                    total_tokens=doc.total_tokens,
                    active_tokens=doc.active_tokens,
                )
            )
            picked_toks += doc.total_tokens
    return picked


def _rebalance_train_meta(
    train_meta: list[_DocMeta],
    target_train_tokens: int | None,
    domain_target_ratios: dict[str, float],
    domain_max_repeat: dict[str, int],
    seed: int,
) -> list[_DocMeta]:
    """Deterministically downsample oversized domains (source-stratified) and upsample scarce domains."""
    if not target_train_tokens or not domain_target_ratios:
        return train_meta

    ratio_sum = sum(v for v in domain_target_ratios.values() if v > 0)
    if ratio_sum <= 0:
        return train_meta

    by_dom: dict[str, list[_DocMeta]] = {}
    for m in train_meta:
        by_dom.setdefault(m.domain, []).append(m)

    rebalanced: list[_DocMeta] = []
    for dom, items in sorted(by_dom.items()):
        ratio = domain_target_ratios.get(dom, 0.0)
        if ratio <= 0:
            rebalanced.extend(items)
            continue
        target_toks = int(target_train_tokens * (ratio / ratio_sum))
        cur_toks = sum(m.total_tokens for m in items)
        if cur_toks > target_toks:
            rebalanced.extend(_downsample_domain(items, target_toks, seed))
        else:
            max_rep = max(1, int(domain_max_repeat.get(dom, 1)))
            rebalanced.extend(_upsample_domain(items, target_toks, max_rep, seed))
    return rebalanced


def _load_shard_metadata(shard_files: list[Path]) -> list[_DocMeta]:
    cols = ["trajectory_id", "source", "domain", "repo", "instance_id", "total_tokens", "active_tokens"]
    metas: list[_DocMeta] = []
    for si, shard_path in enumerate(shard_files):
        tbl = pq.read_table(shard_path, columns=cols)
        tids = tbl["trajectory_id"].to_pylist()
        srcs = tbl["source"].to_pylist()
        doms = tbl["domain"].to_pylist()
        repos = tbl["repo"].to_pylist()
        iids = tbl["instance_id"].to_pylist()
        tots = tbl["total_tokens"].to_pylist()
        acts = tbl["active_tokens"].to_pylist()
        for ri in range(len(tids)):
            metas.append(
                _DocMeta(
                    shard_idx=si,
                    row_idx=ri,
                    trajectory_id=tids[ri],
                    source=str(srcs[ri]),
                    domain=str(doms[ri]),
                    group_key=str(repos[ri] or iids[ri] or tids[ri]),
                    total_tokens=int(tots[ri]),
                    active_tokens=int(acts[ri]),
                )
            )
    return metas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Low-memory streaming Cross-Bucket BFD packer.")
    parser.add_argument("--config", type=Path, default=Path("configs/data_pipeline.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft/processed"))
    parser.add_argument("--shard-max-rows", type=int, default=500)
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    cfg = PipelineConfig.from_yaml(args.config)
    base = args.output_dir
    tok_dir = base / "tokenized"
    shard_files = sorted(tok_dir.glob("shard-*.parquet"))
    tok_stats = json.loads((tok_dir / "_SUCCESS.json").read_text(encoding="utf-8"))
    pad_token_id = int(tok_stats.get("pad_token_id", 0))

    metas = _load_shard_metadata(shard_files)
    print(f"[pack] loaded metadata for {len(metas)} docs across {len(shard_files)} shards", flush=True)

    train_meta_raw, val_meta = _split_meta(metas, cfg.packing.val_fraction, cfg.packing.seed)
    train_domains_before = _domain_token_summary(train_meta_raw)
    train_meta = _rebalance_train_meta(
        train_meta_raw,
        cfg.packing.target_train_tokens,
        cfg.packing.domain_target_ratios,
        cfg.packing.domain_max_repeat,
        cfg.packing.seed,
    )
    train_domains_after = _domain_token_summary(train_meta)
    val_domains = _domain_token_summary(val_meta)
    print(f"[pack] train domains before rebalance: {json.dumps(train_domains_before)}", flush=True)
    print(f"[pack] train domains after rebalance:  {json.dumps(train_domains_after)}", flush=True)

    train_bins = _assign_bins(
        train_meta,
        cfg.packing.length_buckets,
        cfg.packing.active_cap_ratio,
        cfg.packing.active_cap_align,
        cfg.packing.curriculum,
    )
    val_bins = _assign_bins(
        val_meta,
        cfg.packing.length_buckets,
        cfg.packing.active_cap_ratio,
        cfg.packing.active_cap_align,
        cfg.packing.curriculum,
    )
    print(f"[pack] assigned train={len(train_bins)} packs, val={len(val_bins)} packs", flush=True)

    train_shards, train_metrics = _write_split_shards(
        train_bins, shard_files, base / "packed" / "train", "train",
        pad_token_id, cfg.packing.length_buckets, shard_max_rows=args.shard_max_rows,
    )
    val_shards, val_metrics = _write_split_shards(
        val_bins, shard_files, base / "packed" / "val", "val",
        pad_token_id, cfg.packing.length_buckets, shard_max_rows=args.shard_max_rows,
    )

    pack_stats = {
        "train_input_docs_raw": len(train_meta_raw),
        "train_input_docs": len(train_meta),
        "val_input_docs": len(val_meta),
        "train_shards": train_shards,
        "val_shards": val_shards,
        "train_domains_before": train_domains_before,
        "train_domains_after": train_domains_after,
        "val_domains": val_domains,
        "train": train_metrics,
        "val": val_metrics,
    }
    write_json_atomic(pack_stats, base / "packed" / "_SUCCESS.json")

    manifest_path = base / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    stages = manifest.setdefault("stages", {})
    clean_success = base / "clean" / "_SUCCESS.json"
    if clean_success.exists() and "clean" not in stages:
        stages["clean"] = {
            "status": "executed",
            "stats": json.loads(clean_success.read_text(encoding="utf-8")),
        }
    stages.setdefault("tokenize", {"status": "executed", "stats": tok_stats})
    stages["pack"] = {"status": "executed", "stats": pack_stats}
    write_json_atomic(manifest, manifest_path)

    print(json.dumps(pack_stats, indent=2, sort_keys=True), flush=True)
    print(f"[pack] finished in {time.monotonic() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
