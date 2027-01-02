"""Idempotent 5-stage sharded CLI orchestrator for the SFT data pipeline."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, TypeVar

import pyarrow as pa

from data_pipeline.clean import clean_corpus, load_benchmark_reference
from data_pipeline.ingest import ingest_all
from data_pipeline.pack import pack_cross_bucket_bfd, split_train_val
from data_pipeline.schema import (
    CanonicalTrajectory,
    PipelineConfig,
    TokenizedTrajectory,
    canonical_to_table,
    packed_to_table,
    table_to_canonical,
    table_to_tokenized,
    tokenized_to_table,
)
from data_pipeline.storage import ShardStore, build_shard_store, write_sharded_tables
from data_pipeline.tokenize_mask import (
    HFTokenizerAdapter,
    TokenizerAdapter,
    tokenize_corpus,
)
from data_pipeline.verify import EscalationJudge, TrajectoryVerifier, verify_corpus

ALL_STAGES = ("ingest", "clean", "verify", "tokenize", "pack")
T = TypeVar("T")


def _load_stage_shards(
    store: ShardStore, prefix: str, from_table: Callable[[pa.Table], list[T]]
) -> list[T]:
    marker = f"{prefix}/_SUCCESS.json"
    if not store.exists(marker):
        raise FileNotFoundError(f"Missing stage commit marker: {store.uri_for(marker)}")
    out: list[T] = []
    for table in store.iter_shards(prefix):
        out.extend(from_table(table))
    return out


def _load_raw_trajectories(config: PipelineConfig, store: ShardStore) -> list[CanonicalTrajectory]:
    trajs: list[CanonicalTrajectory] = []
    for spec in config.sources:
        trajs.extend(_load_stage_shards(store, f"raw/{spec.name}", table_to_canonical))
    return trajs


def _resolve_decontam_cache_dir(store: ShardStore) -> Path:
    if store.root_uri.startswith("gs://"):
        return Path(".cache/decontam")
    return Path(store.root_uri) / "cache"


def _run_clean_stage(
    config: PipelineConfig,
    store: ShardStore,
    raw_trajs: list[CanonicalTrajectory] | None,
    *,
    force: bool,
) -> tuple[list[CanonicalTrajectory] | None, dict[str, Any]]:
    marker = "clean/_SUCCESS.json"
    if store.exists(marker) and not force:
        return None, {"status": "skipped", "stats": store.read_json(marker)}

    if raw_trajs is None:
        raw_trajs = _load_raw_trajectories(config, store)
    bench_index = (
        load_benchmark_reference(
            config.decontamination,
            cache_dir=_resolve_decontam_cache_dir(store),
            ngram_size=config.cleaning.decontam_ngram_size,
        )
        if config.decontamination
        else None
    )
    clean_trajs, stats = clean_corpus(raw_trajs, config.cleaning, bench_index)
    stats["num_shards"] = write_sharded_tables(
        store, "clean", clean_trajs, canonical_to_table, config.storage.shard_max_rows
    )
    store.write_json(marker, stats)
    return clean_trajs, {"status": "executed", "stats": stats}


def _run_verify_stage(
    config: PipelineConfig,
    store: ShardStore,
    clean_trajs: list[CanonicalTrajectory] | None,
    *,
    force: bool,
    verifier: TrajectoryVerifier | None,
    escalation_judge: EscalationJudge | None,
) -> tuple[list[CanonicalTrajectory] | None, dict[str, Any]]:
    if not config.verification.enabled:
        return None, {"status": "disabled", "stats": {"enabled": False}}
    marker = "verify/accepted/_SUCCESS.json"
    if store.exists(marker) and not force:
        return None, {"status": "skipped", "stats": store.read_json(marker)}

    if clean_trajs is None:
        clean_trajs = _load_stage_shards(store, "clean", table_to_canonical)
    verified_trajs, stats = verify_corpus(
        clean_trajs,
        config.verification,
        store,
        verifier=verifier,
        escalation_judge=escalation_judge,
        shard_max_rows=config.storage.shard_max_rows,
    )
    store.write_json(marker, stats)
    return verified_trajs, {"status": "executed", "stats": stats}


def _run_tokenize_stage(
    config: PipelineConfig,
    store: ShardStore,
    clean_trajs: list[CanonicalTrajectory] | None,
    verified_trajs: list[CanonicalTrajectory] | None,
    tokenizer: TokenizerAdapter | None,
    *,
    force: bool,
) -> tuple[list[TokenizedTrajectory] | None, dict[str, Any], TokenizerAdapter | None]:
    marker = "tokenized/_SUCCESS.json"
    if store.exists(marker) and not force:
        return None, {"status": "skipped", "stats": store.read_json(marker)}, tokenizer

    if config.verification.enabled:
        source_trajs = (
            verified_trajs
            if verified_trajs is not None
            else _load_stage_shards(store, "verify/accepted", table_to_canonical)
        )
    else:
        source_trajs = (
            clean_trajs
            if clean_trajs is not None
            else _load_stage_shards(store, "clean", table_to_canonical)
        )

    if tokenizer is None:
        tokenizer = HFTokenizerAdapter(config.tokenization.model_id)
    tok_trajs, stats = tokenize_corpus(
        source_trajs,
        tokenizer,
        config.tokenization,
        length_buckets=config.packing.length_buckets,
    )
    stats["pad_token_id"] = tokenizer.pad_token_id
    stats["num_shards"] = write_sharded_tables(
        store, "tokenized", tok_trajs, tokenized_to_table, config.storage.shard_max_rows
    )
    store.write_json(marker, stats)
    return tok_trajs, {"status": "executed", "stats": stats}, tokenizer


def _run_pack_stage(
    config: PipelineConfig,
    store: ShardStore,
    tok_trajs: list[TokenizedTrajectory] | None,
    tok_stats_cached: dict[str, Any] | None,
    tokenizer: TokenizerAdapter | None,
    *,
    force: bool,
) -> dict[str, Any]:
    marker = "packed/_SUCCESS.json"
    if store.exists(marker) and not force:
        return {"status": "skipped", "stats": store.read_json(marker)}

    if tok_trajs is None:
        tok_trajs = _load_stage_shards(store, "tokenized", table_to_tokenized)
    if tok_stats_cached is None and store.exists("tokenized/_SUCCESS.json"):
        tok_stats_cached = store.read_json("tokenized/_SUCCESS.json")

    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer is not None
        else int((tok_stats_cached or {}).get("pad_token_id", 0))
    )
    train_trajs, val_trajs = split_train_val(
        tok_trajs, val_fraction=config.packing.val_fraction, seed=config.packing.seed
    )
    train_packs, train_metrics = pack_cross_bucket_bfd(
        train_trajs,
        split="train",
        length_buckets=config.packing.length_buckets,
        active_cap_ratio=config.packing.active_cap_ratio,
        active_cap_align=config.packing.active_cap_align,
        pad_token_id=pad_token_id,
        curriculum=config.packing.curriculum,
    )
    val_packs, val_metrics = pack_cross_bucket_bfd(
        val_trajs,
        split="val",
        length_buckets=config.packing.length_buckets,
        active_cap_ratio=config.packing.active_cap_ratio,
        active_cap_align=config.packing.active_cap_align,
        pad_token_id=pad_token_id,
        curriculum=config.packing.curriculum,
    )
    shard_max_rows = config.storage.shard_max_rows
    stats = {
        "train_input_docs": len(train_trajs),
        "val_input_docs": len(val_trajs),
        "train_shards": write_sharded_tables(store, "packed/train", train_packs, packed_to_table, shard_max_rows),
        "val_shards": write_sharded_tables(store, "packed/val", val_packs, packed_to_table, shard_max_rows),
        "train": train_metrics,
        "val": val_metrics,
    }
    store.write_json(marker, stats)
    return {"status": "executed", "stats": stats}


def run_pipeline(
    config: PipelineConfig,
    output_dir: str | Path | None = None,
    *,
    store: ShardStore | None = None,
    stages: list[str] | None = None,
    max_samples_override: int | None = None,
    force: bool = False,
    tokenizer: TokenizerAdapter | None = None,
    verifier: TrajectoryVerifier | None = None,
    escalation_judge: EscalationJudge | None = None,
) -> dict[str, Any]:
    """Run selected pipeline stages idempotently over ShardStore and write manifest.json."""
    active_store = (
        store
        if store is not None
        else build_shard_store(config.storage, output_dir_override=output_dir)
    )
    selected = list(stages) if stages is not None else list(ALL_STAGES)
    unknown = [s for s in selected if s not in ALL_STAGES]
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}. Valid stages: {list(ALL_STAGES)}")

    manifest_stages: dict[str, Any] = {}
    raw_trajs: list[CanonicalTrajectory] | None = None
    clean_trajs: list[CanonicalTrajectory] | None = None
    verified_trajs: list[CanonicalTrajectory] | None = None
    tok_trajs: list[TokenizedTrajectory] | None = None
    tok_stats_cached: dict[str, Any] | None = None

    if "ingest" in selected:
        raw_trajs, ingest_stats = ingest_all(
            config.sources,
            active_store,
            force=force,
            max_samples_override=max_samples_override,
            shard_max_rows=config.storage.shard_max_rows,
            shard_max_bytes=config.storage.shard_max_bytes,
        )
        all_cached = all(s.get("cached", False) for s in ingest_stats["sources"].values())
        manifest_stages["ingest"] = {
            "status": "skipped" if all_cached and not force else "executed",
            "stats": ingest_stats,
        }

    if "clean" in selected:
        clean_trajs, manifest_stages["clean"] = _run_clean_stage(
            config, active_store, raw_trajs, force=force
        )
        raw_trajs = None

    if "verify" in selected:
        verified_trajs, manifest_stages["verify"] = _run_verify_stage(
            config,
            active_store,
            clean_trajs,
            force=force,
            verifier=verifier,
            escalation_judge=escalation_judge,
        )

    if "tokenize" in selected:
        tok_trajs, manifest_stages["tokenize"], tokenizer = _run_tokenize_stage(
            config, active_store, clean_trajs, verified_trajs, tokenizer, force=force
        )
        tok_stats_cached = manifest_stages["tokenize"]["stats"]
        clean_trajs = None
        verified_trajs = None

    if "pack" in selected:
        manifest_stages["pack"] = _run_pack_stage(
            config, active_store, tok_trajs, tok_stats_cached, tokenizer, force=force
        )

    manifest: dict[str, Any] = {
        "model_id": config.model_id,
        "output_uri": active_store.root_uri,
        "stages_requested": selected,
        "stages": manifest_stages,
    }
    active_store.write_json("manifest.json", manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the MiMo-V2.6-Distill SFT data pipeline.")
    parser.add_argument("--config", type=Path, required=True, help="Path to data_pipeline.yaml")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional local path or gs:// URI overriding storage.uri from config",
    )
    parser.add_argument(
        "--stages",
        type=str,
        default=None,
        help="Comma-separated stages to run (default: ingest,clean,verify,tokenize,pack)",
    )
    parser.add_argument(
        "--max-samples-override",
        type=int,
        default=None,
        help="Override max_samples for all sources",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recompute stages even if cached artifacts exist",
    )
    args = parser.parse_args(argv)

    config = PipelineConfig.from_yaml(args.config)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()] if args.stages else None
    manifest = run_pipeline(
        config,
        output_dir=args.output_dir,
        stages=stages,
        max_samples_override=args.max_samples_override,
        force=args.force,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
