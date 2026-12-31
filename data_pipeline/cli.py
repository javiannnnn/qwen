"""Idempotent 5-stage sharded CLI orchestrator for the SFT data pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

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
from data_pipeline.storage import ShardStore, build_shard_store
from data_pipeline.tokenize_mask import (
    HFTokenizerAdapter,
    TokenizerAdapter,
    tokenize_corpus,
)
from data_pipeline.verify import EscalationJudge, TrajectoryVerifier, verify_corpus

ALL_STAGES = ("ingest", "clean", "verify", "tokenize", "pack")


def _write_sharded_table_items(
    store: ShardStore,
    prefix: str,
    items: list[Any],
    to_table: Any,
    shard_max_rows: int,
) -> int:
    if not items:
        store.write_shard(prefix, 0, to_table([]))
        return 1
    num_shards = 0
    for shard_idx, start in enumerate(range(0, len(items), shard_max_rows)):
        chunk = items[start : start + shard_max_rows]
        store.write_shard(prefix, shard_idx, to_table(chunk))
        num_shards += 1
    return num_shards


def _load_canonical_shards(store: ShardStore, prefix: str) -> list[CanonicalTrajectory]:
    if not store.exists(f"{prefix}/_SUCCESS.json"):
        raise FileNotFoundError(f"Missing stage commit marker: {store.uri_for(f'{prefix}/_SUCCESS.json')}")
    out: list[CanonicalTrajectory] = []
    for table in store.iter_shards(prefix):
        out.extend(table_to_canonical(table))
    return out


def _load_tokenized_shards(store: ShardStore, prefix: str) -> list[TokenizedTrajectory]:
    if not store.exists(f"{prefix}/_SUCCESS.json"):
        raise FileNotFoundError(f"Missing stage commit marker: {store.uri_for(f'{prefix}/_SUCCESS.json')}")
    out: list[TokenizedTrajectory] = []
    for table in store.iter_shards(prefix):
        out.extend(table_to_tokenized(table))
    return out


def _load_raw_trajectories(config: PipelineConfig, store: ShardStore) -> list[CanonicalTrajectory]:
    trajs: list[CanonicalTrajectory] = []
    for spec in config.sources:
        trajs.extend(_load_canonical_shards(store, f"raw/{spec.name}"))
    return trajs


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
    shard_max_rows = config.storage.shard_max_rows
    shard_max_bytes = config.storage.shard_max_bytes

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
            shard_max_rows=shard_max_rows,
            shard_max_bytes=shard_max_bytes,
        )
        all_cached = all(s.get("cached", False) for s in ingest_stats["sources"].values())
        manifest_stages["ingest"] = {
            "status": "skipped" if all_cached and not force else "executed",
            "stats": ingest_stats,
        }

    if "clean" in selected:
        clean_success = "clean/_SUCCESS.json"
        if active_store.exists(clean_success) and not force:
            clean_stats = active_store.read_json(clean_success)
            manifest_stages["clean"] = {"status": "skipped", "stats": clean_stats}
        else:
            if raw_trajs is None:
                raw_trajs = _load_raw_trajectories(config, active_store)
            cache_dir = (
                Path(output_dir) / "cache"
                if output_dir is not None and not str(output_dir).startswith("gs://")
                else Path(".cache/decontam")
            )
            bench_index = (
                load_benchmark_reference(
                    config.decontamination,
                    cache_dir=cache_dir,
                    ngram_size=config.cleaning.decontam_ngram_size,
                )
                if config.decontamination
                else None
            )
            clean_trajs, clean_stats = clean_corpus(raw_trajs, config.cleaning, bench_index)
            num_shards = _write_sharded_table_items(
                active_store, "clean", clean_trajs, canonical_to_table, shard_max_rows
            )
            clean_stats["num_shards"] = num_shards
            active_store.write_json(clean_success, clean_stats)
            manifest_stages["clean"] = {"status": "executed", "stats": clean_stats}

    if "verify" in selected:
        verify_success = "verify/accepted/_SUCCESS.json"
        if not config.verification.enabled:
            manifest_stages["verify"] = {"status": "disabled", "stats": {"enabled": False}}
        elif active_store.exists(verify_success) and not force:
            verify_stats = active_store.read_json(verify_success)
            manifest_stages["verify"] = {"status": "skipped", "stats": verify_stats}
        else:
            if clean_trajs is None:
                clean_trajs = _load_canonical_shards(active_store, "clean")
            verified_trajs, verify_stats = verify_corpus(
                clean_trajs,
                config.verification,
                active_store,
                verifier=verifier,
                escalation_judge=escalation_judge,
                shard_max_rows=shard_max_rows,
            )
            active_store.write_json(verify_success, verify_stats)
            manifest_stages["verify"] = {"status": "executed", "stats": verify_stats}

    if "tokenize" in selected:
        tok_success = "tokenized/_SUCCESS.json"
        if active_store.exists(tok_success) and not force:
            tok_stats_cached = active_store.read_json(tok_success)
            manifest_stages["tokenize"] = {"status": "skipped", "stats": tok_stats_cached}
        else:
            source_trajs: list[CanonicalTrajectory]
            if config.verification.enabled:
                if verified_trajs is None:
                    verified_trajs = _load_canonical_shards(active_store, "verify/accepted")
                source_trajs = verified_trajs
            else:
                if clean_trajs is None:
                    clean_trajs = _load_canonical_shards(active_store, "clean")
                source_trajs = clean_trajs

            if tokenizer is None:
                tokenizer = HFTokenizerAdapter(config.tokenization.model_id)
            tok_trajs, tok_stats = tokenize_corpus(
                source_trajs,
                tokenizer,
                config.tokenization,
                length_buckets=config.packing.length_buckets,
            )
            tok_stats["pad_token_id"] = tokenizer.pad_token_id
            num_shards = _write_sharded_table_items(
                active_store, "tokenized", tok_trajs, tokenized_to_table, shard_max_rows
            )
            tok_stats["num_shards"] = num_shards
            tok_stats_cached = tok_stats
            active_store.write_json(tok_success, tok_stats)
            manifest_stages["tokenize"] = {"status": "executed", "stats": tok_stats}

    if "pack" in selected:
        pack_success = "packed/_SUCCESS.json"
        if active_store.exists(pack_success) and not force:
            pack_stats = active_store.read_json(pack_success)
            manifest_stages["pack"] = {"status": "skipped", "stats": pack_stats}
        else:
            if tok_trajs is None:
                tok_trajs = _load_tokenized_shards(active_store, "tokenized")
            if tok_stats_cached is None and active_store.exists("tokenized/_SUCCESS.json"):
                tok_stats_cached = active_store.read_json("tokenized/_SUCCESS.json")

            pad_token_id = (
                tokenizer.pad_token_id
                if tokenizer is not None
                else int((tok_stats_cached or {}).get("pad_token_id", 0))
            )

            train_trajs, val_trajs = split_train_val(
                tok_trajs,
                val_fraction=config.packing.val_fraction,
                seed=config.packing.seed,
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

            train_shards = _write_sharded_table_items(
                active_store, "packed/train", train_packs, packed_to_table, shard_max_rows
            )
            val_shards = _write_sharded_table_items(
                active_store, "packed/val", val_packs, packed_to_table, shard_max_rows
            )
            pack_stats = {
                "train_input_docs": len(train_trajs),
                "val_input_docs": len(val_trajs),
                "train_shards": train_shards,
                "val_shards": val_shards,
                "train": train_metrics,
                "val": val_metrics,
            }
            active_store.write_json(pack_success, pack_stats)
            manifest_stages["pack"] = {"status": "executed", "stats": pack_stats}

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
