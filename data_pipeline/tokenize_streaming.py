"""Low-memory shard-by-shard batched tokenizer for MiMo ChatML trajectories."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from data_pipeline.schema import (
    TOKENIZED_ARROW_SCHEMA,
    Message,
    PipelineConfig,
    write_json_atomic,
    write_parquet_atomic,
)
from data_pipeline.tokenize_mask import (
    HFTokenizerAdapter,
    _format_message_body,
    assemble_chatml_turns,
    classify_tokenized_drop,
    resolve_token_limits,
)

_COUNT_KEYS = (
    "input_count",
    "output_count",
    "dropped_over_max_length",
    "dropped_zero_active_tokens",
    "dropped_over_active_cap",
    "total_tokens",
    "active_tokens",
)


def _tokenize_shard(
    clean_shard: Path,
    adapter: HFTokenizerAdapter,
    header_cache: dict[str, list[int]],
    end_ids: list[int],
    max_length: int,
    max_active_cap: int,
) -> tuple[pa.Table, dict[str, int]]:
    rows = pq.read_table(clean_shard).to_pylist()
    roles_per_row: list[list[str]] = []
    all_bodies: list[str] = []
    body_indices: list[list[int]] = []

    for row in rows:
        raw_msgs = json.loads(row["messages_json"])
        row_roles: list[str] = []
        row_idx_map: list[int] = []
        for m_dict in raw_msgs:
            msg = Message.model_validate(m_dict)
            body = _format_message_body(msg)
            row_roles.append(msg.role)
            if body:
                row_idx_map.append(len(all_bodies))
                all_bodies.append(body)
            else:
                row_idx_map.append(-1)
        roles_per_row.append(row_roles)
        body_indices.append(row_idx_map)

    encoded_bodies = adapter.encode_batch(all_bodies, add_special_tokens=False)

    out_tid: list[str] = []
    out_src: list[str] = []
    out_dom: list[str] = []
    out_repo: list[str | None] = []
    out_iid: list[str | None] = []
    out_ids: list[list[int]] = []
    out_mask: list[list[int]] = []
    out_tot: list[int] = []
    out_act: list[int] = []

    stats = {k: 0 for k in _COUNT_KEYS}
    stats["input_count"] = len(rows)

    for row, roles, bidxs in zip(rows, roles_per_row, body_indices):
        turns = (
            (role, header_cache[role], encoded_bodies[bidx] if bidx >= 0 else [])
            for role, bidx in zip(roles, bidxs)
        )
        input_ids, loss_mask = assemble_chatml_turns(turns, end_ids)
        total_tokens = len(input_ids)
        active_tokens = sum(loss_mask)

        reason = classify_tokenized_drop(total_tokens, active_tokens, max_length, max_active_cap)
        if reason is not None:
            stats[reason] += 1
            continue

        out_tid.append(row["trajectory_id"])
        out_src.append(row["source"])
        out_dom.append(row["domain"])
        out_repo.append(row["repo"])
        out_iid.append(row["instance_id"])
        out_ids.append(input_ids)
        out_mask.append(loss_mask)
        out_tot.append(total_tokens)
        out_act.append(active_tokens)

        stats["output_count"] += 1
        stats["total_tokens"] += total_tokens
        stats["active_tokens"] += active_tokens

    out_table = pa.table(
        {
            "trajectory_id": pa.array(out_tid, type=pa.string()),
            "source": pa.array(out_src, type=pa.string()),
            "domain": pa.array(out_dom, type=pa.string()),
            "repo": pa.array(out_repo, type=pa.string()),
            "instance_id": pa.array(out_iid, type=pa.string()),
            "input_ids": pa.array(out_ids, type=pa.large_list(pa.int32())),
            "loss_mask": pa.array(out_mask, type=pa.large_list(pa.int8())),
            "total_tokens": pa.array(out_tot, type=pa.int32()),
            "active_tokens": pa.array(out_act, type=pa.int32()),
        },
        schema=TOKENIZED_ARROW_SCHEMA,
    )
    return out_table, stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Low-memory shard-by-shard ChatML tokenizer.")
    parser.add_argument("--config", type=Path, default=Path("configs/data_pipeline.yaml"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/sft/processed"))
    args = parser.parse_args(argv)

    t0 = time.monotonic()
    cfg = PipelineConfig.from_yaml(args.config)
    clean_dir = args.output_dir / "clean"
    tok_dir = args.output_dir / "tokenized"
    tok_dir.mkdir(parents=True, exist_ok=True)

    for old in tok_dir.glob("shard-*.parquet"):
        old.unlink()
    success_file = tok_dir / "_SUCCESS.json"
    if success_file.exists():
        success_file.unlink()

    clean_shards = sorted(clean_dir.glob("shard-*.parquet"))
    adapter = HFTokenizerAdapter(cfg.tokenization.model_id)
    header_cache = {
        role: adapter.encode(f"<|im_start|>{role}\n", add_special_tokens=False)
        for role in ("system", "user", "assistant", "tool")
    }
    end_ids = adapter.encode("<|im_end|>", add_special_tokens=False)
    max_length, max_active_cap = resolve_token_limits(cfg.tokenization, cfg.packing.length_buckets)

    agg: dict[str, Any] = {
        **{k: 0 for k in _COUNT_KEYS},
        "max_length": max_length,
        "max_active_cap": max_active_cap,
        "pad_token_id": adapter.pad_token_id,
        "num_shards": len(clean_shards),
    }

    for idx, cshard in enumerate(clean_shards):
        out_table, s = _tokenize_shard(cshard, adapter, header_cache, end_ids, max_length, max_active_cap)
        write_parquet_atomic(out_table, tok_dir / f"shard-{idx:05d}.parquet")
        for k in _COUNT_KEYS:
            agg[k] += s[k]
        if (idx + 1) % 5 == 0 or idx + 1 == len(clean_shards):
            elapsed = time.monotonic() - t0
            print(
                f"[tokenize_streaming] shard {idx + 1}/{len(clean_shards)} "
                f"kept={agg['output_count']}/{agg['input_count']} "
                f"tokens={agg['total_tokens']/1e6:.1f}M elapsed={elapsed:.1f}s",
                flush=True,
            )

    agg["active_token_ratio"] = agg["active_tokens"] / agg["total_tokens"] if agg["total_tokens"] else 0.0
    write_json_atomic(agg, success_file)
    print(json.dumps(agg, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
