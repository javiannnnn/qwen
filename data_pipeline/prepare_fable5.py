"""Convert greghavens/fable-5-coding-and-debugging-traces into canonical Parquet shards.

Collapses cumulative prefix rows to the final assistant turn (assistant_step == assistant_steps),
keeps split == "train" with non-empty reasoning_content, drops VMware/seed-authoring noise,
and splits into:
  - swe: coding, debugging, project-integration, error-recovery, refactoring, security
  - replay: tool-calling and instruction-following trajectories
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

from data_pipeline.ingest import _parse_openai_messages
from data_pipeline.schema import (
    CanonicalTrajectory,
    canonical_to_table,
    compute_content_hash,
    write_json_atomic,
    write_parquet_atomic,
)

REPO_ID = "greghavens/fable-5-coding-and-debugging-traces"

_DROP_TOKENS = (
    "vmware",
    "vcf",
    "vcfa",
    "vsphere",
    "nsx",
    "sddc",
    "aria",
    "seed-authoring",
    "seed_authoring",
)

_REPLAY_TOKENS = (
    "tool-selection",
    "parallel-mixed",
    "parallel-same",
    "dependency-planning",
    "multiple-functions",
    "missing-function",
    "multi-turn-state",
    "relevance-abstention",
    "missing-parameter",
    "long-context-composite",
    "persistent-memory",
    "format-sensitivity",
    "instruction",
    "constraint",
    "abstention",
    "clarif",
    "memory",
)

_SWE_TOKENS = (
    "build",
    "debug",
    "project",
    "feature",
    "refactor",
    "perf",
    "error-recovery",
    "incident",
    "migration",
    "security",
    "warnfix",
    "full-distill",
    "brownfield",
    "flaky",
    "test",
    "fix",
    "cli",
    "web",
    "http",
    "async",
    "concurren",
    "parse",
    "codec",
    "state",
    "config",
    "report",
    "log",
    "lock",
    "fs",
    "lib",
    "doc",
    "game",
)


def classify_fable5_category(category: str | None) -> str:
    """Map a Fable 5 dataset category into 'swe', 'replay', 'drop', or 'other'."""
    c = (category or "").lower()
    if any(tok in c for tok in _DROP_TOKENS):
        return "drop"
    if any(tok in c for tok in _REPLAY_TOKENS):
        return "replay"
    if any(tok in c for tok in _SWE_TOKENS):
        return "swe"
    return "other"


def _write_shards(
    trajs: list[CanonicalTrajectory],
    out_dir: Path,
    shard_max_rows: int = 1000,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("shard-*.parquet"):
        old.unlink()
    if not trajs:
        write_parquet_atomic(canonical_to_table([]), out_dir / "shard-00000.parquet")
        return 1
    num_shards = 0
    for idx, start in enumerate(range(0, len(trajs), shard_max_rows)):
        write_parquet_atomic(
            canonical_to_table(trajs[start : start + shard_max_rows]),
            out_dir / f"shard-{idx:05d}.parquet",
        )
        num_shards += 1
    return num_shards


def convert_fable5(
    traces_path: Path,
    swe_out_dir: Path,
    replay_out_dir: Path,
    *,
    require_attested_swe: bool = False,
) -> dict[str, Any]:
    """Read traces.jsonl and write canonical SWE and Replay Parquet shards."""
    swe_trajs: list[CanonicalTrajectory] = []
    replay_trajs: list[CanonicalTrajectory] = []
    counts: Counter[str] = Counter()

    with traces_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            counts["seen_rows"] += 1
            if row.get("assistant_step") != row.get("assistant_steps"):
                counts["skipped_prefix_rows"] += 1
                continue
            if row.get("split") != "train":
                counts["skipped_non_train"] += 1
                continue

            cat = str(row.get("category") or "")
            bucket = classify_fable5_category(cat)
            if bucket not in ("swe", "replay"):
                counts[f"skipped_{bucket}"] += 1
                continue

            attested = bool(row.get("model_attested"))
            if bucket == "swe" and require_attested_swe and not attested:
                counts["skipped_swe_unattested"] += 1
                continue

            messages = _parse_openai_messages(row.get("messages"))
            if not messages:
                counts["skipped_malformed"] += 1
                continue

            has_reasoning = any(bool(m.reasoning_content) for m in messages if m.role == "assistant")
            if not has_reasoning:
                counts["skipped_no_reasoning"] += 1
                continue

            task_id = str(row.get("task") or row.get("source_trajectory_id") or "")
            source_name = "fable5_swe" if bucket == "swe" else "fable5_replay"
            content_hash = compute_content_hash(messages)
            traj = CanonicalTrajectory(
                trajectory_id=f"{source_name}:{task_id or content_hash[:12]}",
                source=source_name,
                domain=bucket,
                repo=f"fable5/{row.get('lang') or 'en'}",
                instance_id=task_id or None,
                messages=messages,
                resolved=True,
                content_hash=content_hash,
                metadata_json=json.dumps(
                    {
                        "category": cat,
                        "lang": row.get("lang"),
                        "teacher_model": row.get("teacher_model") or "",
                        "model_attested": attested,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                ),
            )
            if bucket == "swe":
                swe_trajs.append(traj)
                counts["kept_swe_attested" if attested else "kept_swe_unattested"] += 1
            else:
                replay_trajs.append(traj)
                counts["kept_replay_attested" if attested else "kept_replay_unattested"] += 1

    swe_shards = _write_shards(swe_trajs, swe_out_dir)
    replay_shards = _write_shards(replay_trajs, replay_out_dir)

    swe_stats = {
        "source": "fable5_swe",
        "kept": len(swe_trajs),
        "num_shards": swe_shards,
        "attested": counts["kept_swe_attested"],
        "unattested": counts["kept_swe_unattested"],
    }
    replay_stats = {
        "source": "fable5_replay",
        "kept": len(replay_trajs),
        "num_shards": replay_shards,
        "attested": counts["kept_replay_attested"],
        "unattested": counts["kept_replay_unattested"],
    }
    write_json_atomic(swe_stats, swe_out_dir / "_SUCCESS.json")
    write_json_atomic(replay_stats, replay_out_dir / "_SUCCESS.json")

    return {"counts": dict(counts), "swe": swe_stats, "replay": replay_stats}


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert Fable 5 traces.jsonl into canonical SFT Parquet shards.")
    parser.add_argument("--traces-path", default="", help="Optional local path to traces.jsonl (defaults to HF download).")
    parser.add_argument("--swe-out", default="data/sft/fable5_swe")
    parser.add_argument("--replay-out", default="data/sft/fable5_replay")
    parser.add_argument("--require-attested-swe", action="store_true")
    args = parser.parse_args()

    traces_path = (
        Path(args.traces_path)
        if args.traces_path
        else Path(hf_hub_download(REPO_ID, "traces.jsonl", repo_type="dataset"))
    )
    summary = convert_fable5(
        traces_path,
        Path(args.swe_out),
        Path(args.replay_out),
        require_attested_swe=args.require_attested_swe,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
