"""Regression tests for clean_imp bug fixes, shared helpers, and package boundaries."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pyarrow as pa

from data_pipeline.clean import _has_unmatched_tool_calls
from data_pipeline.generate_gcloud_sft import generate_trajectories
from data_pipeline.ingest import _adapt_local, _iter_source_rows
from data_pipeline.pack import assign_bfd_bins
from data_pipeline.pack_streaming import _DocMeta, _numpy_list_to_large_list, _split_meta
from data_pipeline.schema import (
    CanonicalTrajectory,
    Message,
    SourceSpec,
    canonical_to_table,
    compute_content_hash,
)
from data_pipeline.storage import LocalShardStore, write_sharded_tables
from rl import optimizer as rl_optimizer
from rl import schema as rl_schema
from sft import schema as sft_schema
from training import config as training_config
from training import optimizer as training_optimizer


def test_gcloud_sft_has_no_uninterpolated_placeholders() -> None:
    trajs = generate_trajectories(24, seed=2027)
    assert len(trajs) == 24
    placeholder_re = re.compile(r"\{(?:proj|repo|svc|bucket|zone|region|sa)\}")
    for traj in trajs:
        for msg in traj.messages:
            for field in (msg.content, msg.reasoning_content or ""):
                assert not placeholder_re.search(field), (
                    f"Uninterpolated placeholder in {traj.trajectory_id}: {field}"
                )


def test_write_sharded_tables_clears_stale_shards(tmp_path: Path) -> None:
    store = LocalShardStore(tmp_path)
    msgs = [Message(role="user", content="u"), Message(role="assistant", content="a")]
    trajs = [
        CanonicalTrajectory(
            trajectory_id=f"t{i}",
            source="s",
            domain="swe",
            messages=msgs,
            content_hash=compute_content_hash(msgs),
        )
        for i in range(5)
    ]

    n1 = write_sharded_tables(store, "clean", trajs, canonical_to_table, shard_max_rows=1)
    assert n1 == 5
    assert len(store.list_shards("clean")) == 5

    n2 = write_sharded_tables(store, "clean", trajs[:2], canonical_to_table, shard_max_rows=1)
    assert n2 == 2
    assert len(store.list_shards("clean")) == 2
    reloaded = sum(tbl.num_rows for tbl in store.iter_shards("clean"))
    assert reloaded == 2


def test_adapt_local_preserves_reasoning_and_reads_jsonl_dir(tmp_path: Path) -> None:
    row = {
        "id": "r1",
        "conversations": [
            {"from": "human", "value": "Fix bug"},
            {
                "from": "gpt",
                "value": "Done",
                "reasoning_content": "Checked root cause",
                "tool_calls": [{"id": "c1", "name": "bash", "arguments": {"cmd": "ls"}}],
            },
        ],
    }
    (tmp_path / "part0.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    spec = SourceSpec(name="local_dir", repo_or_path=str(tmp_path), adapter="local_jsonl")
    rows = list(_iter_source_rows(spec))
    assert len(rows) == 1
    traj = _adapt_local(rows[0], spec)
    assert traj is not None
    assert traj.messages[1].reasoning_content == "Checked root cause"
    assert len(traj.messages[1].tool_calls) == 1
    assert traj.messages[1].tool_calls[0].name == "bash"


def test_unmatched_tool_call_catches_orphan_tool_response() -> None:
    orphan = [
        Message(role="user", content="hello"),
        Message(role="tool", content="output", tool_call_id="orphan_1"),
        Message(role="assistant", content="done"),
    ]
    assert _has_unmatched_tool_calls(orphan) is True


def test_pack_streaming_single_group_split_and_arrow_packing() -> None:
    metas = [
        _DocMeta(
            shard_idx=0,
            row_idx=i,
            trajectory_id=f"doc-{i}",
            source="src",
            domain="swe",
            group_key="same_repo",
            total_tokens=100,
            active_tokens=20,
        )
        for i in range(10)
    ]
    train, val = _split_meta(metas, val_fraction=0.2, seed=42)
    assert len(train) == 8
    assert len(val) == 2

    bins = assign_bfd_bins(
        metas,
        total_tokens_fn=lambda m: m.total_tokens,
        active_tokens_fn=lambda m: m.active_tokens,
        item_id_fn=lambda m: m.trajectory_id,
        length_buckets=[256, 512],
        active_cap_ratio=0.5,
        active_cap_align=32,
    )
    assert sum(len(b.docs) for b in bins) == 10
    assert all(b.used_tokens <= b.bucket_size and b.used_active <= b.active_cap for b in bins)

    arr = _numpy_list_to_large_list(
        [np.array([1, 2, 3], dtype=np.int32), np.array([4, 5], dtype=np.int32)],
        pa.int32(),
    )
    assert arr.type == pa.large_list(pa.int32())
    assert arr.to_pylist() == [[1, 2, 3], [4, 5]]


def test_shared_training_package_boundaries() -> None:
    assert sft_schema.OptimizerConfig is training_config.OptimizerConfig
    assert rl_schema.OptimizerConfig is training_config.OptimizerConfig
    assert rl_optimizer.create_kahan_adamw is training_optimizer.create_kahan_adamw
    assert rl_optimizer.KahanAdamWState is training_optimizer.KahanAdamWState
