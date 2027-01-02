"""Tests for StreamingPackedDataset, config alignment, sharding, and benchmark_suite."""

from __future__ import annotations

import json
from pathlib import Path

import jax.numpy as jnp
import yaml

from data_pipeline.schema import packed_to_table, write_parquet_atomic
from perf.benchmark_suite import main as bench_main
from sft.dataloader import PackedParquetDataset, StreamingPackedDataset, open_packed_dataset
from sft.schema import SFTConfig
from sft.train_sft import _make_synthetic_packs
from training.sharding import apply_remat, build_device_mesh, make_batch_sharding, make_param_sharding


def test_streaming_packed_dataset_matches_in_memory_dataset(tmp_path: Path) -> None:
    packs = _make_synthetic_packs([64, 128], vocab_size=64, packs_per_bucket=3, seed=12)
    train_packs = [p for p in packs if p.split == "train"]
    val_packs = [p for p in packs if p.split == "val"]

    write_parquet_atomic(packed_to_table(train_packs[:3]), tmp_path / "train" / "shard-00000.parquet")
    write_parquet_atomic(packed_to_table(train_packs[3:]), tmp_path / "train" / "shard-00001.parquet")
    write_parquet_atomic(packed_to_table(val_packs), tmp_path / "val" / "shard-00000.parquet")

    mem_ds = PackedParquetDataset(tmp_path, curriculum="short_to_long", seed=42)
    stream_ds = open_packed_dataset(tmp_path, curriculum="short_to_long", seed=42)
    assert isinstance(stream_ds, StreamingPackedDataset)
    assert stream_ds.available_buckets("train") == mem_ds.available_buckets("train")
    assert stream_ds.num_packs("train") == mem_ds.num_packs("train")
    assert stream_ds.num_packs("val") == mem_ds.num_packs("val")

    for step in range(4):
        b_mem, mb_mem = mem_ds.sample_microbatches(step, 4, microbatch_size=2, grad_accum_steps=1)
        b_str, mb_str = stream_ds.sample_microbatches(step, 4, microbatch_size=2, grad_accum_steps=1)
        assert b_str == b_mem
        assert jnp.array_equal(mb_str[0].input_ids, mb_mem[0].input_ids)
        assert jnp.array_equal(mb_str[0].labels, mb_mem[0].labels)
        assert jnp.array_equal(mb_str[0].loss_mask, mb_mem[0].loss_mask)
        assert jnp.array_equal(mb_str[0].segment_ids, mb_mem[0].segment_ids)
        assert jnp.array_equal(mb_str[0].position_ids, mb_mem[0].position_ids)


def test_training_and_pipeline_configs_aligned_and_placeholder_free() -> None:
    train_raw = Path("configs/high_perf_training_config.yaml").read_text(encoding="utf-8")
    assert "gs://<bucket>" not in train_raw

    train_yaml = yaml.safe_load(train_raw)
    pipe_yaml = yaml.safe_load(Path("configs/data_pipeline.yaml").read_text(encoding="utf-8"))

    assert train_yaml["kernels_and_numerics"]["cce_active_cap_ratio"] == pipe_yaml["packing"]["active_cap_ratio"]
    assert 65536 in train_yaml["profiles"]["v6e_8_sft"]["buckets"]

    decontam_paths = {d["repo_or_path"] for d in pipe_yaml["decontamination"]}
    assert "data/eval/eval_locked.jsonl" in decontam_paths

    cfg = SFTConfig.from_yaml("configs/high_perf_training_config.yaml", profile="v6e_8_sft")
    assert cfg.active_cap_ratio == 0.75
    assert set(cfg.buckets.keys()) == {16384, 32768, 65536, 131072}


def test_sharding_helpers_and_cpu_benchmark_suite(tmp_path: Path) -> None:
    mesh = build_device_mesh(fsdp=4, cp=2, tp=1)
    assert mesh.axis_names == ("fsdp", "cp", "tp")
    params = {"w": jnp.zeros((16, 32)), "b": jnp.zeros((16,))}
    shardings = make_param_sharding(mesh, params)
    assert set(shardings.keys()) == {"w", "b"}
    assert make_batch_sharding(mesh).mesh == mesh

    remat_fn = apply_remat(lambda x: x * 2.0, "selective")
    assert float(remat_fn(jnp.asarray(3.0))) == 6.0

    out_json = tmp_path / "bench.json"
    rc = bench_main(["--scale", "cpu", "--trials", "1", "--out", str(out_json)])
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["status"] == "ok"


def test_yaml_env_expansion_and_preflight_model_key_coverage(tmp_path: Path, monkeypatch) -> None:
    from scripts.preflight_check import inspect_hf_model_dir
    from training.config import load_yaml_dict
    from training.hf_weights import export_jax_to_hf_safetensors
    from training.qwen3_5_model import Qwen35Config, Qwen35Model
    import jax

    monkeypatch.setenv("GCS_BUCKET", "gs://my-real-trc-bucket")
    loaded = load_yaml_dict("configs/high_perf_training_config.yaml")
    assert loaded["xla_flags"]["JAX_COMPILATION_CACHE_DIR"].startswith("gs://my-real-trc-bucket/")

    cfg = Qwen35Config(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        attn_q_heads=4,
        attn_kv_heads=2,
        attn_head_dim=4,
        gdn_k_heads=2,
        gdn_v_heads=4,
        gdn_head_dim=4,
    )
    model = Qwen35Model(cfg)
    params = model.init_params(jax.random.PRNGKey(0))
    model_dir = tmp_path / "hf_tiny"
    export_jax_to_hf_safetensors(params, cfg, model_dir)
    (model_dir / "config.json").write_text(
        json.dumps(
            {
                "text_config": {
                    "vocab_size": 64,
                    "hidden_size": 16,
                    "intermediate_size": 32,
                    "num_hidden_layers": 4,
                    "full_attention_interval": 4,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 4,
                    "linear_num_key_heads": 2,
                    "linear_num_value_heads": 4,
                    "linear_key_head_dim": 4,
                    "linear_conv_kernel_dim": 4,
                    "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000},
                }
            }
        ),
        encoding="utf-8",
    )
    res = inspect_hf_model_dir(model_dir)
    assert res["ok"] is True
    assert res["missing_text_keys"] == []
    assert res["rope_theta"] == 10_000_000.0
