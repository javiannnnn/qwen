"""Behavioral and numerical-parity tests for Stage A full-parameter SFT."""

from __future__ import annotations

import json
import random
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from data_pipeline.pack import active_cap_for_bucket
from data_pipeline.schema import PackedSequence, packed_to_table, write_parquet_atomic
from sft import (
    BucketCurriculumScheduler,
    PackedParquetDataset,
    SFTConfig,
    SFTTrainer,
    ToySegmentHybridModel,
    ac_cce_loss_and_entropy,
    run_canary_parity,
)
from sft.train_sft import main as sft_main


def _dense_fp32_masked_ce_and_entropy(
    hidden_states: jax.Array,
    lm_head_weight: jax.Array,
    labels: jax.Array,
    loss_mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Reference dense FP32 cross-entropy + entropy over all unmasked tokens."""
    h = hidden_states.reshape(-1, hidden_states.shape[-1]).astype(jnp.float32)
    w = lm_head_weight.astype(jnp.float32)
    y = labels.reshape(-1)
    mask = (loss_mask.reshape(-1) > 0).astype(jnp.float32)

    logits = h @ w  # [N, V]
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    probs = jnp.exp(log_probs)
    safe_y = jnp.where(mask > 0, y, 0)
    token_nll = -log_probs[jnp.arange(h.shape[0]), safe_y]
    token_entropy = -jnp.sum(probs * log_probs, axis=-1)

    denom = jnp.maximum(jnp.sum(mask), 1.0)
    return jnp.sum(token_nll * mask) / denom, jnp.sum(token_entropy * mask) / denom


def _make_packed_seq(
    pack_id: str,
    split: str,
    bucket_size: int,
    *,
    vocab_size: int = 256,
    seed: int = 0,
) -> PackedSequence:
    rng = random.Random(seed)
    half = bucket_size // 2
    doc1 = [rng.randrange(1, vocab_size) for _ in range(half)]
    doc2 = [rng.randrange(1, vocab_size) for _ in range(bucket_size - half)]
    input_ids = doc1 + doc2
    loss_mask = [1 if (i % 4 != 0) else 0 for i in range(bucket_size)]
    labels = [tok if m == 1 else -100 for tok, m in zip(input_ids, loss_mask)]
    segment_ids = [1] * half + [2] * (bucket_size - half)
    position_ids = list(range(half)) + list(range(bucket_size - half))
    return PackedSequence(
        pack_id=pack_id,
        split=split,  # type: ignore[arg-type]
        bucket_size=bucket_size,
        input_ids=input_ids,
        labels=labels,
        loss_mask=loss_mask,
        segment_ids=segment_ids,
        position_ids=position_ids,
        total_real_tokens=bucket_size,
        active_tokens=sum(loss_mask),
        num_docs=2,
        doc_ids=[f"{pack_id}_d1", f"{pack_id}_d2"],
    )


def test_sft_config_from_yaml_profiles() -> None:
    cfg_path = Path("configs/high_perf_training_config.yaml")

    v6e = SFTConfig.from_yaml(cfg_path, profile="v6e_8_sft")
    assert v6e.profile == "v6e_8_sft"
    assert v6e.optimizer.peak_lr == pytest.approx(7.0e-6)
    assert v6e.optimizer.moment_precision == "bf16_m_fp32_v"
    assert v6e.cce_token_chunk_size == 1024
    assert v6e.cce_vocab_chunk_size == 16384
    assert v6e.buckets[16384].ici_fsdp_parallelism == 8
    assert v6e.buckets[16384].ici_context_parallelism == 1
    assert v6e.buckets[16384].remat_policy == "selective"
    assert v6e.buckets[16384].active_cap == active_cap_for_bucket(16384, ratio=0.75)
    assert v6e.buckets[65536].ici_fsdp_parallelism == 2
    assert v6e.buckets[65536].ici_context_parallelism == 4
    assert v6e.buckets[65536].remat_policy == "full"
    assert v6e.buckets[131072].ici_context_parallelism == 8
    assert v6e.buckets[131072].remat_policy == "full"

    v5e = SFTConfig.from_yaml(cfg_path, profile="v5e_8_sft")
    assert v5e.profile == "v5e_8_sft"
    assert v5e.optimizer.peak_lr == pytest.approx(7.0e-6)
    assert v5e.optimizer.moment_precision == "int8_blockwise_mv"
    assert v5e.buckets[32768].ici_fsdp_parallelism == 2
    assert v5e.buckets[32768].ici_context_parallelism == 4
    assert v5e.buckets[32768].remat_policy == "full"
    assert v5e.buckets[65536].grad_accum_steps == 16

    v4 = SFTConfig.from_yaml(cfg_path, profile="v4_8_sft")
    assert v4.profile == "v4_8_sft"
    assert v4.optimizer.peak_lr == pytest.approx(7.0e-6)
    assert set(v4.buckets.keys()) == {16384, 32768, 65536, 131072}
    for b_size, entry in v4.buckets.items():
        assert entry.ici_fsdp_parallelism == 2
        assert entry.ici_context_parallelism == 2
        assert entry.ici_tensor_parallelism == 1
        assert entry.remat_policy == "full"
        assert entry.active_cap == active_cap_for_bucket(b_size, ratio=0.75)


def test_ac_cce_exact_loss_entropy_grad_parity_and_overflow() -> None:
    key = jax.random.PRNGKey(7)
    k1, k2, k3, k4 = jax.random.split(key, 4)

    batch, seq_len, d_model, vocab = 2, 23, 16, 73  # Non-divisible by chunks
    hidden = jax.random.normal(k1, (batch, seq_len, d_model), dtype=jnp.float32) * 0.5
    lm_head = jax.random.normal(k2, (d_model, vocab), dtype=jnp.float32) * 0.3

    raw_labels = jax.random.randint(k3, (batch, seq_len), 0, vocab)
    loss_mask = (jax.random.uniform(k4, (batch, seq_len)) > 0.55).astype(jnp.int32)
    # Force index 0 to be masked out with -100 to verify no aliasing with fill_value=-1
    loss_mask = loss_mask.at[0, 0].set(0)
    labels = jnp.where(loss_mask > 0, raw_labels, -100)

    active_total = int(jnp.sum(loss_mask > 0))
    assert active_total >= 5
    active_cap = active_total + 4  # Non-divisible by token_chunk_size=7

    ref_loss, ref_ent = _dense_fp32_masked_ce_and_entropy(
        hidden, lm_head, labels, loss_mask
    )

    def _ref_fn(h, w):
        l, _ = _dense_fp32_masked_ce_and_entropy(h, w, labels, loss_mask)
        return l

    def _cce_fn(h, w):
        l, aux = ac_cce_loss_and_entropy(
            h,
            w,
            labels,
            loss_mask,
            active_cap=active_cap,
            token_chunk_size=7,
            vocab_chunk_size=19,
        )
        return l, aux

    (cce_loss, aux), (grad_h_cce, grad_w_cce) = jax.value_and_grad(
        _cce_fn, argnums=(0, 1), has_aux=True
    )(hidden, lm_head)
    grad_h_ref, grad_w_ref = jax.grad(_ref_fn, argnums=(0, 1))(hidden, lm_head)

    assert float(cce_loss) == pytest.approx(float(ref_loss), abs=1e-5)
    assert float(aux["mean_entropy"]) == pytest.approx(float(ref_ent), abs=1e-5)
    assert int(aux["active_tokens"]) == active_total
    assert int(aux["overflow_tokens"]) == 0
    assert float(jnp.max(jnp.abs(grad_h_cce - grad_h_ref))) < 1e-5
    assert float(jnp.max(jnp.abs(grad_w_cce - grad_w_ref))) < 1e-5

    # Masked-out positions (loss_mask == 0) must not affect loss or receive gradient
    hidden_perturbed = hidden.at[0, 0].set(999.0)
    loss_perturbed, _ = ac_cce_loss_and_entropy(
        hidden_perturbed,
        lm_head,
        labels,
        loss_mask,
        active_cap=active_cap,
        token_chunk_size=7,
        vocab_chunk_size=19,
    )
    assert float(loss_perturbed) == pytest.approx(float(cce_loss), abs=1e-7)
    assert float(jnp.max(jnp.abs(grad_h_cce[0, 0]))) == 0.0

    # Overflow reporting when active tokens exceed active_cap
    tight_cap = active_total - 3
    _, overflow_aux = ac_cce_loss_and_entropy(
        hidden,
        lm_head,
        labels,
        loss_mask,
        active_cap=tight_cap,
        token_chunk_size=4,
        vocab_chunk_size=19,
    )
    assert int(overflow_aux["active_tokens"]) == tight_cap
    assert int(overflow_aux["overflow_tokens"]) == 3


def test_toy_segment_hybrid_model_document_isolation() -> None:
    model = ToySegmentHybridModel(vocab_size=64, hidden_size=16)
    params = model.init_params(jax.random.PRNGKey(11))

    doc1 = jnp.array([[3, 7, 11, 15, 19, 23]], dtype=jnp.int32)
    doc1_mutated = jnp.array([[41, 43, 47, 51, 53, 59]], dtype=jnp.int32)
    doc2 = jnp.array([[5, 9, 13, 17, 21, 25]], dtype=jnp.int32)

    seq_a = jnp.concatenate([doc1, doc2], axis=1)
    seq_b = jnp.concatenate([doc1_mutated, doc2], axis=1)
    seg_isolated = jnp.array([[1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2]], dtype=jnp.int32)
    pos_isolated = jnp.array([[0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5]], dtype=jnp.int32)

    h_a = model.forward_hidden(params, seq_a, seg_isolated, pos_isolated)
    h_b = model.forward_hidden(params, seq_b, seg_isolated, pos_isolated)

    doc2_hidden_diff = float(jnp.max(jnp.abs(h_a[:, 6:] - h_b[:, 6:])))
    assert doc2_hidden_diff == 0.0

    doc2_mask = jnp.array([[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]], dtype=jnp.int32)
    loss_a, _ = ac_cce_loss_and_entropy(
        h_a, model.lm_head_weight(params), seq_a, doc2_mask, active_cap=8
    )
    loss_b, _ = ac_cce_loss_and_entropy(
        h_b, model.lm_head_weight(params), seq_b, doc2_mask, active_cap=8
    )
    assert abs(float(loss_a) - float(loss_b)) == 0.0

    # Negative control: merging segment_ids into a single segment leaks Doc 1 into Doc 2
    seg_merged = jnp.ones_like(seg_isolated)
    pos_merged = jnp.arange(12, dtype=jnp.int32)[None, :]
    h_merged_a = model.forward_hidden(params, seq_a, seg_merged, pos_merged)
    h_merged_b = model.forward_hidden(params, seq_b, seg_merged, pos_merged)
    merged_hidden_diff = float(jnp.max(jnp.abs(h_merged_a[:, 6:] - h_merged_b[:, 6:])))
    assert merged_hidden_diff > 1e-3

    loss_m_a, _ = ac_cce_loss_and_entropy(
        h_merged_a, model.lm_head_weight(params), seq_a, doc2_mask, active_cap=8
    )
    loss_m_b, _ = ac_cce_loss_and_entropy(
        h_merged_b, model.lm_head_weight(params), seq_b, doc2_mask, active_cap=8
    )
    assert abs(float(loss_m_a) - float(loss_m_b)) > 1e-3


def test_parquet_dataset_and_short_to_long_curriculum(tmp_path: Path) -> None:
    packs = [
        _make_packed_seq("tr_16k_0", "train", 16384, seed=1),
        _make_packed_seq("tr_32k_0", "train", 32768, seed=2),
        _make_packed_seq("tr_64k_0", "train", 65536, seed=3),
        _make_packed_seq("tr_128k_0", "train", 131072, seed=4),
        _make_packed_seq("va_16k_0", "val", 16384, seed=5),
    ]
    shard_path = tmp_path / "shard_000.parquet"
    write_parquet_atomic(packed_to_table(packs), shard_path)

    dataset = PackedParquetDataset(
        tmp_path, curriculum="short_to_long", long_bucket_tail_fraction=0.15, seed=42
    )
    assert dataset.available_buckets("train") == [16384, 32768, 65536, 131072]
    assert dataset.available_buckets("val") == [16384]

    total_steps = 100
    early_buckets = [
        dataset.sample_microbatches(s, total_steps, split="train")[0]
        for s in range(85)
    ]
    tail_buckets = [
        dataset.sample_microbatches(s, total_steps, split="train")[0]
        for s in range(85, 100)
    ]
    assert set(early_buckets) == {16384, 32768}
    assert set(tail_buckets) == {65536, 131072}

    val_bucket, val_batches = dataset.sample_microbatches(0, total_steps, split="val")
    assert val_bucket == 16384
    assert val_batches[0].input_ids.shape == (1, 16384)

    # Fallback when only one group exists
    sched = BucketCurriculumScheduler("short_to_long", 0.15)
    assert sched.select_bucket(95, 100, [16384, 32768]) in {16384, 32768}
    assert sched.select_bucket(5, 100, [65536, 131072]) in {65536, 131072}


def test_trainer_canary_parity_and_cli_dry_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = SFTConfig.from_yaml("configs/high_perf_training_config.yaml").model_copy(
        update={
            "length_buckets": [64, 128],
            "cce_token_chunk_size": 16,
            "cce_vocab_chunk_size": 32,
            "eval_interval_steps": 2,
            "max_checkpoints_to_keep": 2,
            "canary_steps": 4,
            "canary_max_loss_delta_nats": 0.05,
        }
    )
    packs = [
        _make_packed_seq("tr_64_0", "train", 64, vocab_size=128, seed=10),
        _make_packed_seq("tr_64_1", "train", 64, vocab_size=128, seed=11),
        _make_packed_seq("tr_128_0", "train", 128, vocab_size=128, seed=12),
        _make_packed_seq("va_64_0", "val", 64, vocab_size=128, seed=13),
    ]
    dataset = PackedParquetDataset.from_packs(packs)
    model = ToySegmentHybridModel(vocab_size=128, hidden_size=24)

    out_dir = tmp_path / "run_out"
    trainer = SFTTrainer(
        cfg,
        model,
        dataset,
        total_steps=4,
        output_dir=out_dir,
        microbatch_size=1,
        grad_accum_steps=1,
    )
    steps = [trainer.run_step(s) for s in range(4)]
    assert steps[0].val_loss is None
    assert steps[1].val_loss is not None
    assert steps[3].val_loss is not None
    assert all(m.learning_rate > 0.0 for m in steps)
    assert all(m.active_tokens > 0 for m in steps)
    assert (out_dir / "sft_metrics.jsonl").is_file()
    ckpt_steps = sorted(
        d.name
        for d in (out_dir / "checkpoints").iterdir()
        if d.is_dir() and d.name.startswith("step_")
    )
    assert ckpt_steps == ["step_000002", "step_000003"]
    assert (out_dir / "checkpoints" / "best" / "metadata.json").is_file()

    canary = run_canary_parity(
        cfg, dataset, steps=4, vocab_size=128, hidden_size=24
    )
    assert canary.steps == 4
    assert canary.loss_delta_nats <= cfg.canary_max_loss_delta_nats
    assert canary.passed is True
    assert canary.promoted_mode == "aqt_int8_fwdbwd"

    # CLI dry-run
    exit_code = sft_main(
        [
            "--config",
            "configs/high_perf_training_config.yaml",
            "--dry-run",
            "--steps",
            "3",
        ]
    )
    assert exit_code == 0
    lines = [
        line for line in capsys.readouterr().out.strip().splitlines() if line.strip()
    ]
    assert len(lines) == 3
    parsed = [json.loads(line) for line in lines]
    assert [p["step"] for p in parsed] == [0, 1, 2]
