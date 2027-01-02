"""Tests for Qwen35Model, HF weight conversion, vision stripping, and CheckpointManager."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from safetensors.numpy import save_file as save_safetensors_np

from rl.gspo_loss import flat_gspo_loss, prefix_dag_gspo_loss
from sft.dataloader import PackedParquetDataset
from sft.schema import SFTConfig
from sft.train_sft import SFTTrainer, _make_synthetic_packs
from training.checkpoint import CheckpointManager
from training.config import OptimizerConfig
from training.hf_weights import (
    check_logit_parity,
    export_jax_to_hf_safetensors,
    load_hf_text_weights,
)
from training.optimizer import create_kahan_adamw
from training.qwen3_5_model import Qwen35Config, Qwen35Model


def _tiny_qwen_cfg(**overrides) -> Qwen35Config:
    defaults = dict(
        vocab_size=64,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=4,
        full_attention_interval=4,
        attn_q_heads=4,
        attn_kv_heads=2,
        attn_head_dim=4,
        partial_rotary_factor=0.5,
        gdn_k_heads=2,
        gdn_v_heads=4,
        gdn_head_dim=4,
        vocab_chunk_size=32,
    )
    defaults.update(overrides)
    return Qwen35Config(**defaults)


def test_qwen35_segment_isolation_across_gdn_and_full_attn() -> None:
    cfg = _tiny_qwen_cfg()
    model = Qwen35Model(cfg)
    params = model.init_params(jax.random.PRNGKey(0))

    toks_a = jnp.array([[3, 5, 7, 9, 11, 13, 15, 17]], dtype=jnp.int32)
    toks_b = jnp.array([[21, 23, 25, 27, 11, 13, 15, 17]], dtype=jnp.int32)
    seg = jnp.array([[1, 1, 1, 1, 2, 2, 2, 2]], dtype=jnp.int32)
    pos = jnp.array([[0, 1, 2, 3, 0, 1, 2, 3]], dtype=jnp.int32)

    h_a = model.forward_hidden(params, toks_a, seg, pos)
    h_b = model.forward_hidden(params, toks_b, seg, pos)

    assert not jnp.allclose(h_a[:, :4], h_b[:, :4])
    assert jnp.allclose(h_a[:, 4:], h_b[:, 4:], atol=1e-5)


def test_qwen35_prefix_dag_matches_flat_gspo_exact_loss_and_grads() -> None:
    cfg = _tiny_qwen_cfg()
    model = Qwen35Model(cfg)
    params = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float32), model.init_params(jax.random.PRNGKey(3))
    )

    k1, k2 = jax.random.split(jax.random.PRNGKey(9))
    g_size, l_p, l_s = 3, 6, 5
    prefix = jax.random.randint(k1, (1, l_p), 1, cfg.vocab_size)
    suffix = jax.random.randint(k2, (g_size, l_s), 1, cfg.vocab_size)
    full_ids = jnp.concatenate([jnp.broadcast_to(prefix, (g_size, l_p)), suffix], axis=1)
    old_lp, _ = model.flat_logprobs(params, full_ids)
    old_lp = jax.lax.stop_gradient(old_lp) + 0.05
    mask = jnp.concatenate(
        [jnp.zeros((g_size, l_p - 2), dtype=jnp.int32), jnp.ones((g_size, l_s + 2), dtype=jnp.int32)],
        axis=1,
    )
    adv = jnp.array([1.0, -0.5, -0.5], dtype=jnp.float32)

    (loss_flat, _), grad_flat = jax.value_and_grad(
        lambda p: flat_gspo_loss(p, model.flat_logprobs, full_ids, old_lp, mask, adv),
        has_aux=True,
    )(params)
    (loss_dag, _), grad_dag = jax.value_and_grad(
        lambda p: prefix_dag_gspo_loss(
            p, model.prefix_forward, model.suffix_forward, prefix, suffix, old_lp, mask, adv
        ),
        has_aux=True,
    )(params)

    assert float(loss_dag) == pytest.approx(float(loss_flat), abs=1e-4)
    diffs = [
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(jax.tree_util.tree_leaves(grad_flat), jax.tree_util.tree_leaves(grad_dag))
    ]
    assert max(diffs) < 2e-4


def test_qwen35_aqt_int8_modes_and_remat_produce_finite_grads() -> None:
    for q_mode in ("aqt_int8_fwd_bf16_bwd", "aqt_int8_fwdbwd"):
        cfg = _tiny_qwen_cfg(quant_mode=q_mode, remat_policy="full")
        model = Qwen35Model(cfg)
        params = model.init_params(jax.random.PRNGKey(1))
        toks = jnp.ones((1, 8), dtype=jnp.int32)
        seg = jnp.ones((1, 8), dtype=jnp.int32)
        pos = jnp.arange(8, dtype=jnp.int32)[None, :]

        loss, grads = jax.value_and_grad(
            lambda p: jnp.mean(jnp.square(model.forward_hidden(p, toks, seg, pos)))
        )(params)
        assert jnp.isfinite(loss)
        assert all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(grads))


def test_hf_weight_roundtrip_strips_and_reattaches_vision_tower(tmp_path: Path) -> None:
    cfg = _tiny_qwen_cfg()
    model = Qwen35Model(cfg)
    orig_params = model.init_params(jax.random.PRNGKey(5))

    base_dir = tmp_path / "base_hf"
    export_jax_to_hf_safetensors(orig_params, cfg, base_dir)
    # Inject synthetic frozen ViT weights into the base HF safetensors file.
    from safetensors.numpy import load_file

    base_tensors = load_file(str(base_dir / "model.safetensors"))
    base_tensors["visual.blocks.0.attn.weight"] = np.ones((8, 8), dtype=np.float32) * 3.5
    save_safetensors_np(base_tensors, str(base_dir / "model.safetensors"))

    loaded_params, load_stats = load_hf_text_weights(base_dir, cfg, strip_vision_tower=True)
    assert load_stats["stripped_vision_tensors"] == 1

    toks = jnp.array([[1, 2, 3, 4, 5, 6]], dtype=jnp.int32)
    seg = jnp.ones_like(toks)
    pos = jnp.arange(6, dtype=jnp.int32)[None, :]
    orig_logits = model.forward_hidden(orig_params, toks, seg, pos) @ orig_params["lm_head"]
    loaded_logits = model.forward_hidden(loaded_params, toks, seg, pos) @ loaded_params["lm_head"]
    parity = check_logit_parity(loaded_logits, orig_logits, max_abs_tol=1e-4)
    assert parity["passed"] is True

    reexported_dir = tmp_path / "exported_hf"
    exp_stats = export_jax_to_hf_safetensors(
        loaded_params, cfg, reexported_dir, vision_source_dir=base_dir
    )
    assert exp_stats["reattached_vision_tensors"] == 1
    reloaded_all = load_file(str(reexported_dir / "model.safetensors"))
    assert "visual.blocks.0.attn.weight" in reloaded_all


@pytest.mark.parametrize("moment_precision", ["bf16_m_fp32_v", "int8_blockwise_mv"])
def test_checkpoint_manager_saves_restores_and_prunes(
    tmp_path: Path, moment_precision: str
) -> None:
    cfg = _tiny_qwen_cfg()
    model = Qwen35Model(cfg)
    params = model.init_params(jax.random.PRNGKey(11))
    opt_init, _ = create_kahan_adamw(
        OptimizerConfig(moment_precision=moment_precision), total_steps=10  # type: ignore[arg-type]
    )
    opt_state = opt_init(params)

    mgr = CheckpointManager(tmp_path / "ckpts", max_to_keep=2, prefer_orbax=False)
    for step, val in [(0, 2.5), (1, 1.8), (2, 2.1)]:
        mgr.save(step, params, opt_state, {"step": step, "val_loss": val}, val_metric=val)

    kept_steps = sorted(d.name for d in (tmp_path / "ckpts").iterdir() if d.name.startswith("step_"))
    assert kept_steps == ["step_000001", "step_000002"]
    assert (tmp_path / "ckpts" / "best" / "params.safetensors").is_file()

    restored_p, restored_opt, meta = mgr.restore(tmp_path / "ckpts" / "best", params, opt_state)
    assert meta["step"] == 1
    assert restored_opt is not None
    for a, b in zip(jax.tree_util.tree_leaves(params), jax.tree_util.tree_leaves(restored_p)):
        assert a.dtype == b.dtype
        assert jnp.array_equal(a, b)


def test_sft_trainer_resume_from_checkpoint_preserves_state(tmp_path: Path) -> None:
    packs = _make_synthetic_packs([64], vocab_size=64, packs_per_bucket=2, seed=4)
    dataset = PackedParquetDataset.from_packs(packs, curriculum="none", seed=4)
    cfg = SFTConfig(
        length_buckets=[64],
        cce_token_chunk_size=16,
        cce_vocab_chunk_size=32,
        eval_interval_steps=1,
        max_checkpoints_to_keep=2,
        seed=4,
    )
    model = Qwen35Model(_tiny_qwen_cfg())
    out_dir = tmp_path / "sft_run"

    t1 = SFTTrainer(
        cfg, model, dataset, total_steps=4, output_dir=out_dir, microbatch_size=1, grad_accum_steps=1
    )
    t1.run_step(0)
    t1.run_step(1)

    latest = t1.ckpt_manager.latest_checkpoint()  # type: ignore[union-attr]
    assert latest is not None

    t2 = SFTTrainer(
        cfg,
        model,
        dataset,
        total_steps=4,
        output_dir=out_dir,
        microbatch_size=1,
        grad_accum_steps=1,
        resume_from=latest,
    )
    assert t2.start_step == 2
    for a, b in zip(jax.tree_util.tree_leaves(t1.params), jax.tree_util.tree_leaves(t2.params)):
        assert jnp.array_equal(a, b)
