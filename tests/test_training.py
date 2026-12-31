from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from training.config import (
    EntropyBreakerConfig,
    GSPOConfig,
    LoRAConfig,
    ModelConfig,
    OptimizerConfig,
    load_training_config,
)
from training.gspo import (
    EntropyCircuitBreaker,
    PackedGSPOBatch,
    build_gspo_optimizer,
    create_gspo_state,
    gspo_loss_and_metrics,
    make_gspo_train_step,
)
from training.kernels.active_cce import active_compacted_cce_loss
from training.kernels.chunked_gdn import chunkwise_wy_gdn, naive_gdn_scan
from training.kernels.kahan_adamw import bf16_kahan_adamw
from training.model import forward_hidden, init_lora_params, init_model_params
from training.rollout.sandbox import OverlaySandboxRunner
from training.rollout.scheduler import (
    ActiveFrontierScheduler,
    CircularRolloutQueue,
    RolloutOutcome,
    TaskState,
    compute_deterministic_reward,
    pack_groups_to_gspo_batch,
)
from training.sft import SFTBatch, build_sft_optimizer, create_sft_state, make_sft_train_step
from training.smoke_test import run_smoke_test


def test_load_high_perf_config_parses_updated_gspo_and_mesh() -> None:
    cfg = load_training_config(Path("configs/high_perf_training_config.yaml"))
    assert cfg.model.vocab_size == 248_320
    assert cfg.gspo.group_size_initial == 4
    assert cfg.gspo.group_size_expanded == 8
    assert cfg.gspo.buffered_steps_per_swap == 4
    assert cfg.gspo.max_staleness_steps == 2
    assert cfg.gspo.entropy_breaker.entropy_floor_nats == pytest.approx(0.12)
    assert cfg.gspo.lora.rank == 64


def test_active_compacted_cce_matches_dense_loss_and_gradients() -> None:
    key = jax.random.PRNGKey(0)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    bsz, seq_len, d_model, vocab = 2, 16, 32, 130
    hidden = jax.random.normal(k1, (bsz, seq_len, d_model), dtype=jnp.float32) * 0.2
    w_lm = jax.random.normal(k2, (d_model, vocab), dtype=jnp.float32) * 0.2
    targets = jax.random.randint(k3, (bsz, seq_len), 0, vocab, dtype=jnp.int32)
    loss_mask = (jax.random.uniform(k4, (bsz, seq_len)) < 0.4).astype(jnp.int32)
    loss_mask = loss_mask.at[0, 0].set(0)

    def dense_loss(h, w):
        logits = jnp.matmul(h, w)
        log_p = jax.nn.log_softmax(logits, axis=-1)
        picked = jnp.take_along_axis(log_p, targets[..., None], axis=-1).squeeze(-1)
        m = loss_mask.astype(jnp.float32)
        return -jnp.sum(picked * m) / jnp.maximum(jnp.sum(m), 1.0)

    def cce_loss(h, w):
        loss, _ = active_compacted_cce_loss(
            h, w, targets, loss_mask, capacity=20, token_chunk_size=8, vocab_chunk_size=64
        )
        return loss

    l_dense, (dh_dense, dw_dense) = jax.value_and_grad(dense_loss, argnums=(0, 1))(hidden, w_lm)
    l_cce, (dh_cce, dw_cce) = jax.value_and_grad(cce_loss, argnums=(0, 1))(hidden, w_lm)

    assert float(jnp.abs(l_dense - l_cce)) < 1e-5
    assert float(jnp.max(jnp.abs(dh_dense - dh_cce))) < 1e-5
    assert float(jnp.max(jnp.abs(dw_dense - dw_cce))) < 1e-5
    # Masked token (0, 0) must receive zero gradient (no token-0 aliasing)
    assert float(jnp.max(jnp.abs(dh_cce[0, 0]))) == 0.0


def test_chunkwise_wy_gdn_matches_naive_and_isolates_segments() -> None:
    key = jax.random.PRNGKey(1)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    bsz, seq_len, h_k, h_v, d = 2, 32, 2, 4, 16

    q = jax.random.normal(k1, (bsz, seq_len, h_k, d), dtype=jnp.float32) * 0.2
    k = jax.random.normal(k2, (bsz, seq_len, h_k, d), dtype=jnp.float32) * 0.2
    v = jax.random.normal(k3, (bsz, seq_len, h_v, d), dtype=jnp.float32) * 0.5
    beta = jax.nn.sigmoid(jax.random.normal(k4, (bsz, seq_len, h_v), dtype=jnp.float32))
    decay = jax.nn.sigmoid(jax.random.normal(k5, (bsz, seq_len, h_v), dtype=jnp.float32) + 1.5)

    # Two documents packed across chunk boundary (chunk_size=8, boundary at token 11)
    seg = jnp.concatenate(
        [
            jnp.ones((bsz, 11), dtype=jnp.int32),
            jnp.full((bsz, 17), 2, dtype=jnp.int32),
            jnp.zeros((bsz, 4), dtype=jnp.int32),
        ],
        axis=1,
    )

    o_naive, s_naive = naive_gdn_scan(q, k, v, beta, decay, segment_ids=seg)
    o_chunk, s_chunk = chunkwise_wy_gdn(
        q, k, v, beta, decay, segment_ids=seg, chunk_size=8, precision=jax.lax.Precision.HIGHEST
    )

    assert float(jnp.max(jnp.abs(o_naive - o_chunk))) < 1e-4
    assert float(jnp.max(jnp.abs(s_naive - s_chunk))) < 1e-4

    # Negative control: perturbing document 1 must not change document 2 outputs at all
    v_perturbed = v.at[:, :11].set(v[:, :11] * 10.0 + 3.0)
    o_chunk_pert, _ = chunkwise_wy_gdn(
        q, k, v_perturbed, beta, decay, segment_ids=seg, chunk_size=8, precision=jax.lax.Precision.HIGHEST
    )
    assert float(jnp.max(jnp.abs(o_chunk[:, 11:28] - o_chunk_pert[:, 11:28]))) == 0.0


@pytest.mark.parametrize("moment_precision", ["bf16_m_fp32_v", "int8_blockwise_mv"])
def test_bf16_kahan_adamw_avoids_bf16_ulp_freeze(moment_precision: str) -> None:
    key = jax.random.PRNGKey(2)
    w_init = (jax.random.normal(key, (256,), dtype=jnp.float32) * 0.02 + 0.02).astype(jnp.bfloat16)
    target = (w_init.astype(jnp.float32) + 0.001).astype(jnp.float32)
    lr = 5e-6

    def loss_fn(w):
        return jnp.mean((w.astype(jnp.float32) - target) ** 2)

    # Naive BF16 AdamW stalls at LR=5e-6
    naive_tx = optax.adamw(learning_rate=lr, weight_decay=0.0)
    w_naive = w_init
    st_naive = naive_tx.init(w_naive)

    # Kahan BF16 AdamW accumulates residuals cleanly
    kahan_tx = bf16_kahan_adamw(learning_rate=lr, weight_decay=0.0, moment_precision=moment_precision)
    w_kahan = w_init
    st_kahan = kahan_tx.init(w_kahan)

    init_loss = float(loss_fn(w_init))
    for _ in range(150):
        g_n = jax.grad(loss_fn)(w_naive)
        u_n, st_naive = naive_tx.update(g_n, st_naive, w_naive)
        w_naive = (w_naive.astype(jnp.float32) + u_n.astype(jnp.float32)).astype(jnp.bfloat16)

        g_k = jax.grad(loss_fn)(w_kahan)
        u_k, st_kahan = kahan_tx.update(g_k, st_kahan, w_kahan)
        w_kahan = optax.apply_updates(w_kahan, u_k)

    kahan_progress = init_loss - float(loss_fn(w_kahan))
    naive_progress = init_loss - float(loss_fn(w_naive))
    assert kahan_progress > naive_progress * 5.0
    assert float(loss_fn(w_kahan)) < init_loss * 0.5


def test_lora_zero_hbm_reference_toggle_and_sft_step() -> None:
    cfg = ModelConfig.tiny_unit()
    key = jax.random.PRNGKey(3)
    k1, k2, k3 = jax.random.split(key, 3)

    params = init_model_params(k1, cfg, dtype=jnp.bfloat16)
    lora_cfg = LoRAConfig(enabled=True, rank=8, alpha=16.0)
    lora_p = init_lora_params(k2, cfg, lora_cfg, dtype=jnp.bfloat16)

    ids = jax.random.randint(k3, (2, 32), 1, cfg.vocab_size, dtype=jnp.int32)
    seg = jnp.ones((2, 32), dtype=jnp.int32)
    pos = jnp.broadcast_to(jnp.arange(32, dtype=jnp.int32)[None, :], (2, 32))

    # Step-0 LoRA (B=0) matches base model identically
    h_base = forward_hidden(params, ids, seg, pos, cfg, lora_params=lora_p, lora_scale=lora_cfg.scale, lora_enabled=False)
    h_lora0 = forward_hidden(params, ids, seg, pos, cfg, lora_params=lora_p, lora_scale=lora_cfg.scale, lora_enabled=True)
    assert float(jnp.max(jnp.abs(h_base - h_lora0))) == 0.0

    # SFT step runs cleanly and reports per-component grad norms
    tx = build_sft_optimizer(OptimizerConfig(peak_lr=1e-3), total_steps=10)
    state = create_sft_state(params, tx)
    step_fn = make_sft_train_step(cfg, tx, active_capacity=32)
    batch = SFTBatch(
        input_ids=ids,
        targets=jnp.roll(ids, -1, axis=-1).at[:, -1].set(-100),
        loss_mask=jnp.ones((2, 32), dtype=jnp.int32).at[:, -1].set(0),
        segment_ids=seg,
        position_ids=pos,
    )
    state1, m1 = step_fn(state, batch)
    _, m2 = step_fn(state1, batch)
    assert np.isfinite(float(m1["loss"]))
    assert float(m1["grad_norm_gdn"]) > 0.0
    assert float(m1["grad_norm_attention"]) > 0.0
    assert float(m1["grad_norm_ffn"]) > 0.0
    assert float(m2["loss"]) < float(m1["loss"])


def test_gspo_outlier_filter_timeout_mask_and_entropy_breaker() -> None:
    cfg = ModelConfig.tiny_unit()
    gspo_cfg = GSPOConfig(
        max_logprob_gap_nats=0.5,
        lora=LoRAConfig(enabled=True, rank=8, alpha=16.0),
    )
    key = jax.random.PRNGKey(4)
    k1, k2, k3 = jax.random.split(key, 3)

    base_p = init_model_params(k1, cfg, dtype=jnp.bfloat16)
    lora_p = init_lora_params(k2, cfg, gspo_cfg.lora, dtype=jnp.bfloat16)
    ids = jax.random.randint(k3, (1, 32), 1, cfg.vocab_size, dtype=jnp.int32)
    seg = jnp.concatenate([jnp.ones((1, 16), dtype=jnp.int32), jnp.full((1, 16), 2, dtype=jnp.int32)], axis=1)
    pos = jnp.concatenate([jnp.arange(16), jnp.arange(16)], axis=0)[None, :].astype(jnp.int32)

    # Doc 1 has huge rollout-vs-trainer log-prob drift (-50.0) -> must be dropped by outlier filter
    old_lp = jnp.concatenate(
        [jnp.full((1, 16), -50.0, dtype=jnp.float32), jnp.full((1, 16), -np.log(float(cfg.vocab_size)), dtype=jnp.float32)],
        axis=1,
    )
    batch = PackedGSPOBatch(
        input_ids=ids,
        targets=jnp.roll(ids, -1, axis=-1).at[:, -1].set(-100),
        assistant_mask=jnp.ones((1, 32), dtype=jnp.int32).at[:, -1].set(0),
        segment_ids=seg,
        position_ids=pos,
        old_logprobs=old_lp,
        advantages=jnp.ones((1, 32), dtype=jnp.float32),
        valid_seq_mask=jnp.ones((1, 32), dtype=jnp.int32),
    )

    _, metrics = gspo_loss_and_metrics(
        base_p, lora_p, batch, cfg, gspo_cfg, active_capacity=32, max_docs_per_pack=4, kl_coef=jnp.asarray(0.01)
    )
    assert float(metrics["outlier_drop_fraction"]) == pytest.approx(0.5)
    assert float(metrics["kept_docs"]) == pytest.approx(1.0)
    assert float(metrics["kl_div"]) == pytest.approx(0.0, abs=1e-5)

    # Verify EntropyCircuitBreaker trips after patience_steps below floor
    breaker = EntropyCircuitBreaker(EntropyBreakerConfig(entropy_floor_nats=0.12, patience_steps=3))
    assert breaker.observe(1.0) == (False, 0.0, 1.0)
    assert breaker.observe(0.08) == (False, 0.0, 1.0)
    assert breaker.observe(0.08) == (False, 0.0, 1.0)
    tripped, kl, lr_scale = breaker.observe(0.08)
    assert tripped is True
    assert kl == pytest.approx(0.005)
    assert lr_scale == pytest.approx(0.5)

    # Verify GSPO LoRA train step updates lora_params without mutating base_params
    tx = build_gspo_optimizer(gspo_cfg)
    st = create_gspo_state(base_p, tx, lora_params=lora_p)
    step_fn = make_gspo_train_step(cfg, gspo_cfg, tx, active_capacity=32, max_docs_per_pack=4)
    st_next, _ = step_fn(st, batch)
    assert bool(jnp.array_equal(st_next.base_params["lm_head"], st.base_params["lm_head"]))


def test_circular_rollout_queue_adaptive_expansion_and_partial_credit() -> None:
    gspo_cfg = GSPOConfig(
        tasks_per_step=1,
        group_size_initial=4,
        group_size_expanded=8,
        max_staleness_steps=2,
        cooldown_reprobe_prob=0.0,
    )
    sched = ActiveFrontierScheduler(["t_hard", "t_med", "t_easy"], gspo_cfg, seed=7)
    sched.warm_start_from_rft({"t_hard": (0, 4), "t_med": (2, 4), "t_easy": (4, 4)})
    assert sched.tasks["t_hard"].state == TaskState.TOO_HARD_COOLDOWN
    assert sched.tasks["t_med"].state == TaskState.FRONTIER
    assert sched.tasks["t_easy"].state == TaskState.MASTERED_COOLDOWN

    # Partial credit breaks 0/8 ties cleanly
    r_partial = compute_deterministic_reward(
        RolloutOutcome("t_med", "r1", 0, (1, 2, 3), (0, 1, 1), (0.0, -1.0, -1.0), passed_tests=3, total_tests=4),
        gspo_cfg,
    )
    r_zero = compute_deterministic_reward(
        RolloutOutcome("t_med", "r2", 0, (1, 2, 3), (0, 1, 1), (0.0, -1.0, -1.0), passed_tests=0, total_tests=4),
        gspo_cfg,
    )
    assert r_partial > r_zero

    queue = CircularRolloutQueue(sched, gspo_cfg, max_active_slots=4)
    slots = queue.refill_slots()
    assert len(slots) == 4
    assert all(s.task_id == "t_med" for s in slots)

    # Complete initial G=4 with variance -> expands to G=8
    for i, s in enumerate(slots):
        out = RolloutOutcome(
            task_id=s.task_id,
            rollout_id=s.rollout_id,
            policy_version=s.policy_version,
            token_ids=(1, 2, 3, 4),
            assistant_mask=(0, 1, 1, 1),
            old_logprobs=(0.0, -1.0, -1.0, -1.0),
            passed_tests=4 if i % 2 == 0 else 1,
            total_tests=4,
            all_passed=(i % 2 == 0),
        )
        new_slots = queue.complete_slot(s.slot_id, out)

    assert queue.expanded_groups == 1
    assert queue.ready_group_count == 0

    # Complete remaining 4 slots of expanded G=8 -> group becomes ready
    active = list(queue._active_slots.values())
    for i, s in enumerate(active):
        if s.task_id != "t_med":
            continue
        out = RolloutOutcome(
            task_id=s.task_id,
            rollout_id=s.rollout_id,
            policy_version=s.policy_version,
            token_ids=(1, 2, 3, 4),
            assistant_mask=(0, 1, 1, 1),
            old_logprobs=(0.0, -1.0, -1.0, -1.0),
            passed_tests=4 if i == 0 else 0,
            total_tests=4,
            all_passed=(i == 0),
            timed_out=(i == 3),
        )
        queue.complete_slot(s.slot_id, out)

    batch_groups = queue.pop_ready_batch(tasks_per_step=1)
    assert batch_groups is not None
    assert len(batch_groups[0].outcomes) == 8
    packed = pack_groups_to_gspo_batch(batch_groups, seq_len=32, mask_timeouts=True)
    assert packed.input_ids.shape == (1, 32)
    # Timed-out trajectory must be masked out in valid_seq_mask
    assert int(jnp.sum(packed.valid_seq_mask == 0)) >= 4


def test_overlay_sandbox_restores_immutable_tests(tmp_path: Path) -> None:
    warm_deps = tmp_path / "warm_deps_ro"
    warm_deps.mkdir()
    (warm_deps / "marker.txt").write_text("cached-wheel\n", encoding="utf-8")

    repo_ro = tmp_path / "repo_ro"
    (repo_ro / "tests").mkdir(parents=True)
    (repo_ro / "tests" / "test_check.py").write_text("assert True\n", encoding="utf-8")

    runner = OverlaySandboxRunner(warm_deps_ro_dir=warm_deps, tmpfs_root=tmp_path / "tmpfs", use_bwrap=False)
    workdir = runner.create_workspace(repo_ro, "rollout_1")
    try:
        # Simulate agent tampering with tests
        (workdir / "tests" / "test_check.py").write_text("TAMPERED\n", encoding="utf-8")
        runner.restore_immutable_tests(workdir, repo_ro / "tests")
        assert (workdir / "tests" / "test_check.py").read_text(encoding="utf-8") == "assert True\n"

        res = runner.run_command(workdir, ["echo", "sandbox-ok"])
        assert res.returncode == 0
        assert "sandbox-ok" in res.stdout
    finally:
        runner.cleanup(workdir)
        assert not workdir.exists()


def test_smoke_test_cpu_runs_end_to_end() -> None:
    report = run_smoke_test(profile="cpu", batch_size=2, seq_len=32, trials=2)
    assert report["sft"]["step_ms_p50"] > 0.0
    assert report["gspo_lora"]["step_ms_p50"] > 0.0
    assert np.isfinite(report["sft"]["loss"])
    assert np.isfinite(report["gspo_lora"]["loss"])
