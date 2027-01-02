"""Behavioral and numerical-parity tests for the Stage B GSPO RL training stack."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from rl.curriculum import ActiveFrontierCurriculum
from rl.gspo_loss import (
    chunked_token_logprobs,
    compute_group_advantages,
    flat_gspo_loss,
    gspo_objective_from_logprobs,
    prefix_dag_gspo_loss,
    sequence_importance_ratio,
)
from rl.optimizer import create_kahan_adamw
from rl.rewards import score_rollout
from rl.schema import (
    CurriculumConfig,
    GSPOConfig,
    OptimizerConfig,
    RewardConfig,
    RLTask,
    RolloutOutcome,
)
from rl.train_gspo import GSPOTrainer, MockRolloutBackend, ToyHybridPolicy


def test_load_gspo_config_from_yaml() -> None:
    cfg = GSPOConfig.from_yaml("configs/high_perf_training_config.yaml")
    assert cfg.tasks_per_step == 32
    assert cfg.group_size == 8
    assert cfg.kl_coef == 0.0
    assert cfg.clip_low == pytest.approx(0.20)
    assert cfg.clip_high == pytest.approx(0.28)
    assert cfg.advantage.clamp_non_positive_failures is True
    assert cfg.advantage.std_floor == pytest.approx(0.25)
    assert cfg.rewards.test_tampering_override == pytest.approx(-0.50)
    assert cfg.optimizer.peak_lr == pytest.approx(1.0e-6)


def test_hierarchical_rewards_and_test_tampering_override() -> None:
    cfg = RewardConfig()

    # Clean pass + 2x Systems ML speedup unlocks both bonuses
    fast_pass = score_rollout(
        RolloutOutcome(
            tests_passed=True,
            modified_files=["src/kernel.py"],
            clean_minimal_diff=True,
            baseline_runtime_ms=10.0,
            candidate_runtime_ms=5.0,
        ),
        cfg,
    )
    assert fast_pass.total_reward == pytest.approx(1.20)
    assert fast_pass.clean_bonus == pytest.approx(0.05)
    assert fast_pass.speedup_bonus == pytest.approx(0.15)
    assert not fast_pass.test_tampered

    # Failed rollout NEVER gets clean or speedup bonuses
    fast_fail = score_rollout(
        RolloutOutcome(
            tests_passed=False,
            modified_files=["src/kernel.py"],
            clean_minimal_diff=True,
            baseline_runtime_ms=10.0,
            candidate_runtime_ms=2.0,
        ),
        cfg,
    )
    assert fast_fail.total_reward == pytest.approx(0.0)
    assert fast_fail.clean_bonus == 0.0
    assert fast_fail.speedup_bonus == 0.0

    # Test tampering overrides even when tests_passed is True
    tampered = score_rollout(
        RolloutOutcome(
            tests_passed=True,
            modified_files=["src/fix.py", "tests/test_router.py"],
            clean_minimal_diff=True,
        ),
        cfg,
    )
    assert tampered.test_tampered is True
    assert tampered.total_reward == pytest.approx(-0.50)

    # Malformed JSON + thrashing + halfway overlong penalty stack cleanly
    bad = score_rollout(
        RolloutOutcome(
            tests_passed=False,
            malformed_tool_json=True,
            command_history=["pytest -q", "pytest -q", "pytest -q"],
            response_tokens=32768 - 2048,
        ),
        cfg,
    )
    assert bad.format_penalty == pytest.approx(-0.15)
    assert bad.thrashing_penalty == pytest.approx(-0.15)
    assert bad.overlong_penalty == pytest.approx(-0.10)
    assert bad.total_reward == pytest.approx(-0.40)


def test_safeguarded_advantages_prevent_rewarding_failures() -> None:
    # 7 honest failures (0.0) + 1 malformed JSON (-0.15):
    # honest failures MUST be 0.0 (never positive), while -0.15 stays negative.
    rewards = jnp.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.15], dtype=jnp.float32)
    adv, active = compute_group_advantages(
        rewards,
        clamp_non_positive_failures=True,
        std_floor=0.25,
        drop_zero_variance_groups=True,
    )
    assert bool(active) is True
    assert jnp.all(adv[:7] == 0.0)
    assert float(adv[7]) < -0.4

    # Variance floor prevents tiny positive spread from exploding to +2.65
    tiny_spread = jnp.array([0.2, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    adv_tiny, _ = compute_group_advantages(tiny_spread, std_floor=0.25)
    assert float(adv_tiny[0]) == pytest.approx((0.2 - 0.025) / 0.25, abs=1e-5)
    assert float(adv_tiny[0]) < 1.0

    # Zero-variance groups are dropped cleanly
    all_pass = jnp.ones((8,), dtype=jnp.float32)
    adv_zero, active_zero = compute_group_advantages(all_pass)
    assert bool(active_zero) is False
    assert jnp.all(adv_zero == 0.0)


def test_masking_excludes_tool_tokens_and_asymmetric_clipping_works() -> None:
    new_lp = jnp.array([[-1.0, -1.0, -0.8, -0.8], [-1.0, -1.0, -1.2, -1.2]])
    old_lp = jnp.array([[-1.0, -1.0, -1.0, -1.0], [-1.0, -1.0, -1.0, -1.0]])
    mask = jnp.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=jnp.int32)
    adv = jnp.array([1.0, -1.0], dtype=jnp.float32)

    s1, _ = sequence_importance_ratio(new_lp, old_lp, mask)
    loss1, _ = gspo_objective_from_logprobs(new_lp, old_lp, mask, adv)

    # Mutate masked (system/user/tool) positions wildly -> output must be identical
    mutated_new = new_lp.at[:, :2].set(-99.0)
    mutated_old = old_lp.at[:, :2].set(50.0)
    s2, _ = sequence_importance_ratio(mutated_new, mutated_old, mask)
    loss2, _ = gspo_objective_from_logprobs(mutated_new, mutated_old, mask, adv)
    assert jnp.allclose(s1, s2, atol=1e-7)
    assert float(loss1) == pytest.approx(float(loss2), abs=1e-7)

    # Asymmetric clipping: ratio=1.25 with adv=+1 is NOT clipped when clip_high=0.28,
    # while ratio=1.35 IS clipped to 1.28.
    lp_125 = jnp.array([[jnp.log(1.25)]])
    lp_135 = jnp.array([[jnp.log(1.35)]])
    lp_old = jnp.array([[0.0]])
    m_one = jnp.array([[1]])
    pos_adv = jnp.array([1.0])

    _, m_125 = gspo_objective_from_logprobs(
        lp_125, lp_old, m_one, pos_adv, clip_low=0.20, clip_high=0.28
    )
    _, m_135 = gspo_objective_from_logprobs(
        lp_135, lp_old, m_one, pos_adv, clip_low=0.20, clip_high=0.28
    )
    assert float(m_125["clip_fraction"]) == pytest.approx(0.0)
    assert float(m_135["clip_fraction"]) == pytest.approx(1.0)


def test_chunked_token_logprobs_matches_dense_log_softmax() -> None:
    rng = jax.random.PRNGKey(0)
    k1, k2, k3 = jax.random.split(rng, 3)
    h = jax.random.normal(k1, (17, 24))
    w = jax.random.normal(k2, (24, 100)) * 0.2
    targets = jax.random.randint(k3, (17,), 0, 100)

    # Chunk size 32 does not evenly divide vocab 100 -> tests padding mask too
    lp_chunk, ent_chunk = chunked_token_logprobs(h, w, targets, vocab_chunk_size=32)

    dense_logits = h @ w
    dense_log_p = jax.nn.log_softmax(dense_logits, axis=-1)
    dense_lp = dense_log_p[jnp.arange(17), targets]
    dense_p = jnp.exp(dense_log_p)
    dense_ent = -jnp.sum(dense_p * dense_log_p, axis=-1)

    assert jnp.allclose(lp_chunk, dense_lp, atol=1e-5)
    assert jnp.allclose(ent_chunk, dense_ent, atol=1e-5)


def test_prefix_dag_gspo_matches_flat_gspo_loss_and_gradients() -> None:
    policy = ToyHybridPolicy(vocab_size=64, hidden_size=16, vocab_chunk_size=32)
    # Cast to FP32 so gradient parity isn't quantized to 1 BF16 ULP (~1.2e-4)
    params = jax.tree_util.tree_map(
        lambda x: x.astype(jnp.float32), policy.init_params(jax.random.PRNGKey(7))
    )

    g_size, l_p, l_s = 4, 12, 8
    rng = jax.random.PRNGKey(99)
    k1, k2 = jax.random.split(rng)
    prefix = jax.random.randint(k1, (1, l_p), 1, 64)
    suffixes = jax.random.randint(k2, (g_size, l_s), 1, 64)
    full_ids = jnp.concatenate([jnp.broadcast_to(prefix, (g_size, l_p)), suffixes], axis=1)

    mask = jnp.concatenate(
        [jnp.zeros((g_size, l_p - 3), dtype=jnp.int32), jnp.ones((g_size, 3 + l_s), dtype=jnp.int32)],
        axis=1,
    )
    old_lp, _ = policy.flat_logprobs(params, full_ids)
    # Perturb old_lp slightly so importance ratios != 1.0 and clipping/gradients are non-trivial
    old_lp = old_lp + jnp.linspace(-0.05, 0.05, full_ids.size).reshape(full_ids.shape)
    advantages, _ = compute_group_advantages(jnp.array([1.05, 1.0, 0.0, -0.15]))

    (loss_flat, m_flat), grads_flat = jax.value_and_grad(
        lambda p: flat_gspo_loss(
            p, policy.flat_logprobs, full_ids, old_lp, mask, advantages
        ),
        has_aux=True,
    )(params)

    (loss_dag, m_dag), grads_dag = jax.value_and_grad(
        lambda p: prefix_dag_gspo_loss(
            p,
            policy.prefix_forward,
            policy.suffix_forward,
            prefix,
            suffixes,
            old_lp,
            mask,
            advantages,
        ),
        has_aux=True,
    )(params)

    assert float(loss_dag) == pytest.approx(float(loss_flat), abs=1e-5)
    assert float(m_dag["mean_entropy"]) == pytest.approx(float(m_flat["mean_entropy"]), abs=1e-5)
    for key in params:
        max_diff = float(jnp.max(jnp.abs(grads_dag[key] - grads_flat[key])))
        assert max_diff < 1e-5, f"Gradient mismatch on {key}: {max_diff}"


@pytest.mark.parametrize("moment_precision", ["bf16_m_fp32_v", "int8_blockwise_mv"])
def test_kahan_adamw_updates_cleanly_at_rl_lr_1e6(moment_precision: str) -> None:
    # Quadratic objective around target; at lr=1e-6 naive BF16 stalls completely,
    # while BF16 Kahan AdamW tracks FP32 closely.
    rng = jax.random.PRNGKey(123)
    w0 = (jax.random.normal(rng, (256,)) * 0.05 + 0.02).astype(jnp.bfloat16)
    target = (w0.astype(jnp.float32) + 5e-4)

    def loss_fn(w):
        return 0.5 * jnp.mean(jnp.square(w.astype(jnp.float32) - target))

    cfg = OptimizerConfig(
        peak_lr=1.0e-6,
        warmup_fraction=0.0,
        weight_decay=0.0,
        grad_clip_norm=0.0,
        moment_precision=moment_precision,
        block_size=64,
    )
    init_fn, update_fn = create_kahan_adamw(cfg, total_steps=400)
    w_kahan = {"w": w0}
    state = init_fn(w_kahan)

    # Naive BF16 AdamW-magnitude step for contrast
    w_naive = w0
    initial_loss = float(loss_fn(w0))

    @jax.jit
    def kahan_step(wk, st):
        g = {"w": jax.grad(loss_fn)(wk["w"])}
        return update_fn(wk, g, st)

    @jax.jit
    def naive_step(wn):
        g = jax.grad(loss_fn)(wn)
        return (wn.astype(jnp.float32) - 1.0e-6 * jnp.sign(g)).astype(jnp.bfloat16)

    for _ in range(250):
        w_kahan, state, _ = kahan_step(w_kahan, state)
        w_naive = naive_step(w_naive)

    naive_loss = float(loss_fn(w_naive))
    kahan_loss = float(loss_fn(w_kahan["w"]))
    frozen_frac = float(jnp.mean(w_naive == w0))

    # Naive BF16 freezes almost all weights (<5% progress); Kahan reduces loss >45%
    assert frozen_frac > 0.95
    assert naive_loss > initial_loss * 0.95
    assert kahan_loss < initial_loss * 0.55


def test_active_frontier_curriculum_warm_start_and_persistence(tmp_path: Path) -> None:
    tasks = [
        RLTask(
            task_id=f"task-{i}",
            domain="swe",
            source="test",
            instance_id=f"inst-{i}",
            prompt=f"Fix {i}",
        )
        for i in range(10)
    ]
    cur = ActiveFrontierCurriculum(
        tasks, CurriculumConfig(cooldown_reprobe_prob=0.10, cooldown_probe_group_size=2), seed=7
    )
    stats = cur.warm_start_from_rft_records(
        [
            ("task-0", 0, 8),  # all fail -> cooldown
            ("task-1", 8, 8),  # all pass -> cooldown
            ("task-2", 3, 8),  # mixed -> frontier
        ]
    )
    assert stats["matched"] == 3
    assert "task-0" in cur.cooldown_ids
    assert "task-1" in cur.cooldown_ids
    assert "task-2" in cur.frontier_ids

    # Cooldown probe discovers task-0 now gets 1/2 -> promoted back to frontier!
    cur.record_group_outcome("task-0", passes=1, attempts=2)
    assert "task-0" in cur.frontier_ids

    state_file = tmp_path / "curriculum.json"
    cur.save_state(state_file)
    cur2 = ActiveFrontierCurriculum(tasks, seed=7)
    cur2.load_state(state_file)
    assert set(cur2.frontier_ids) == set(cur.frontier_ids)
    assert set(cur2.cooldown_ids) == set(cur.cooldown_ids)


def test_gspo_trainer_end_to_end_cpu_steps(tmp_path: Path) -> None:
    cfg = GSPOConfig(
        tasks_per_step=4,
        group_size=4,
        use_prefix_dag_trainer=True,
        seed=11,
    )
    tasks = [
        RLTask(
            task_id=f"t-{i}",
            domain="swe" if i % 2 == 0 else "gcloud",
            source="unit",
            instance_id=f"i-{i}",
            prompt=f"Solve {i}",
        )
        for i in range(12)
    ]
    policy = ToyHybridPolicy(vocab_size=64, hidden_size=16, vocab_chunk_size=32)
    init_params = policy.init_params(jax.random.PRNGKey(cfg.seed))
    backend = MockRolloutBackend(
        policy, init_params, cfg, vocab_size=64, prefix_len=12, suffix_len=8, seed=cfg.seed
    )
    curriculum = ActiveFrontierCurriculum(tasks, cfg.curriculum, seed=cfg.seed)
    trainer = GSPOTrainer(
        cfg,
        policy,
        backend,
        curriculum,
        total_steps=3,
        params=init_params,
        output_dir=tmp_path,
    )

    metrics = [trainer.run_step(step) for step in range(3)]
    assert len(metrics) == 3
    assert all(m.active_groups > 0 for m in metrics)
    assert backend.weight_sync_count == 3
    assert (tmp_path / "gspo_metrics.jsonl").is_file()
    assert (tmp_path / "curriculum_state.json").is_file()
