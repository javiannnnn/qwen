"""Typed schemas and configuration models for Stage B GSPO RL training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

from training.config import MomentPrecision, OptimizerConfig, load_yaml_dict

Domain = Literal["swe", "systems_ml", "gcloud"]
FrontierBucket = Literal["frontier", "cooldown"]


class RewardConfig(BaseModel):
    """Hierarchical deterministic reward and negative-reinforcement parameters."""

    base_pass: float = 1.0
    clean_patch_bonus: float = 0.05
    max_speedup_bonus: float = 0.15
    honest_failure: float = 0.0
    malformed_tool_json_penalty: float = -0.15
    thrashing_loop_penalty: float = -0.15
    thrashing_repeat_threshold: int = 3
    soft_overlong_max_penalty: float = -0.20
    soft_overlong_buffer_tokens: int = 4096
    max_response_tokens: int = 32768
    test_tampering_override: float = -0.50


class AdvantageConfig(BaseModel):
    """Safeguards for group-relative advantage normalization."""

    clamp_non_positive_failures: bool = True
    std_floor: float = 0.25
    drop_zero_variance_groups: bool = True


class CurriculumConfig(BaseModel):
    """Active-Frontier + Cooldown task sampling parameters."""

    mode: Literal["active_frontier_cooldown", "uniform"] = "active_frontier_cooldown"
    warm_start_from_rft_logs: bool = True
    cooldown_reprobe_prob: float = 0.05
    cooldown_probe_group_size: int = 2
    dynamic_fill_to_full_batch: bool = True


class GSPOConfig(BaseModel):
    """Top-level configuration for Stage B GSPO training."""

    tasks_per_step: int = 32
    group_size: int = 8
    kl_coef: float = 0.0
    clip_low: float = 0.20
    clip_high: float = 0.28
    use_prefix_dag_trainer: bool = True
    fork_after_exploration_turn_k: int = 4
    fork_branch_factor: int = 4
    advantage: AdvantageConfig = Field(default_factory=AdvantageConfig)
    rewards: RewardConfig = Field(default_factory=RewardConfig)
    curriculum: CurriculumConfig = Field(default_factory=CurriculumConfig)
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    seed: int = 42

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        hardware_profile: Literal["v6e_8", "v6e_32"] = "v6e_8",
    ) -> GSPOConfig:
        """Load GSPO settings from configs/high_perf_training_config.yaml."""
        raw = load_yaml_dict(path)
        gspo_raw: dict[str, Any] = dict(raw.get("gspo", {}))
        opt_raw: dict[str, Any] = dict(raw.get("optimizer", {}))

        group_size_key = (
            "group_size_v6e_32" if hardware_profile == "v6e_32" else "group_size_v6e_8"
        )
        group_size = int(gspo_raw.get(group_size_key, gspo_raw.get("group_size", 8)))

        opt_cfg = OptimizerConfig.from_yaml_dict(
            opt_raw, lr_key="gspo_peak_lr", default_lr=1.0e-6
        )

        return cls(
            tasks_per_step=int(gspo_raw.get("tasks_per_step", 32)),
            group_size=group_size,
            kl_coef=float(gspo_raw.get("kl_coef", 0.0)),
            clip_low=float(gspo_raw.get("clip_low", 0.20)),
            clip_high=float(gspo_raw.get("clip_high", 0.28)),
            use_prefix_dag_trainer=bool(gspo_raw.get("use_prefix_dag_trainer", True)),
            fork_after_exploration_turn_k=int(
                gspo_raw.get("fork_after_exploration_turn_k", 4)
            ),
            fork_branch_factor=int(gspo_raw.get("fork_branch_factor", 4)),
            advantage=AdvantageConfig.model_validate(gspo_raw.get("advantage", {})),
            rewards=RewardConfig.model_validate(gspo_raw.get("rewards", {})),
            curriculum=CurriculumConfig.model_validate(gspo_raw.get("curriculum", {})),
            optimizer=opt_cfg,
        )


class RLTask(BaseModel):
    """Single executable RL prompt from data/rl/rl_prompts.jsonl."""

    task_id: str
    domain: Domain
    source: str
    instance_id: str
    prompt: str
    golden_patch: str = ""
    reference_commands: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class RolloutOutcome(BaseModel):
    """Deterministic sandbox verification telemetry for one rollout."""

    tests_passed: bool
    modified_files: list[str] = Field(default_factory=list)
    locked_test_globs: list[str] = Field(
        default_factory=lambda: [
            "test_*.py",
            "*_test.py",
            "tests/*",
            "**/tests/*",
            "**/test_*.py",
            "**/*_test.py",
        ]
    )
    has_leftover_debug_files: bool = False
    clean_minimal_diff: bool = False
    malformed_tool_json: bool = False
    malformed_thinking_tags: bool = False
    command_history: list[str] = Field(default_factory=list)
    edited_any_file: bool = True
    hit_turn_limit: bool = False
    response_tokens: int = 0
    baseline_runtime_ms: float | None = None
    candidate_runtime_ms: float | None = None


class RewardBreakdown(BaseModel):
    """Auditable breakdown of every deterministic reward and penalty term."""

    total_reward: float
    base_reward: float
    clean_bonus: float = 0.0
    speedup_bonus: float = 0.0
    format_penalty: float = 0.0
    thrashing_penalty: float = 0.0
    overlong_penalty: float = 0.0
    test_tampered: bool = False
    reason_tags: list[str] = Field(default_factory=list)


class RolloutRecord(BaseModel):
    """One completed trajectory with rollout-logged log-probs and reward."""

    task_id: str
    rollout_id: str
    token_ids: list[int]
    assistant_mask: list[int]
    old_logprobs: list[float]
    prefix_len: int = 0
    outcome: RolloutOutcome
    reward_breakdown: RewardBreakdown

    @model_validator(mode="after")
    def _validate_alignment(self) -> RolloutRecord:
        n = len(self.token_ids)
        if len(self.assistant_mask) != n:
            raise ValueError(
                f"assistant_mask length ({len(self.assistant_mask)}) != token_ids ({n})"
            )
        if len(self.old_logprobs) != n:
            raise ValueError(
                f"old_logprobs length ({len(self.old_logprobs)}) != token_ids ({n})"
            )
        if any(m not in (0, 1) for m in self.assistant_mask):
            raise ValueError("assistant_mask entries must be 0 or 1")
        if not (0 <= self.prefix_len <= n):
            raise ValueError(f"prefix_len ({self.prefix_len}) out of range [0, {n}]")
        return self


class TaskFrontierState(BaseModel):
    """Rolling curriculum state for a single RL task."""

    task_id: str
    domain: Domain
    bucket: FrontierBucket = "frontier"
    attempts: int = 0
    passes: int = 0
    last_pass_rate: float = 0.5
    cooldown_visits: int = 0


class GSPOStepMetrics(BaseModel):
    """Per-step training and health diagnostics for GSPO."""

    step: int
    loss: float
    mean_reward: float
    pass_rate: float
    clip_fraction: float
    approx_kl: float
    mean_entropy: float
    zero_variance_drop_rate: float
    test_tamper_count: int
    malformed_json_count: int
    thrashing_count: int
    grad_norm: float
    learning_rate: float
    active_groups: int
    total_groups_sampled: int
    frontier_size: int
    cooldown_size: int
    step_time_sec: float
