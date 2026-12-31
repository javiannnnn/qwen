from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 248_320
    hidden_size: int = 4096
    intermediate_size: int = 12_288
    num_hidden_layers: int = 32
    attn_q_heads: int = 16
    attn_kv_heads: int = 4
    attn_head_dim: int = 256
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1_000_000.0
    gdn_k_heads: int = 16
    gdn_v_heads: int = 32
    gdn_head_dim: int = 128
    gdn_conv_kernel: int = 4
    gdn_chunk_size: int = 256
    remat_policy: Literal["none", "selective", "full"] = "selective"
    quantization_mode: Literal["bf16", "aqt_int8_fwd", "aqt_int8_fwdbwd"] = "bf16"
    cce_token_chunk_size: int = 1024
    cce_vocab_chunk_size: int = 16_384
    cce_active_cap_ratio: float = 0.375
    rms_norm_eps: float = 1e-6

    def is_full_attention_layer(self, layer_idx: int) -> bool:
        return (layer_idx % 4) == 3

    def active_capacity(self, seq_len: int, align: int = 256) -> int:
        raw = max(align, int(seq_len * self.cce_active_cap_ratio))
        aligned = (raw // align) * align
        return min(seq_len, max(align, aligned))

    @classmethod
    def smoke_v6e1(cls) -> ModelConfig:
        """Exact Qwen3.5-9B width (4096/12288) 4-layer 3:1 superblock for true v6e-1 MFU measurement."""
        return cls(
            vocab_size=248_320,
            hidden_size=4096,
            intermediate_size=12_288,
            num_hidden_layers=4,
            attn_q_heads=16,
            attn_kv_heads=4,
            attn_head_dim=256,
            gdn_k_heads=16,
            gdn_v_heads=32,
            gdn_head_dim=128,
            gdn_chunk_size=64,
            remat_policy="full",
            quantization_mode="aqt_int8_fwd",
            cce_token_chunk_size=1024,
            cce_vocab_chunk_size=32_768,
        )

    @classmethod
    def tiny_unit(cls) -> ModelConfig:
        """Tiny CPU-fast config preserving 3:1 hybrid GDN/Full-Attn structure."""
        return cls(
            vocab_size=2048,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=4,
            attn_q_heads=4,
            attn_kv_heads=2,
            attn_head_dim=32,
            gdn_k_heads=2,
            gdn_v_heads=4,
            gdn_head_dim=32,
            gdn_chunk_size=16,
            remat_policy="none",
            quantization_mode="bf16",
            cce_token_chunk_size=32,
            cce_vocab_chunk_size=256,
        )


@dataclass(frozen=True)
class OptimizerConfig:
    peak_lr: float = 7.0e-6
    warmup_fraction: float = 0.05
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    b1: float = 0.9
    b2: float = 0.95
    eps: float = 1e-8
    moment_precision: Literal["bf16_m_fp32_v", "int8_blockwise_mv"] = "bf16_m_fp32_v"


@dataclass(frozen=True)
class LoRAConfig:
    enabled: bool = False
    rank: int = 64
    alpha: float = 128.0

    @property
    def scale(self) -> float:
        return self.alpha / float(self.rank)


@dataclass(frozen=True)
class EntropyBreakerConfig:
    entropy_floor_nats: float = 0.12
    max_relative_drop: float = 0.50
    patience_steps: int = 20
    fallback_kl_coef: float = 0.005
    lr_decay_factor: float = 0.5


@dataclass(frozen=True)
class GSPOConfig:
    tasks_per_step: int = 32
    group_size_initial: int = 4
    group_size_expanded: int = 8
    buffered_steps_per_swap: int = 4
    ppo_epochs_per_buffer: int = 2
    max_staleness_steps: int = 2
    kl_coef: float = 0.0
    clip_low: float = 0.20
    clip_high: float = 0.28
    center_advantage_without_std: bool = True
    mask_timeout_trajectories: bool = True
    max_logprob_gap_nats: float = 0.50
    partial_credit_weight: float = 0.30
    full_pass_weight: float = 0.70
    gspo_peak_lr: float = 1.0e-6
    cooldown_reprobe_prob: float = 0.05
    cooldown_probe_group_size: int = 2
    early_max_tokens: int = 12_288
    late_max_tokens: int = 32_768
    ramp_after_step: int = 150
    entropy_breaker: EntropyBreakerConfig = field(default_factory=EntropyBreakerConfig)
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass(frozen=True)
class TrainingConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    gspo: GSPOConfig = field(default_factory=GSPOConfig)
    length_buckets: tuple[int, ...] = (16_384, 32_768, 65_536, 131_072)
    global_tokens_per_step: int = 1_048_576


def load_training_config(path: str | Path) -> TrainingConfig:
    raw: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    m = raw.get("model", {})
    k = raw.get("kernels_and_numerics", {})
    opt = raw.get("optimizer", {})
    g = raw.get("gspo", {})
    eb = g.get("entropy_circuit_breaker", {})
    lora_raw = g.get("lora", {})
    curr = g.get("curriculum", {})
    len_curr = g.get("rollout_length_curriculum", {})
    dp = raw.get("data_pipeline", {})

    model_cfg = ModelConfig(
        vocab_size=int(m.get("vocab_size", 248_320)),
        hidden_size=int(m.get("hidden_size", 4096)),
        intermediate_size=int(m.get("intermediate_size", 12_288)),
        num_hidden_layers=int(m.get("num_hidden_layers", 32)),
        attn_q_heads=int(m.get("attn_q_heads", 16)),
        attn_kv_heads=int(m.get("attn_kv_heads", 4)),
        attn_head_dim=int(m.get("attn_head_dim", 256)),
        partial_rotary_factor=float(m.get("partial_rotary_factor", 0.25)),
        gdn_k_heads=int(m.get("gdn_k_heads", 16)),
        gdn_v_heads=int(m.get("gdn_v_heads", 32)),
        gdn_head_dim=int(m.get("gdn_head_dim", 128)),
        gdn_conv_kernel=int(m.get("gdn_conv_kernel", 4)),
        cce_token_chunk_size=int(k.get("cce_token_chunk_size", 1024)),
        cce_vocab_chunk_size=int(k.get("cce_vocab_chunk_size", 16_384)),
        cce_active_cap_ratio=float(k.get("cce_active_cap_ratio", 0.375)),
    )

    opt_cfg = OptimizerConfig(
        peak_lr=float(opt.get("sft_peak_lr", 7.0e-6)),
        warmup_fraction=float(opt.get("warmup_fraction", 0.05)),
        weight_decay=float(opt.get("weight_decay", 0.01)),
        grad_clip_norm=float(opt.get("grad_clip_norm", 1.0)),
        moment_precision=opt.get("moment_precision_v6e_default", "bf16_m_fp32_v"),
    )

    gspo_cfg = GSPOConfig(
        tasks_per_step=int(g.get("tasks_per_step", 32)),
        group_size_initial=int(g.get("group_size_initial", 4)),
        group_size_expanded=int(g.get("group_size_v6e_8", 8)),
        buffered_steps_per_swap=int(g.get("buffered_steps_per_swap", 4)),
        ppo_epochs_per_buffer=int(g.get("ppo_epochs_per_buffer", 2)),
        max_staleness_steps=int(g.get("max_staleness_steps", 2)),
        kl_coef=float(g.get("kl_coef", 0.0)),
        clip_low=float(g.get("clip_low", 0.20)),
        clip_high=float(g.get("clip_high", 0.28)),
        center_advantage_without_std=bool(g.get("center_advantage_without_std", True)),
        mask_timeout_trajectories=bool(g.get("mask_timeout_trajectories", True)),
        max_logprob_gap_nats=float(g.get("max_logprob_gap_nats", 0.50)),
        partial_credit_weight=float(g.get("partial_credit_weight", 0.30)),
        full_pass_weight=float(g.get("full_pass_weight", 0.70)),
        gspo_peak_lr=float(opt.get("gspo_peak_lr", 1.0e-6)),
        cooldown_reprobe_prob=float(curr.get("cooldown_reprobe_prob", 0.05)),
        cooldown_probe_group_size=int(curr.get("cooldown_probe_group_size", 2)),
        early_max_tokens=int(len_curr.get("early_max_tokens", 12_288)),
        late_max_tokens=int(len_curr.get("late_max_tokens", 32_768)),
        ramp_after_step=int(len_curr.get("ramp_after_step", 150)),
        entropy_breaker=EntropyBreakerConfig(
            entropy_floor_nats=float(eb.get("entropy_floor_nats", 0.12)),
            max_relative_drop=float(eb.get("max_relative_drop", 0.50)),
            patience_steps=int(eb.get("patience_steps", 20)),
            fallback_kl_coef=float(eb.get("fallback_kl_coef", 0.005)),
            lr_decay_factor=float(eb.get("lr_decay_factor", 0.5)),
        ),
        lora=LoRAConfig(
            enabled=bool(lora_raw.get("enabled", False)),
            rank=int(lora_raw.get("canary_rank", 64)),
            alpha=float(lora_raw.get("canary_alpha", 128.0)),
        ),
    )

    return TrainingConfig(
        model=model_cfg,
        optimizer=opt_cfg,
        gspo=gspo_cfg,
        length_buckets=tuple(int(x) for x in dp.get("length_buckets", [16384, 32768, 65536, 131072])),
        global_tokens_per_step=int(dp.get("global_tokens_per_step", 1_048_576)),
    )
