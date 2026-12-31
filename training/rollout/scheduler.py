from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import random
from typing import Sequence

import jax.numpy as jnp
import numpy as np

from training.config import GSPOConfig
from training.gspo import PackedGSPOBatch


class TaskState(str, Enum):
    FRONTIER = "frontier"
    TOO_HARD_COOLDOWN = "too_hard_cooldown"
    MASTERED_COOLDOWN = "mastered_cooldown"


@dataclass
class TaskRecord:
    task_id: str
    state: TaskState = TaskState.FRONTIER
    pass_rate: float = 0.5
    attempts: int = 0
    passes: int = 0


@dataclass(frozen=True)
class RolloutOutcome:
    task_id: str
    rollout_id: str
    policy_version: int
    token_ids: tuple[int, ...]
    assistant_mask: tuple[int, ...]
    old_logprobs: tuple[float, ...]
    passed_tests: int = 0
    total_tests: int = 1
    all_passed: bool = False
    malformed_tool_json: bool = False
    timed_out: bool = False


@dataclass(frozen=True)
class RolloutSlot:
    slot_id: int
    task_id: str
    rollout_id: str
    policy_version: int
    target_group_size: int


@dataclass(frozen=True)
class CompletedGroup:
    task_id: str
    policy_version: int
    outcomes: tuple[RolloutOutcome, ...]
    rewards: tuple[float, ...]
    advantages: tuple[float, ...]


def compute_deterministic_reward(outcome: RolloutOutcome, cfg: GSPOConfig) -> float:
    """Continuous deterministic test credit + full-pass bonus, breaking 0/8 reward ties."""
    if outcome.malformed_tool_json:
        return -0.1
    if outcome.timed_out:
        return 0.0
    test_ratio = (
        min(1.0, max(0.0, outcome.passed_tests / float(outcome.total_tests)))
        if outcome.total_tests > 0
        else (1.0 if outcome.all_passed else 0.0)
    )
    full = 1.0 if outcome.all_passed else 0.0
    return cfg.partial_credit_weight * test_ratio + cfg.full_pass_weight * full


class ActiveFrontierScheduler:
    """Three-state task curriculum with RFT warm-start and medium-first ordering."""

    def __init__(self, task_ids: Sequence[str], cfg: GSPOConfig, seed: int = 0) -> None:
        self.cfg = cfg
        self._rng = random.Random(seed)
        self.tasks: dict[str, TaskRecord] = {tid: TaskRecord(task_id=tid) for tid in task_ids}
        self._frontier_queue: deque[str] = deque(task_ids)
        self._too_hard: list[str] = []
        self._mastered: list[str] = []

    def warm_start_from_rft(self, rft_stats: dict[str, tuple[int, int]]) -> None:
        """Initialize Frontier vs Cooldown states from Week-3 RFT (passes, attempts) logs."""
        frontier: list[TaskRecord] = []
        self._too_hard.clear()
        self._mastered.clear()

        for tid, rec in self.tasks.items():
            passes, attempts = rft_stats.get(tid, (1, 2))
            rec.passes = passes
            rec.attempts = attempts
            rec.pass_rate = passes / float(max(attempts, 1))
            if attempts > 0 and passes == 0:
                rec.state = TaskState.TOO_HARD_COOLDOWN
                self._too_hard.append(tid)
            elif attempts > 0 and passes == attempts:
                rec.state = TaskState.MASTERED_COOLDOWN
                self._mastered.append(tid)
            else:
                rec.state = TaskState.FRONTIER
                frontier.append(rec)

        # Medium-difficulty-first ordering: prioritize pass_rate closest to 0.50 (0.3 to 0.7 band)
        frontier.sort(key=lambda r: (abs(r.pass_rate - 0.5), r.task_id))
        self._frontier_queue = deque(r.task_id for r in frontier)

    def next_task(self) -> tuple[str, int]:
        """Return (task_id, initial_group_size) drawing 95% Frontier and 5% Cooldown probes."""
        probe_cooldown = (
            bool(self._too_hard)
            and (not self._frontier_queue or self._rng.random() < self.cfg.cooldown_reprobe_prob)
        )
        if probe_cooldown:
            tid = self._rng.choice(self._too_hard)
            return tid, self.cfg.cooldown_probe_group_size

        if self._frontier_queue:
            tid = self._frontier_queue.popleft()
            self._frontier_queue.append(tid)
            return tid, self.cfg.group_size_initial

        if self._mastered:
            tid = self._rng.choice(self._mastered)
            return tid, self.cfg.cooldown_probe_group_size

        raise RuntimeError("ActiveFrontierScheduler has no tasks.")

    def update_from_rewards(self, task_id: str, rewards: Sequence[float]) -> None:
        """Promote or demote task state based on observed reward variance."""
        rec = self.tasks[task_id]
        n = len(rewards)
        if n == 0:
            return

        full_passes = sum(1 for r in rewards if r >= 0.999)
        has_variance = (max(rewards) - min(rewards)) > 1e-6

        rec.attempts += n
        rec.passes += full_passes
        rec.pass_rate = full_passes / float(n)

        if has_variance:
            self._move_state(task_id, TaskState.FRONTIER)
        elif max(rewards) <= 1e-6:
            self._move_state(task_id, TaskState.TOO_HARD_COOLDOWN)
        else:
            self._move_state(task_id, TaskState.MASTERED_COOLDOWN)

    def _move_state(self, task_id: str, target: TaskState) -> None:
        rec = self.tasks[task_id]
        if rec.state == target:
            return
        if task_id in self._too_hard:
            self._too_hard.remove(task_id)
        if task_id in self._mastered:
            self._mastered.remove(task_id)
        if task_id in self._frontier_queue:
            self._frontier_queue.remove(task_id)

        rec.state = target
        if target == TaskState.FRONTIER:
            self._frontier_queue.append(task_id)
        elif target == TaskState.TOO_HARD_COOLDOWN:
            self._too_hard.append(task_id)
        else:
            self._mastered.append(task_id)

    def state_counts(self) -> dict[str, int]:
        return {
            TaskState.FRONTIER.value: len(self._frontier_queue),
            TaskState.TOO_HARD_COOLDOWN.value: len(self._too_hard),
            TaskState.MASTERED_COOLDOWN.value: len(self._mastered),
        }


@dataclass
class _TaskBucket:
    task_id: str
    policy_version: int
    target_size: int
    expanded: bool = False
    outcomes: list[RolloutOutcome] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)


class CircularRolloutQueue:
    """Fixed-capacity async rollout slot pool with FCFS grading and bounded staleness."""

    def __init__(
        self,
        scheduler: ActiveFrontierScheduler,
        cfg: GSPOConfig,
        max_active_slots: int = 48,
    ) -> None:
        self.scheduler = scheduler
        self.cfg = cfg
        self.max_active_slots = max_active_slots
        self.current_policy_version = 0

        self._free_slots: deque[int] = deque(range(max_active_slots))
        self._active_slots: dict[int, RolloutSlot] = {}
        self._pending_launch: deque[tuple[str, int, int]] = deque()
        self._buckets: dict[tuple[str, int], _TaskBucket] = {}
        self._ready_groups: deque[CompletedGroup] = deque()
        self._rollout_seq = 0

        self.dropped_zero_var_groups = 0
        self.dropped_stale_groups = 0
        self.early_stopped_groups = 0
        self.expanded_groups = 0

    def set_policy_version(self, version: int) -> None:
        self.current_policy_version = version
        # Prune ready groups that exceeded bounded off-policy staleness
        kept: deque[CompletedGroup] = deque()
        for grp in self._ready_groups:
            if (version - grp.policy_version) <= self.cfg.max_staleness_steps:
                kept.append(grp)
            else:
                self.dropped_stale_groups += 1
        self._ready_groups = kept

    def refill_slots(self) -> list[RolloutSlot]:
        """Refill every free slot immediately so decode occupancy stays at 100%."""
        launched: list[RolloutSlot] = []
        max_attempts = max(len(self.scheduler.tasks), 1)
        attempts = 0
        while self._free_slots:
            if not self._pending_launch:
                if attempts >= max_attempts:
                    break
                attempts += 1
                task_id, init_g = self.scheduler.next_task()
                key = (task_id, self.current_policy_version)
                if key not in self._buckets:
                    self._buckets[key] = _TaskBucket(
                        task_id=task_id,
                        policy_version=self.current_policy_version,
                        target_size=init_g,
                    )
                    for _ in range(init_g):
                        self._pending_launch.append((task_id, self.current_policy_version, init_g))
                    attempts = 0
                else:
                    continue

            task_id, pol_ver, target_g = self._pending_launch.popleft()
            slot_id = self._free_slots.popleft()
            self._rollout_seq += 1
            slot = RolloutSlot(
                slot_id=slot_id,
                task_id=task_id,
                rollout_id=f"{task_id}_v{pol_ver}_{self._rollout_seq}",
                policy_version=pol_ver,
                target_group_size=target_g,
            )
            self._active_slots[slot_id] = slot
            launched.append(slot)
        return launched

    def complete_slot(self, slot_id: int, outcome: RolloutOutcome) -> list[RolloutSlot]:
        """Grade a finished rollout FCFS, update its task bucket, and immediately refill the slot."""
        slot = self._active_slots.pop(slot_id)
        self._free_slots.append(slot_id)

        key = (slot.task_id, slot.policy_version)
        bucket = self._buckets.get(key)
        if bucket is None:
            return self.refill_slots()

        reward = compute_deterministic_reward(outcome, self.cfg)
        bucket.outcomes.append(outcome)
        bucket.rewards.append(reward)

        if len(bucket.outcomes) >= bucket.target_size:
            self._finalize_or_expand_bucket(key, bucket)

        return self.refill_slots()

    def _finalize_or_expand_bucket(self, key: tuple[str, int], bucket: _TaskBucket) -> None:
        rewards = bucket.rewards
        has_variance = (max(rewards) - min(rewards)) > 1e-6

        # Two-stage adaptive G=4 -> 8 expansion for frontier tasks
        if (
            not bucket.expanded
            and bucket.target_size == self.cfg.group_size_initial
            and self.cfg.group_size_expanded > self.cfg.group_size_initial
        ):
            if has_variance:
                extra = self.cfg.group_size_expanded - bucket.target_size
                bucket.target_size = self.cfg.group_size_expanded
                bucket.expanded = True
                self.expanded_groups += 1
                for _ in range(extra):
                    self._pending_launch.appendleft((bucket.task_id, bucket.policy_version, bucket.target_size))
                return
            self.early_stopped_groups += 1

        self._buckets.pop(key, None)
        self.scheduler.update_from_rewards(bucket.task_id, rewards)

        if (self.current_policy_version - bucket.policy_version) > self.cfg.max_staleness_steps:
            self.dropped_stale_groups += 1
            return

        if not has_variance:
            self.dropped_zero_var_groups += 1
            return

        mean_r = sum(rewards) / float(len(rewards))
        if self.cfg.center_advantage_without_std:
            advantages = tuple(r - mean_r for r in rewards)
        else:
            var = sum((r - mean_r) ** 2 for r in rewards) / float(len(rewards))
            denom = max(var ** 0.5, 0.25)
            advantages = tuple((r - mean_r) / denom for r in rewards)

        self._ready_groups.append(
            CompletedGroup(
                task_id=bucket.task_id,
                policy_version=bucket.policy_version,
                outcomes=tuple(bucket.outcomes),
                rewards=tuple(rewards),
                advantages=advantages,
            )
        )

    @property
    def ready_group_count(self) -> int:
        return len(self._ready_groups)

    def pop_ready_batch(self, tasks_per_step: int | None = None) -> list[CompletedGroup] | None:
        """Dynamic batch filling: return exactly tasks_per_step non-zero-variance groups or None."""
        needed = tasks_per_step if tasks_per_step is not None else self.cfg.tasks_per_step
        if len(self._ready_groups) < needed:
            return None
        return [self._ready_groups.popleft() for _ in range(needed)]


def pack_groups_to_gspo_batch(
    groups: Sequence[CompletedGroup],
    seq_len: int,
    pad_token_id: int = 0,
    mask_timeouts: bool = True,
) -> PackedGSPOBatch:
    """Pack variable-length GSPO trajectories into static [B, seq_len] containers with segment_ids."""
    items: list[tuple[RolloutOutcome, float]] = []
    for g in groups:
        for outcome, adv in zip(g.outcomes, g.advantages):
            items.append((outcome, adv))

    items.sort(key=lambda x: -len(x[0].token_ids))

    bins: list[list[tuple[RolloutOutcome, float]]] = []
    bin_used: list[int] = []

    for item in items:
        t_len = min(len(item[0].token_ids), seq_len)
        best_idx = -1
        best_rem = seq_len + 1
        for idx, used in enumerate(bin_used):
            rem = seq_len - used - t_len
            if 0 <= rem < best_rem:
                best_rem = rem
                best_idx = idx
        if best_idx >= 0:
            bins[best_idx].append(item)
            bin_used[best_idx] += t_len
        else:
            bins.append([item])
            bin_used.append(t_len)

    bsz = max(len(bins), 1)
    input_ids = np.full((bsz, seq_len), pad_token_id, dtype=np.int32)
    targets = np.full((bsz, seq_len), -100, dtype=np.int32)
    assistant_mask = np.zeros((bsz, seq_len), dtype=np.int32)
    segment_ids = np.zeros((bsz, seq_len), dtype=np.int32)
    position_ids = np.zeros((bsz, seq_len), dtype=np.int32)
    old_logprobs = np.zeros((bsz, seq_len), dtype=np.float32)
    advantages = np.zeros((bsz, seq_len), dtype=np.float32)
    valid_seq_mask = np.zeros((bsz, seq_len), dtype=np.int32)

    for b_idx, bin_items in enumerate(bins):
        cursor = 0
        for seg_idx, (out, adv) in enumerate(bin_items, start=1):
            t_len = min(len(out.token_ids), seq_len - cursor)
            if t_len <= 1:
                continue
            toks = np.asarray(out.token_ids[:t_len], dtype=np.int32)
            amask = np.asarray(out.assistant_mask[:t_len], dtype=np.int32)
            olp = np.asarray(out.old_logprobs[:t_len], dtype=np.float32)

            input_ids[b_idx, cursor : cursor + t_len] = toks
            # Next-token shift within document boundary
            targets[b_idx, cursor : cursor + t_len - 1] = toks[1:]
            targets[b_idx, cursor + t_len - 1] = -100

            shift_mask = np.zeros(t_len, dtype=np.int32)
            shift_mask[:-1] = amask[1:]
            assistant_mask[b_idx, cursor : cursor + t_len] = shift_mask

            segment_ids[b_idx, cursor : cursor + t_len] = seg_idx
            position_ids[b_idx, cursor : cursor + t_len] = np.arange(t_len, dtype=np.int32)
            old_logprobs[b_idx, cursor : cursor + t_len - 1] = olp[1:]
            advantages[b_idx, cursor : cursor + t_len] = float(adv)

            seq_ok = 0 if (mask_timeouts and out.timed_out) else 1
            valid_seq_mask[b_idx, cursor : cursor + t_len] = seq_ok
            cursor += t_len

    return PackedGSPOBatch(
        input_ids=jnp.asarray(input_ids),
        targets=jnp.asarray(targets),
        assistant_mask=jnp.asarray(assistant_mask),
        segment_ids=jnp.asarray(segment_ids),
        position_ids=jnp.asarray(position_ids),
        old_logprobs=jnp.asarray(old_logprobs),
        advantages=jnp.asarray(advantages),
        valid_seq_mask=jnp.asarray(valid_seq_mask),
    )
