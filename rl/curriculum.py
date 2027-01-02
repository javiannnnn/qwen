"""Active-Frontier + Cooldown curriculum for Stage B GSPO."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from data_pipeline._io import iter_jsonl
from data_pipeline.schema import write_json_atomic
from rl.schema import CurriculumConfig, RLTask, TaskFrontierState


@dataclass(frozen=True)
class ScheduledTask:
    """Task scheduled for rollout generation along with its group size."""

    task: RLTask
    group_size: int
    is_cooldown_probe: bool


class ActiveFrontierCurriculum:
    """Prioritizes tasks with active reward variance while periodically re-probing cooldown."""

    def __init__(
        self,
        tasks: list[RLTask],
        config: CurriculumConfig | None = None,
        *,
        seed: int = 42,
    ) -> None:
        if not tasks:
            raise ValueError("ActiveFrontierCurriculum requires at least one task")
        self.config = config or CurriculumConfig()
        self.rng = random.Random(seed)
        self.tasks: dict[str, RLTask] = {t.task_id: t for t in tasks}
        self.states: dict[str, TaskFrontierState] = {
            t.task_id: TaskFrontierState(
                task_id=t.task_id, domain=t.domain, bucket="frontier"
            )
            for t in tasks
        }

    @property
    def frontier_ids(self) -> list[str]:
        return [tid for tid, st in self.states.items() if st.bucket == "frontier"]

    @property
    def cooldown_ids(self) -> list[str]:
        return [tid for tid, st in self.states.items() if st.bucket == "cooldown"]

    def warm_start_from_rft_records(
        self, records: Iterable[tuple[str, int, int]]
    ) -> dict[str, int]:
        """Seed frontier vs cooldown from Week-3 RFT (task_id, passes, attempts) logs."""
        matched = 0
        demoted = 0
        for task_id, passes, attempts in records:
            if task_id not in self.states or attempts <= 0:
                continue
            matched += 1
            self.record_group_outcome(task_id, passes=passes, attempts=attempts)
            if self.states[task_id].bucket == "cooldown":
                demoted += 1
        return {
            "matched": matched,
            "frontier": len(self.frontier_ids),
            "cooldown": len(self.cooldown_ids),
            "demoted": demoted,
        }

    def warm_start_from_jsonl(self, path: str | Path) -> dict[str, int]:
        """Load RFT pass/fail telemetry from a JSONL file."""
        records = [
            (str(row["task_id"]), int(row["passes"]), int(row["attempts"]))
            for row in iter_jsonl(path)
        ]
        return self.warm_start_from_rft_records(records)

    def sample_batch(
        self,
        num_tasks: int,
        *,
        group_size: int = 8,
    ) -> list[ScheduledTask]:
        """Sample a batch of tasks (95% frontier at group_size, 5% cooldown at G_probe)."""
        if num_tasks <= 0:
            return []

        if self.config.mode == "uniform":
            all_ids = list(self.tasks.keys())
            picks = [self.rng.choice(all_ids) for _ in range(num_tasks)]
            return [
                ScheduledTask(
                    task=self.tasks[tid], group_size=group_size, is_cooldown_probe=False
                )
                for tid in picks
            ]

        frontier = self.frontier_ids
        cooldown = self.cooldown_ids
        batch: list[ScheduledTask] = []

        for _ in range(num_tasks):
            use_cooldown = bool(cooldown) and (
                not frontier or self.rng.random() < self.config.cooldown_reprobe_prob
            )
            if use_cooldown:
                tid = self.rng.choice(cooldown)
                self.states[tid].cooldown_visits += 1
                batch.append(
                    ScheduledTask(
                        task=self.tasks[tid],
                        group_size=self.config.cooldown_probe_group_size,
                        is_cooldown_probe=True,
                    )
                )
            else:
                pool = frontier if frontier else list(self.tasks.keys())
                tid = self.rng.choice(pool)
                batch.append(
                    ScheduledTask(
                        task=self.tasks[tid],
                        group_size=group_size,
                        is_cooldown_probe=False,
                    )
                )
        return batch

    def record_group_outcome(
        self, task_id: str, *, passes: int, attempts: int
    ) -> None:
        """Promote mixed-variance tasks to frontier; demote 0/k or k/k to cooldown."""
        if task_id not in self.states or attempts <= 0:
            return
        st = self.states[task_id]
        st.attempts += attempts
        st.passes += passes
        st.last_pass_rate = passes / float(attempts)
        if 0 < passes < attempts:
            st.bucket = "frontier"
        else:
            st.bucket = "cooldown"

    def save_state(self, path: str | Path) -> None:
        """Persist curriculum state atomically to JSON."""
        payload = {
            "states": {
                tid: st.model_dump() for tid, st in sorted(self.states.items())
            }
        }
        write_json_atomic(payload, Path(path))

    def load_state(self, path: str | Path) -> None:
        """Restore persisted curriculum state for known tasks."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for tid, st_dict in raw.get("states", {}).items():
            if tid in self.states:
                self.states[tid] = TaskFrontierState.model_validate(st_dict)
