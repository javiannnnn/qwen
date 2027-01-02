"""Stage A full-parameter SFT package for MiMo-V2.6-Distill-Qwen-9B."""

from __future__ import annotations

from typing import Any

from sft.ac_cce import ac_cce_loss_and_entropy, compact_active_tokens
from sft.dataloader import (
    BucketCurriculumScheduler,
    PackedParquetDataset,
    StreamingPackedDataset,
    open_packed_dataset,
    packs_to_batch,
)
from sft.schema import (
    BucketScheduleEntry,
    CanaryReport,
    PackedBatch,
    SFTConfig,
    SFTStepMetrics,
)

_TRAIN_SFT_EXPORTS = {
    "SFTModelAdapter",
    "SFTTrainer",
    "ToySegmentHybridModel",
    "run_canary_parity",
}


def __getattr__(name: str) -> Any:
    if name in _TRAIN_SFT_EXPORTS:
        from sft import train_sft

        return getattr(train_sft, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BucketCurriculumScheduler",
    "BucketScheduleEntry",
    "CanaryReport",
    "PackedBatch",
    "PackedParquetDataset",
    "SFTConfig",
    "SFTModelAdapter",
    "SFTStepMetrics",
    "SFTTrainer",
    "StreamingPackedDataset",
    "ToySegmentHybridModel",
    "ac_cce_loss_and_entropy",
    "compact_active_tokens",
    "open_packed_dataset",
    "packs_to_batch",
    "run_canary_parity",
]
