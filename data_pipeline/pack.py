"""Group-aware train/val split and cross-bucket active-capped BFD sequence packing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import xxhash

from data_pipeline.schema import PackedSequence, TokenizedTrajectory


def active_cap_for_bucket(bucket_size: int, ratio: float = 0.375, align: int = 256) -> int:
    """Compute aligned active-token capacity for a sequence-length bucket."""
    return (int(bucket_size * ratio) // align) * align


def _group_key(traj: TokenizedTrajectory) -> str:
    return traj.repo or traj.instance_id or traj.trajectory_id


def split_train_val(
    trajs: list[TokenizedTrajectory],
    val_fraction: float,
    seed: int,
) -> tuple[list[TokenizedTrajectory], list[TokenizedTrajectory]]:
    """Deterministically split trajectories into train/val with zero repository leakage."""
    if not trajs or val_fraction <= 0.0:
        return list(trajs), []

    groups = sorted({_group_key(t) for t in trajs})
    if len(groups) <= 1:
        if len(trajs) < 2:
            return list(trajs), []
        ranked_trajs = sorted(
            trajs,
            key=lambda t: (
                xxhash.xxh3_64_intdigest(f"{seed}:{t.trajectory_id}".encode("utf-8")),
                t.trajectory_id,
            ),
        )
        n_val = min(len(ranked_trajs) - 1, max(1, round(len(ranked_trajs) * val_fraction)))
        val_ids = {t.trajectory_id for t in ranked_trajs[:n_val]}
        train = [t for t in trajs if t.trajectory_id not in val_ids]
        val = [t for t in trajs if t.trajectory_id in val_ids]
        return train, val

    ranked_groups = sorted(
        groups,
        key=lambda g: (
            xxhash.xxh3_64_intdigest(f"{seed}:{g}".encode("utf-8")),
            g,
        ),
    )
    n_val_groups = min(len(ranked_groups) - 1, max(1, round(len(ranked_groups) * val_fraction)))
    val_groups = set(ranked_groups[:n_val_groups])

    train = [t for t in trajs if _group_key(t) not in val_groups]
    val = [t for t in trajs if _group_key(t) in val_groups]
    return train, val


@dataclass
class _OpenBin:
    bucket_size: int
    active_cap: int
    used_tokens: int = 0
    used_active: int = 0
    docs: list[TokenizedTrajectory] = field(default_factory=list)


def pack_cross_bucket_bfd(
    trajs: list[TokenizedTrajectory],
    split: Literal["train", "val"],
    length_buckets: list[int],
    active_cap_ratio: float,
    active_cap_align: int,
    pad_token_id: int,
    *,
    curriculum: Literal["short_to_long", "none"] = "short_to_long",
) -> tuple[list[PackedSequence], dict[str, Any]]:
    """Pack trajectories using cross-bucket Best-Fit Decreasing with dual token caps."""
    sorted_buckets = sorted(length_buckets)
    cap_by_bucket = {
        b: active_cap_for_bucket(b, ratio=active_cap_ratio, align=active_cap_align)
        for b in sorted_buckets
    }

    if not trajs:
        return [], {
            "split": split,
            "num_packs": 0,
            "num_docs": 0,
            "total_real_tokens": 0,
            "total_container_tokens": 0,
            "total_active_tokens": 0,
            "padding_waste_pct": 0.0,
            "active_token_ratio": 0.0,
            "per_bucket_counts": {str(b): 0 for b in sorted_buckets},
            "per_bucket_fill_pct": {str(b): 0.0 for b in sorted_buckets},
            "active_cap_overflows": 0,
        }

    ordered_trajs = sorted(
        trajs,
        key=lambda t: (-t.total_tokens, -t.active_tokens, t.trajectory_id),
    )

    bins: list[_OpenBin] = []
    for traj in ordered_trajs:
        best_bin: _OpenBin | None = None
        best_slack: tuple[int, int] | None = None

        for candidate in bins:
            rem_total = candidate.bucket_size - candidate.used_tokens - traj.total_tokens
            rem_active = candidate.active_cap - candidate.used_active - traj.active_tokens
            if rem_total >= 0 and rem_active >= 0:
                key = (rem_total, candidate.bucket_size)
                if best_slack is None or key < best_slack:
                    best_slack = key
                    best_bin = candidate

        if best_bin is None:
            chosen_bucket: int | None = None
            for b in sorted_buckets:
                if traj.total_tokens <= b and traj.active_tokens <= cap_by_bucket[b]:
                    chosen_bucket = b
                    break
            if chosen_bucket is None:
                raise ValueError(
                    f"Trajectory '{traj.trajectory_id}' (total={traj.total_tokens}, "
                    f"active={traj.active_tokens}) exceeds all length buckets {sorted_buckets}"
                )
            best_bin = _OpenBin(bucket_size=chosen_bucket, active_cap=cap_by_bucket[chosen_bucket])
            bins.append(best_bin)

        best_bin.docs.append(traj)
        best_bin.used_tokens += traj.total_tokens
        best_bin.used_active += traj.active_tokens

    if curriculum == "short_to_long":
        bins.sort(key=lambda b: (b.bucket_size, -b.used_tokens))

    packs: list[PackedSequence] = []
    overflows = 0
    per_bucket_counts = {str(b): 0 for b in sorted_buckets}
    per_bucket_real_tokens = {str(b): 0 for b in sorted_buckets}

    for idx, b in enumerate(bins):
        if b.used_active > b.active_cap or b.used_tokens > b.bucket_size:
            overflows += 1

        input_ids: list[int] = []
        loss_mask: list[int] = []
        segment_ids: list[int] = []
        position_ids: list[int] = []
        doc_ids: list[str] = []

        for doc_idx, doc in enumerate(b.docs, start=1):
            input_ids.extend(doc.input_ids)
            loss_mask.extend(doc.loss_mask)
            segment_ids.extend([doc_idx] * doc.total_tokens)
            position_ids.extend(range(doc.total_tokens))
            doc_ids.append(doc.trajectory_id)

        pad_len = b.bucket_size - b.used_tokens
        if pad_len > 0:
            input_ids.extend([pad_token_id] * pad_len)
            loss_mask.extend([0] * pad_len)
            segment_ids.extend([0] * pad_len)
            position_ids.extend([0] * pad_len)

        labels = [tok if m == 1 else -100 for tok, m in zip(input_ids, loss_mask)]

        packs.append(
            PackedSequence(
                pack_id=f"{split}_{b.bucket_size}_{idx:06d}",
                split=split,
                bucket_size=b.bucket_size,
                input_ids=input_ids,
                labels=labels,
                loss_mask=loss_mask,
                segment_ids=segment_ids,
                position_ids=position_ids,
                total_real_tokens=b.used_tokens,
                active_tokens=b.used_active,
                num_docs=len(b.docs),
                doc_ids=doc_ids,
            )
        )

        key = str(b.bucket_size)
        per_bucket_counts[key] += 1
        per_bucket_real_tokens[key] += b.used_tokens

    total_real_tokens = sum(p.total_real_tokens for p in packs)
    total_container_tokens = sum(p.bucket_size for p in packs)
    total_active_tokens = sum(p.active_tokens for p in packs)
    padding_waste_pct = (
        100.0 * (total_container_tokens - total_real_tokens) / total_container_tokens
        if total_container_tokens
        else 0.0
    )
    per_bucket_fill_pct = {
        str(b): (
            100.0 * per_bucket_real_tokens[str(b)] / (per_bucket_counts[str(b)] * b)
            if per_bucket_counts[str(b)] > 0
            else 0.0
        )
        for b in sorted_buckets
    }

    metrics: dict[str, Any] = {
        "split": split,
        "num_packs": len(packs),
        "num_docs": sum(p.num_docs for p in packs),
        "total_real_tokens": total_real_tokens,
        "total_container_tokens": total_container_tokens,
        "total_active_tokens": total_active_tokens,
        "padding_waste_pct": round(padding_waste_pct, 4),
        "active_token_ratio": (
            round(total_active_tokens / total_real_tokens, 6) if total_real_tokens else 0.0
        ),
        "per_bucket_counts": per_bucket_counts,
        "per_bucket_fill_pct": {k: round(v, 4) for k, v in per_bucket_fill_pct.items()},
        "active_cap_overflows": overflows,
    }
    return packs, metrics
