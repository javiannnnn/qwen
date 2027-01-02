"""Group-aware train/val split and cross-bucket active-capped BFD sequence packing."""

from __future__ import annotations

import bisect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Generic, Literal, TypeVar

import xxhash

from data_pipeline.schema import PackedSequence, TokenizedTrajectory

T = TypeVar("T")


def active_cap_for_bucket(bucket_size: int, ratio: float = 0.375, align: int = 256) -> int:
    """Compute aligned active-token capacity for a sequence-length bucket."""
    return (int(bucket_size * ratio) // align) * align


def _group_key(traj: TokenizedTrajectory) -> str:
    return traj.repo or traj.instance_id or traj.trajectory_id


def split_by_group(
    items: Sequence[T],
    *,
    group_key_fn: Callable[[T], str],
    item_id_fn: Callable[[T], str],
    val_fraction: float,
    seed: int,
) -> tuple[list[T], list[T]]:
    """Deterministically split items into train/val with zero group leakage and single-group fallback."""
    if not items or val_fraction <= 0.0:
        return list(items), []

    groups = sorted({group_key_fn(x) for x in items})
    if len(groups) <= 1:
        if len(items) < 2:
            return list(items), []
        ranked_items = sorted(
            items,
            key=lambda x: (
                xxhash.xxh3_64_intdigest(f"{seed}:{item_id_fn(x)}".encode("utf-8")),
                item_id_fn(x),
            ),
        )
        n_val = min(len(ranked_items) - 1, max(1, round(len(ranked_items) * val_fraction)))
        val_ids = {item_id_fn(x) for x in ranked_items[:n_val]}
        return (
            [x for x in items if item_id_fn(x) not in val_ids],
            [x for x in items if item_id_fn(x) in val_ids],
        )

    ranked_groups = sorted(
        groups,
        key=lambda g: (
            xxhash.xxh3_64_intdigest(f"{seed}:{g}".encode("utf-8")),
            g,
        ),
    )
    n_val_groups = min(len(ranked_groups) - 1, max(1, round(len(ranked_groups) * val_fraction)))
    val_groups = set(ranked_groups[:n_val_groups])
    return (
        [x for x in items if group_key_fn(x) not in val_groups],
        [x for x in items if group_key_fn(x) in val_groups],
    )


def split_train_val(
    trajs: list[TokenizedTrajectory],
    val_fraction: float,
    seed: int,
) -> tuple[list[TokenizedTrajectory], list[TokenizedTrajectory]]:
    """Deterministically split trajectories into train/val with zero repository leakage."""
    return split_by_group(
        trajs,
        group_key_fn=_group_key,
        item_id_fn=lambda t: t.trajectory_id,
        val_fraction=val_fraction,
        seed=seed,
    )


@dataclass
class PackBin(Generic[T]):
    """Mutable BFD bin tracking remaining total and active token capacities."""

    bucket_size: int
    active_cap: int
    bin_id: int = 0
    used_tokens: int = 0
    used_active: int = 0
    docs: list[T] = field(default_factory=list)

    @property
    def rem_total(self) -> int:
        return self.bucket_size - self.used_tokens

    @property
    def rem_active(self) -> int:
        return self.active_cap - self.used_active


def assign_bfd_bins(
    items: Sequence[T],
    *,
    total_tokens_fn: Callable[[T], int],
    active_tokens_fn: Callable[[T], int],
    item_id_fn: Callable[[T], str],
    length_buckets: list[int],
    active_cap_ratio: float,
    active_cap_align: int,
    curriculum: str = "short_to_long",
) -> list[PackBin[T]]:
    """Assign items to cross-bucket BFD bins using a remaining-capacity sorted index."""
    sorted_buckets = sorted(length_buckets)
    cap_by_bucket = {
        b: active_cap_for_bucket(b, ratio=active_cap_ratio, align=active_cap_align)
        for b in sorted_buckets
    }
    ordered = sorted(
        items,
        key=lambda x: (-total_tokens_fn(x), -active_tokens_fn(x), item_id_fn(x)),
    )

    open_keys: list[tuple[int, int, int]] = []
    open_bins: list[PackBin[T]] = []
    all_bins: list[PackBin[T]] = []

    for doc in ordered:
        doc_tot = total_tokens_fn(doc)
        doc_act = active_tokens_fn(doc)

        idx = bisect.bisect_left(open_keys, (doc_tot, 0, 0))
        match_idx: int | None = None
        while idx < len(open_bins):
            if open_bins[idx].rem_active >= doc_act:
                match_idx = idx
                break
            idx += 1

        if match_idx is not None:
            open_keys.pop(match_idx)
            best_bin = open_bins.pop(match_idx)
        else:
            chosen = next(
                (b for b in sorted_buckets if doc_tot <= b and doc_act <= cap_by_bucket[b]),
                None,
            )
            if chosen is None:
                raise ValueError(
                    f"Trajectory '{item_id_fn(doc)}' (total={doc_tot}, active={doc_act}) "
                    f"exceeds all length buckets {sorted_buckets}"
                )
            best_bin = PackBin(
                bucket_size=chosen,
                active_cap=cap_by_bucket[chosen],
                bin_id=len(all_bins),
            )
            all_bins.append(best_bin)

        best_bin.docs.append(doc)
        best_bin.used_tokens += doc_tot
        best_bin.used_active += doc_act

        if best_bin.rem_total > 0 and best_bin.rem_active > 0:
            new_key = (best_bin.rem_total, best_bin.bucket_size, best_bin.bin_id)
            ins = bisect.bisect_left(open_keys, new_key)
            open_keys.insert(ins, new_key)
            open_bins.insert(ins, best_bin)

    if curriculum == "short_to_long":
        all_bins.sort(key=lambda b: (b.bucket_size, -b.used_tokens))
    return all_bins


def summarize_pack_metrics(
    split: Literal["train", "val"],
    sorted_buckets: list[int],
    *,
    num_packs: int,
    num_docs: int,
    total_real_tokens: int,
    total_container_tokens: int,
    total_active_tokens: int,
    per_bucket_counts: dict[str, int],
    per_bucket_real_tokens: dict[str, int],
    overflows: int,
) -> dict[str, Any]:
    """Compute standardized packing fill, padding waste, and active-token summary metrics."""
    padding_waste_pct = (
        100.0 * (total_container_tokens - total_real_tokens) / total_container_tokens
        if total_container_tokens
        else 0.0
    )
    per_bucket_fill_pct = {
        str(b): round(
            100.0 * per_bucket_real_tokens[str(b)] / (per_bucket_counts[str(b)] * b)
            if per_bucket_counts[str(b)] > 0
            else 0.0,
            4,
        )
        for b in sorted_buckets
    }
    return {
        "split": split,
        "num_packs": num_packs,
        "num_docs": num_docs,
        "total_real_tokens": total_real_tokens,
        "total_container_tokens": total_container_tokens,
        "total_active_tokens": total_active_tokens,
        "padding_waste_pct": round(padding_waste_pct, 4),
        "active_token_ratio": (
            round(total_active_tokens / total_real_tokens, 6) if total_real_tokens else 0.0
        ),
        "per_bucket_counts": per_bucket_counts,
        "per_bucket_fill_pct": per_bucket_fill_pct,
        "active_cap_overflows": overflows,
    }


def _materialize_pack(
    b: PackBin[TokenizedTrajectory],
    split: Literal["train", "val"],
    idx: int,
    pad_token_id: int,
) -> PackedSequence:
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
    return PackedSequence.model_construct(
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
    per_bucket_counts = {str(b): 0 for b in sorted_buckets}
    per_bucket_real_tokens = {str(b): 0 for b in sorted_buckets}

    if not trajs:
        return [], summarize_pack_metrics(
            split,
            sorted_buckets,
            num_packs=0,
            num_docs=0,
            total_real_tokens=0,
            total_container_tokens=0,
            total_active_tokens=0,
            per_bucket_counts=per_bucket_counts,
            per_bucket_real_tokens=per_bucket_real_tokens,
            overflows=0,
        )

    bins = assign_bfd_bins(
        trajs,
        total_tokens_fn=lambda t: t.total_tokens,
        active_tokens_fn=lambda t: t.active_tokens,
        item_id_fn=lambda t: t.trajectory_id,
        length_buckets=sorted_buckets,
        active_cap_ratio=active_cap_ratio,
        active_cap_align=active_cap_align,
        curriculum=curriculum,
    )

    packs: list[PackedSequence] = []
    overflows = 0
    for idx, b in enumerate(bins):
        if b.used_active > b.active_cap or b.used_tokens > b.bucket_size:
            overflows += 1
        packs.append(_materialize_pack(b, split, idx, pad_token_id))
        key = str(b.bucket_size)
        per_bucket_counts[key] += 1
        per_bucket_real_tokens[key] += b.used_tokens

    return packs, summarize_pack_metrics(
        split,
        sorted_buckets,
        num_packs=len(packs),
        num_docs=sum(p.num_docs for p in packs),
        total_real_tokens=sum(p.total_real_tokens for p in packs),
        total_container_tokens=sum(p.bucket_size for p in packs),
        total_active_tokens=sum(p.active_tokens for p in packs),
        per_bucket_counts=per_bucket_counts,
        per_bucket_real_tokens=per_bucket_real_tokens,
        overflows=overflows,
    )
