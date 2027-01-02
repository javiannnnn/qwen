"""ChatML tokenization and exact assistant-only loss masking."""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any, Protocol

from data_pipeline.pack import active_cap_for_bucket
from data_pipeline.schema import (
    CanonicalTrajectory,
    Message,
    TokenizationConfig,
    TokenizedTrajectory,
)


class TokenizerAdapter(Protocol):
    """Minimal tokenizer interface allowing deterministic fake injection in tests."""

    @property
    def pad_token_id(self) -> int: ...

    @property
    def eos_token_id(self) -> int: ...

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]: ...


class HFTokenizerAdapter:
    """Production Hugging Face AutoTokenizer adapter."""

    def __init__(self, model_id: str) -> None:
        from transformers import AutoTokenizer

        self._tok = AutoTokenizer.from_pretrained(model_id)
        if self._tok.eos_token_id is None:
            raise ValueError(f"Tokenizer '{model_id}' has no eos_token_id")

    @property
    def pad_token_id(self) -> int:
        if self._tok.pad_token_id is not None:
            return int(self._tok.pad_token_id)
        return int(self._tok.eos_token_id)

    @property
    def eos_token_id(self) -> int:
        return int(self._tok.eos_token_id)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [int(i) for i in self._tok.encode(text, add_special_tokens=add_special_tokens)]

    def encode_batch(
        self, texts: list[str], *, add_special_tokens: bool = False, batch_size: int = 512
    ) -> list[list[int]]:
        encoded: list[list[int]] = []
        for start in range(0, len(texts), batch_size):
            chunk = texts[start : start + batch_size]
            enc = self._tok(chunk, add_special_tokens=add_special_tokens, return_attention_mask=False)
            encoded.extend(enc["input_ids"])
        return encoded


def resolve_token_limits(
    cfg: TokenizationConfig, length_buckets: list[int] | None = None
) -> tuple[int, int]:
    """Return (max_length, max_active_cap) derived from tokenization config and buckets."""
    max_bucket = max(length_buckets) if length_buckets else cfg.max_length
    max_length = min(cfg.max_length, max_bucket)
    max_active_cap = active_cap_for_bucket(
        max_bucket,
        ratio=cfg.active_cap_ratio,
        align=cfg.active_cap_align,
    )
    return max_length, max_active_cap


def classify_tokenized_drop(
    total_tokens: int,
    active_tokens: int,
    max_length: int,
    max_active_cap: int,
) -> str | None:
    """Return drop counter key if token counts violate budget caps, else None."""
    if total_tokens > max_length:
        return "dropped_over_max_length"
    if active_tokens == 0:
        return "dropped_zero_active_tokens"
    if active_tokens > max_active_cap:
        return "dropped_over_active_cap"
    return None


def _format_message_body(msg: Message) -> str:
    parts: list[str] = []
    if msg.reasoning_content:
        parts.append(f"<think>\n{msg.reasoning_content}\n</think>")
    if msg.content:
        parts.append(msg.content)
    for tc in msg.tool_calls:
        try:
            parsed_args: Any = json.loads(tc.arguments) if tc.arguments else {}
        except json.JSONDecodeError:
            parsed_args = tc.arguments
        payload = json.dumps({"name": tc.name, "arguments": parsed_args}, ensure_ascii=False)
        parts.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(parts)


def assemble_chatml_turns(
    turns: Iterable[tuple[str, list[int], list[int]]],
    end_ids: list[int],
) -> tuple[list[int], list[int]]:
    """Concatenate ChatML (role, header_ids, body_ids) turns with assistant-only loss mask."""
    input_ids: list[int] = []
    loss_mask: list[int] = []
    end_len = len(end_ids)
    for role, h_ids, b_ids in turns:
        input_ids.extend(h_ids)
        input_ids.extend(b_ids)
        input_ids.extend(end_ids)
        if role == "assistant":
            loss_mask.extend([0] * len(h_ids))
            loss_mask.extend([1] * (len(b_ids) + end_len))
        else:
            loss_mask.extend([0] * (len(h_ids) + len(b_ids) + end_len))
    return input_ids, loss_mask


def tokenize_trajectory(
    traj: CanonicalTrajectory,
    tokenizer: TokenizerAdapter,
) -> TokenizedTrajectory:
    """Tokenize a canonical trajectory turn-by-turn with assistant-only loss_mask."""
    end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    turns = []
    for msg in traj.messages:
        h_ids = tokenizer.encode(f"<|im_start|>{msg.role}\n", add_special_tokens=False)
        body = _format_message_body(msg)
        b_ids = tokenizer.encode(body, add_special_tokens=False) if body else []
        turns.append((msg.role, h_ids, b_ids))

    input_ids, loss_mask = assemble_chatml_turns(turns, end_ids)
    return TokenizedTrajectory(
        trajectory_id=traj.trajectory_id,
        source=traj.source,
        domain=traj.domain,
        repo=traj.repo,
        instance_id=traj.instance_id,
        input_ids=input_ids,
        loss_mask=loss_mask,
        total_tokens=len(input_ids),
        active_tokens=sum(loss_mask),
    )


def tokenize_corpus(
    trajs: list[CanonicalTrajectory],
    tokenizer: TokenizerAdapter,
    cfg: TokenizationConfig,
    length_buckets: list[int] | None = None,
) -> tuple[list[TokenizedTrajectory], dict[str, Any]]:
    """Tokenize all trajectories and drop sequences violating bucket/active caps."""
    max_length, max_active_cap = resolve_token_limits(cfg, length_buckets)
    drops = {
        "dropped_over_max_length": 0,
        "dropped_zero_active_tokens": 0,
        "dropped_over_active_cap": 0,
    }
    kept: list[TokenizedTrajectory] = []

    for idx, traj in enumerate(trajs):
        tok = tokenize_trajectory(traj, tokenizer)
        reason = classify_tokenized_drop(tok.total_tokens, tok.active_tokens, max_length, max_active_cap)
        if reason is not None:
            drops[reason] += 1
            continue
        kept.append(tok)
        if (idx + 1) % 5000 == 0:
            print(f"[tokenize] processed {idx + 1}/{len(trajs)} kept={len(kept)}", flush=True)

    total_tokens_sum = sum(t.total_tokens for t in kept)
    active_tokens_sum = sum(t.active_tokens for t in kept)
    stats: dict[str, Any] = {
        "input_count": len(trajs),
        "output_count": len(kept),
        **drops,
        "max_length": max_length,
        "max_active_cap": max_active_cap,
        "total_tokens": total_tokens_sum,
        "active_tokens": active_tokens_sum,
        "active_token_ratio": (active_tokens_sum / total_tokens_sum) if total_tokens_sum else 0.0,
    }
    return kept, stats
