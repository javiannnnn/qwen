"""Source-specific trajectory ingestion adapters and atomic raw staging."""

from __future__ import annotations

import io
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from data_pipeline._io import (
    ensure_dotenv_env,
    iter_jsonl,
    retry_io,
    trajectory_char_length,
)
from data_pipeline.schema import (
    CanonicalTrajectory,
    Message,
    Role,
    SourceSpec,
    ToolCall,
    canonical_to_table,
    compute_content_hash,
    table_to_canonical,
)
from data_pipeline.storage import GcsShardStore, LocalShardStore, ShardStore, parse_gcs_uri

_INSTANCE_SUFFIX_RE = re.compile(r"-\d+$")


def _repo_from_instance(instance_str: str | None) -> str | None:
    if instance_str and "__" in instance_str:
        return _INSTANCE_SUFFIX_RE.sub("", instance_str).replace("__", "/")
    return None

ROLE_ALIASES: dict[str, Role] = {
    "system": "system",
    "user": "user",
    "human": "user",
    "assistant": "assistant",
    "ai": "assistant",
    "model": "assistant",
    "gpt": "assistant",
    "chatgpt": "assistant",
    "tool": "tool",
    "observation": "tool",
    "environment": "tool",
    "function": "tool",
}


def _normalize_role(raw_role: Any) -> Role | None:
    if not isinstance(raw_role, str):
        return None
    return ROLE_ALIASES.get(raw_role.strip().lower())


def _coerce_content(raw_content: Any) -> str:
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for item in raw_content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            else:
                parts.append(json.dumps(item, ensure_ascii=False))
        return "\n".join(parts)
    if isinstance(raw_content, dict):
        return json.dumps(raw_content, ensure_ascii=False)
    return str(raw_content)


def _parse_tool_calls(raw_calls: Any) -> list[ToolCall]:
    if not raw_calls:
        return []
    if isinstance(raw_calls, str):
        try:
            raw_calls = json.loads(raw_calls)
        except json.JSONDecodeError:
            return []
    if not isinstance(raw_calls, list):
        return []
    parsed: list[ToolCall] = []
    for call in raw_calls:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else call
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        raw_args = fn.get("arguments", "")
        arguments = (
            raw_args
            if isinstance(raw_args, str)
            else json.dumps(raw_args, ensure_ascii=False, sort_keys=True)
        )
        parsed.append(
            ToolCall(
                id=str(call.get("id") or ""),
                name=name,
                arguments=arguments,
            )
        )
    return parsed


_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)


def _extract_reasoning_and_content(
    raw_content: Any,
    raw_reasoning: Any = None,
) -> tuple[str, str | None]:
    content = _coerce_content(raw_content)
    reasoning = _coerce_content(raw_reasoning).strip() if raw_reasoning is not None else ""
    if not reasoning and "<think>" in content.lower():
        matches = _THINK_BLOCK_RE.findall(content)
        if matches:
            reasoning = "\n\n".join(m.strip() for m in matches if m.strip())
            content = _THINK_BLOCK_RE.sub("", content).strip()
    return content, (reasoning or None)


def _parse_openai_messages(raw_messages: Any) -> list[Message] | None:
    if isinstance(raw_messages, str):
        try:
            raw_messages = json.loads(raw_messages)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_messages, list) or not raw_messages:
        return None
    messages: list[Message] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            return None
        role = _normalize_role(item.get("role") or item.get("from"))
        if role is None:
            return None
        raw_content = item.get("content") if "content" in item else item.get("value")
        raw_reasoning = (
            item.get("reasoning_content")
            if item.get("reasoning_content") is not None
            else (item.get("thinking") if item.get("thinking") is not None else item.get("thought"))
        )
        content, reasoning_content = _extract_reasoning_and_content(raw_content, raw_reasoning)
        tool_calls = _parse_tool_calls(item.get("tool_calls"))
        tool_call_id = item.get("tool_call_id")
        name = item.get("name")
        messages.append(
            Message(
                role=role,
                content=content,
                reasoning_content=reasoning_content,
                tool_calls=tool_calls,
                tool_call_id=str(tool_call_id) if tool_call_id is not None else None,
                name=str(name) if name is not None else None,
            )
        )
    return messages


def _build_trajectory(
    spec: SourceSpec,
    messages: list[Message],
    *,
    trajectory_id: str | None,
    repo: str | None,
    instance_id: str | None,
    resolved: bool | None,
    metadata: dict[str, Any] | None = None,
    domain_override: str | None = None,
) -> CanonicalTrajectory:
    content_hash = compute_content_hash(messages)
    resolved_id = (
        trajectory_id.strip()
        if isinstance(trajectory_id, str) and trajectory_id.strip()
        else f"{spec.name}:{instance_id or 'row'}:{content_hash[:12]}"
    )
    return CanonicalTrajectory(
        trajectory_id=resolved_id,
        source=spec.name,
        domain=domain_override or spec.domain,
        repo=repo,
        instance_id=instance_id,
        messages=messages,
        resolved=resolved,
        content_hash=content_hash,
        metadata_json=json.dumps(metadata or {}, ensure_ascii=False, sort_keys=True),
    )


def _adapt_swe_smith(row: dict[str, Any], spec: SourceSpec) -> CanonicalTrajectory | None:
    messages = _parse_openai_messages(row.get("messages"))
    if not messages:
        return None
    instance_id = row.get("instance_id")
    instance_str = str(instance_id) if instance_id is not None else None
    repo: str | None = None
    if instance_str:
        prefix = instance_str.split(".", 1)[0]
        if "__" in prefix:
            repo = prefix.replace("__", "/")
    resolved_raw = row.get("resolved")
    resolved = bool(resolved_raw) if resolved_raw is not None else None
    traj_id = row.get("traj_id") or row.get("trajectory_id")
    return _build_trajectory(
        spec,
        messages,
        trajectory_id=str(traj_id) if traj_id is not None else None,
        repo=repo,
        instance_id=instance_str,
        resolved=resolved,
        metadata={
            "model": row.get("model"),
            "patch_len": len(str(row.get("patch") or "")),
        },
    )


def _adapt_openhands_sft(row: dict[str, Any], spec: SourceSpec) -> CanonicalTrajectory | None:
    messages = _parse_openai_messages(row.get("messages"))
    if not messages:
        return None
    instance_id = row.get("instance_id")
    instance_str = str(instance_id) if instance_id is not None else None
    repo = row.get("repo") or _repo_from_instance(instance_str)
    resolved_raw = row.get("resolved")
    resolved = bool(resolved_raw) if resolved_raw is not None else True
    traj_id = row.get("trajectory_id") or row.get("id")
    return _build_trajectory(
        spec,
        messages,
        trajectory_id=str(traj_id) if traj_id is not None else None,
        repo=str(repo) if repo is not None else None,
        instance_id=instance_str,
        resolved=resolved,
        metadata={"source_split": spec.split},
    )


def _adapt_nebius_swe_agent(row: dict[str, Any], spec: SourceSpec) -> CanonicalTrajectory | None:
    raw_traj = row.get("trajectory")
    if isinstance(raw_traj, str):
        try:
            raw_traj = json.loads(raw_traj)
        except json.JSONDecodeError:
            return None
    if not isinstance(raw_traj, list) or not raw_traj:
        return None
    messages: list[Message] = []
    for turn in raw_traj:
        if not isinstance(turn, dict):
            return None
        role = _normalize_role(turn.get("role"))
        if role is None:
            return None
        content = _coerce_content(turn.get("text") or turn.get("system_prompt") or "")
        messages.append(Message(role=role, content=content))
    instance_id = row.get("instance_id")
    instance_str = str(instance_id) if instance_id is not None else None
    repo = _repo_from_instance(instance_str)
    target = row.get("target")
    resolved = bool(target) if target is not None else None
    traj_id = row.get("trajectory_id") or row.get("traj_id")
    return _build_trajectory(
        spec,
        messages,
        trajectory_id=str(traj_id) if traj_id is not None else None,
        repo=repo,
        instance_id=instance_str,
        resolved=resolved,
        metadata={
            "model_name": row.get("model_name"),
            "exit_status": row.get("exit_status"),
        },
    )


def _adapt_local(row: dict[str, Any], spec: SourceSpec) -> CanonicalTrajectory | None:
    raw_seq = row["messages"] if row.get("messages") is not None else row.get("conversations")
    messages = _parse_openai_messages(raw_seq)
    if not messages:
        return None
    instance_id = row.get("instance_id")
    instance_str = str(instance_id) if instance_id is not None else None
    repo = row.get("repo")
    resolved_raw = row.get("resolved")
    resolved = bool(resolved_raw) if resolved_raw is not None else None
    traj_id = row.get("trajectory_id") or row.get("traj_id") or row.get("id")
    domain = row.get("domain")
    return _build_trajectory(
        spec,
        messages,
        trajectory_id=str(traj_id) if traj_id is not None else None,
        repo=str(repo) if repo is not None else None,
        instance_id=instance_str,
        resolved=resolved,
        domain_override=str(domain) if isinstance(domain, str) and domain else None,
    )


def _adapt_deepseek_v4_1_flash(row: dict[str, Any], spec: SourceSpec) -> CanonicalTrajectory | None:
    """Normalize DeepSeek-V4.1-Flash-1214 multi-turn traces with reasoning_content and parallel tool_calls."""
    raw_seq = (
        row.get("messages")
        if row.get("messages") is not None
        else (
            row.get("trajectory")
            if row.get("trajectory") is not None
            else row.get("conversations")
        )
    )
    messages = _parse_openai_messages(raw_seq)
    if not messages:
        return None

    instance_id = row.get("instance_id")
    instance_str = str(instance_id) if instance_id is not None else None
    repo = row.get("repo") or _repo_from_instance(instance_str)

    resolved_raw = row.get("resolved")
    if resolved_raw is None and "passed" in row:
        resolved_raw = row.get("passed")
    resolved = bool(resolved_raw) if resolved_raw is not None else None

    traj_id = row.get("trajectory_id") or row.get("traj_id") or row.get("id")
    thinking_turns = sum(1 for m in messages if m.role == "assistant" and m.reasoning_content)
    parallel_tool_turns = sum(1 for m in messages if m.role == "assistant" and len(m.tool_calls) > 1)
    domain = row.get("domain")

    return _build_trajectory(
        spec,
        messages,
        trajectory_id=str(traj_id) if traj_id is not None else None,
        repo=str(repo) if repo is not None else None,
        instance_id=instance_str,
        resolved=resolved,
        domain_override=str(domain) if isinstance(domain, str) and domain else None,
        metadata={
            "model": row.get("model") or "deepseek-v4.1-flash-1214",
            "thinking_turns": thinking_turns,
            "parallel_tool_turns": parallel_tool_turns,
            "patch_len": len(str(row.get("patch") or row.get("model_patch") or "")),
            "exit_status": row.get("exit_status"),
        },
    )


def _adapt_canonical_parquet(row: dict[str, Any], spec: SourceSpec) -> CanonicalTrajectory | None:
    """Pass through already-canonical CanonicalTrajectory Parquet rows."""
    raw_msgs = row.get("messages_json")
    if not isinstance(raw_msgs, str) or not raw_msgs:
        return None
    try:
        parsed = json.loads(raw_msgs)
        messages = [Message.model_validate(m) for m in parsed]
    except Exception:
        return None
    if not messages:
        return None
    return CanonicalTrajectory(
        trajectory_id=str(row.get("trajectory_id") or f"{spec.name}:{compute_content_hash(messages)[:12]}"),
        source=str(row.get("source") or spec.name),
        domain=str(row.get("domain") or spec.domain),
        repo=str(row["repo"]) if row.get("repo") is not None else None,
        instance_id=str(row["instance_id"]) if row.get("instance_id") is not None else None,
        messages=messages,
        resolved=bool(row["resolved"]) if row.get("resolved") is not None else None,
        content_hash=str(row.get("content_hash") or compute_content_hash(messages)),
        metadata_json=str(row.get("metadata_json") or "{}"),
    )


def _adapt_openhands_trajectory(row: dict[str, Any], spec: SourceSpec) -> CanonicalTrajectory | None:
    """Normalize OpenHands/R2E-Gym/DrKernel/Terminal/DevOps multi-turn trajectories."""
    raw_seq = (
        row.get("messages")
        if row.get("messages") is not None
        else (
            row.get("trajectory")
            if row.get("trajectory") is not None
            else row.get("conversations")
        )
    )
    messages = _parse_openai_messages(raw_seq)
    if not messages:
        return None
    instance_id = row.get("instance_id") or row.get("uuid")
    instance_str = str(instance_id) if instance_id is not None else None
    repo = row.get("repo") or row.get("repo_name") or _repo_from_instance(instance_str)
    resolved_raw = row.get("resolved")
    resolved = bool(resolved_raw) if resolved_raw is not None else None
    traj_id = row.get("trajectory_id") or row.get("traj_id") or row.get("id") or row.get("uuid")
    return _build_trajectory(
        spec,
        messages,
        trajectory_id=str(traj_id) if traj_id is not None else None,
        repo=str(repo) if repo is not None else None,
        instance_id=instance_str,
        resolved=resolved,
        metadata={
            "exit_status": row.get("exit_status"),
            "final_speedup": row.get("final_speedup"),
        },
    )


def _adapt_kernelbook(row: dict[str, Any], spec: SourceSpec) -> CanonicalTrajectory | None:
    """Convert GPUMODE/KernelBook PyTorch-to-Triton pairs into Systems ML SFT trajectories."""
    py_code = str(row.get("python_code") or "").strip()
    triton_code = str(row.get("triton_code") or "").strip()
    if not py_code or not triton_code:
        return None
    entry_point = str(row.get("entry_point") or row.get("module_name") or "Model")
    repo = str(row.get("repo_name") or "").strip() or None
    messages = [
        Message(
            role="system",
            content="You are an expert GPU systems ML engineer specializing in PyTorch and Triton kernels.",
        ),
        Message(
            role="user",
            content=(
                f"Write a high-performance Triton kernel implementation equivalent to the PyTorch module "
                f"`{entry_point}` below:\n\n```python\n{py_code}\n```"
            ),
        ),
        Message(
            role="assistant",
            content=f"Here is the optimized Triton implementation for `{entry_point}`:\n\n```python\n{triton_code}\n```",
        ),
    ]
    return _build_trajectory(
        spec,
        messages,
        trajectory_id=str(row.get("uuid") or "") or None,
        repo=repo,
        instance_id=str(row.get("uuid") or "") or None,
        resolved=True,
        metadata={"entry_point": entry_point, "synthetic": row.get("synthetic")},
    )


def _adapt_prompt_completion(row: dict[str, Any], spec: SourceSpec) -> CanonicalTrajectory | None:
    """Convert prompt/completion pairs (e.g. triton-sft-dataset-6k-v2) into canonical trajectories."""
    prompt = str(row.get("prompt") or "").strip()
    completion = str(row.get("completion") or "").strip()
    if not prompt or not completion:
        return None
    messages = [
        Message(
            role="system",
            content="You are an expert GPU systems ML engineer specializing in Triton and CUDA.",
        ),
        Message(role="user", content=prompt),
        Message(role="assistant", content=completion),
    ]
    row_id = row.get("id")
    return _build_trajectory(
        spec,
        messages,
        trajectory_id=str(row_id) if row_id is not None else None,
        repo=str(row.get("operation") or "") or None,
        instance_id=str(row_id) if row_id is not None else None,
        resolved=True,
        metadata={"operation": row.get("operation"), "type": row.get("type")},
    )


def _adapt_k8s_crashloop(row: dict[str, Any], spec: SourceSpec) -> CanonicalTrajectory | None:
    """Convert rmems/k8s-crashloop-trajectories into canonical multi-turn trajectories."""
    goal = str(row.get("goal") or "").strip()
    steps = row.get("steps")
    if not goal or not isinstance(steps, list) or not steps:
        return None
    reward = row.get("reward") if isinstance(row.get("reward"), dict) else {}
    resolved = bool(reward.get("success")) if "success" in reward else None

    messages: list[Message] = [
        Message(
            role="system",
            content="You are an expert Kubernetes and cloud infrastructure SRE debugging cluster incidents.",
        ),
        Message(role="user", content=goal),
    ]
    for idx, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            continue
        thought_parts = [
            str(step.get("decision_basis") or "").strip(),
            str(step.get("reflection") or "").strip(),
        ]
        thought = "\n".join(p for p in thought_parts if p) or None
        tc_raw = step.get("tool_call")
        tool_calls: list[ToolCall] = []
        call_id = f"k8s_call_{idx}"
        if isinstance(tc_raw, dict) and tc_raw.get("name"):
            raw_args = tc_raw.get("args", tc_raw.get("arguments", {}))
            args_str = raw_args if isinstance(raw_args, str) else json.dumps(raw_args, ensure_ascii=False, sort_keys=True)
            tool_calls.append(ToolCall(id=call_id, name=str(tc_raw["name"]), arguments=args_str))
        messages.append(
            Message(
                role="assistant",
                content="",
                reasoning_content=thought,
                tool_calls=tool_calls,
            )
        )
        obs = str(step.get("observation") or "").strip()
        if obs:
            messages.append(
                Message(
                    role="tool",
                    content=obs,
                    tool_call_id=call_id if tool_calls else None,
                    name=tool_calls[0].name if tool_calls else "bash",
                )
            )
    outcome = str(row.get("outcome") or "").strip()
    if outcome:
        messages.append(Message(role="assistant", content=outcome))
    traj_id = str(row.get("id") or "") or None
    return _build_trajectory(
        spec,
        messages,
        trajectory_id=traj_id,
        repo="k8s/crashloop",
        instance_id=traj_id,
        resolved=resolved,
        metadata={"reward": reward},
    )


SOURCE_ADAPTERS: dict[str, Callable[[dict[str, Any], SourceSpec], CanonicalTrajectory | None]] = {
    "swe_smith": _adapt_swe_smith,
    "openhands_sft": _adapt_openhands_sft,
    "openhands_trajectory": _adapt_openhands_trajectory,
    "nebius_swe_agent": _adapt_nebius_swe_agent,
    "deepseek_v4_1_flash": _adapt_deepseek_v4_1_flash,
    "canonical_parquet": _adapt_canonical_parquet,
    "kernelbook": _adapt_kernelbook,
    "prompt_completion": _adapt_prompt_completion,
    "k8s_crashloop": _adapt_k8s_crashloop,
    "local_jsonl": _adapt_local,
    "local_parquet": _adapt_local,
}


def _iter_hf_streaming(spec: SourceSpec, max_retries: int = 5) -> Iterable[dict[str, Any]]:
    ensure_dotenv_env("HF_TOKEN")
    from datasets import load_dataset

    ds = retry_io(
        lambda: load_dataset(
            spec.repo_or_path,
            name=spec.config_name,
            split=spec.split,
            streaming=True,
        ),
        max_retries=max_retries,
    )
    for row in ds:
        yield dict(row)


def _iter_local_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    yield from iter_jsonl(path, allow_malformed=True)


def _iter_gcs_rows(uri: str) -> Iterable[dict[str, Any]]:
    bucket_name, prefix = parse_gcs_uri(uri)
    client = GcsShardStore._build_client(None)
    for blob in client.list_blobs(bucket_name, prefix=prefix):
        name = str(blob.name)
        if name.endswith(".parquet"):
            table = pq.read_table(io.BytesIO(blob.download_as_bytes()))
            yield from table.to_pylist()
        elif name.endswith(".jsonl"):
            for line in blob.download_as_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    obj = json.loads(stripped)
                except json.JSONDecodeError:
                    yield {"__malformed__": True}
                    continue
                yield obj if isinstance(obj, dict) else {"__malformed__": True}


def _iter_source_rows(spec: SourceSpec) -> Iterable[dict[str, Any]]:
    if spec.repo_or_path.startswith("gs://"):
        yield from _iter_gcs_rows(spec.repo_or_path)
        return
    path = Path(spec.repo_or_path)
    if path.is_dir():
        for file_path in sorted(path.iterdir()):
            if file_path.suffix == ".jsonl":
                yield from _iter_local_jsonl(file_path)
            elif file_path.suffix == ".parquet":
                yield from pq.read_table(file_path).to_pylist()
        return
    if spec.adapter == "local_jsonl" or (path.is_file() and path.suffix == ".jsonl"):
        yield from _iter_local_jsonl(path)
        return
    if spec.adapter == "local_parquet" or (path.is_file() and path.suffix == ".parquet"):
        yield from pq.read_table(path).to_pylist()
        return
    yield from _iter_hf_streaming(spec)


def _matches_keywords(messages: list[Message], keywords_lower: list[str]) -> bool:
    for msg in messages:
        content_l = msg.content.lower() if msg.content else ""
        reasoning_l = msg.reasoning_content.lower() if msg.reasoning_content else ""
        if any(kw in content_l or kw in reasoning_l for kw in keywords_lower):
            return True
    return False


def ingest_source(
    spec: SourceSpec,
    output_dir: Path | ShardStore,
    *,
    force: bool = False,
    max_samples_override: int | None = None,
    shard_max_rows: int = 1000,
    shard_max_bytes: int = 134_217_728,
) -> tuple[list[CanonicalTrajectory], dict[str, Any]]:
    """Ingest a single source into canonical trajectories and stream bounded shards to ShardStore."""
    if spec.adapter not in SOURCE_ADAPTERS:
        raise ValueError(f"Unknown adapter '{spec.adapter}' for source '{spec.name}'")

    store: ShardStore = output_dir if not isinstance(output_dir, (str, Path)) else LocalShardStore(output_dir)
    prefix = f"raw/{spec.name}"
    success_path = f"{prefix}/_SUCCESS.json"

    if store.exists(success_path) and not force:
        trajs: list[CanonicalTrajectory] = []
        for table in store.iter_shards(prefix):
            trajs.extend(table_to_canonical(table))
        stats = store.read_json(success_path)
        stats["cached"] = True
        return trajs, stats

    store.clear_shards(prefix)
    adapter = SOURCE_ADAPTERS[spec.adapter]
    effective_max = max_samples_override if max_samples_override is not None else spec.max_samples

    kept: list[CanonicalTrajectory] = []
    shard_buf: list[CanonicalTrajectory] = []
    shard_bytes = 0
    shard_idx = 0
    seen_rows = 0
    dropped_malformed = 0
    dropped_unresolved = 0

    def _flush_shard() -> None:
        nonlocal shard_buf, shard_bytes, shard_idx
        if not shard_buf:
            return
        store.write_shard(prefix, shard_idx, canonical_to_table(shard_buf))
        shard_idx += 1
        shard_buf = []
        shard_bytes = 0

    keywords_lower = [kw.lower() for kw in spec.keyword_filter if kw.strip()]
    dropped_keyword = 0

    for row in _iter_source_rows(spec):
        seen_rows += 1
        if spec.max_scan_rows is not None and seen_rows > spec.max_scan_rows:
            break
        if row.get("__malformed__"):
            dropped_malformed += 1
            continue
        traj = adapter(row, spec)
        if traj is None:
            dropped_malformed += 1
            continue
        if spec.only_resolved and traj.resolved is False:
            dropped_unresolved += 1
            continue
        if keywords_lower and not _matches_keywords(traj.messages, keywords_lower):
            dropped_keyword += 1
            continue
        kept.append(traj)
        shard_buf.append(traj)
        shard_bytes += trajectory_char_length(traj.messages)
        if len(shard_buf) >= shard_max_rows or shard_bytes >= shard_max_bytes:
            _flush_shard()
        if effective_max is not None and len(kept) >= effective_max:
            break

    _flush_shard()
    if shard_idx == 0:
        store.write_shard(prefix, 0, canonical_to_table([]))
        shard_idx = 1

    stats: dict[str, Any] = {
        "source": spec.name,
        "adapter": spec.adapter,
        "repo_or_path": spec.repo_or_path,
        "split": spec.split,
        "seen_rows": seen_rows,
        "kept": len(kept),
        "num_shards": shard_idx,
        "dropped_malformed": dropped_malformed,
        "dropped_unresolved": dropped_unresolved,
        "dropped_keyword": dropped_keyword,
        "cached": False,
    }
    store.write_json(success_path, stats)
    return kept, stats


def ingest_all(
    specs: list[SourceSpec],
    output_dir: Path | ShardStore,
    *,
    force: bool = False,
    max_samples_override: int | None = None,
    shard_max_rows: int = 1000,
    shard_max_bytes: int = 134_217_728,
) -> tuple[list[CanonicalTrajectory], dict[str, Any]]:
    """Ingest all configured sources into combined canonical trajectories."""
    all_trajs: list[CanonicalTrajectory] = []
    per_source: dict[str, Any] = {}
    for spec in specs:
        trajs, stats = ingest_source(
            spec,
            output_dir,
            force=force,
            max_samples_override=max_samples_override,
            shard_max_rows=shard_max_rows,
            shard_max_bytes=shard_max_bytes,
        )
        all_trajs.extend(trajs)
        per_source[spec.name] = stats
    summary = {
        "total_kept": len(all_trajs),
        "sources": per_source,
    }
    return all_trajs, summary
