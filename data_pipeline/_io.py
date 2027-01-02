"""Shared I/O, retry, environment, and message-inspection helpers for data_pipeline."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

if TYPE_CHECKING:
    from data_pipeline.schema import Message

T = TypeVar("T")

DEFAULT_GCP_PROJECT = "project-a8f3e4a3-d406-4ffd-a01"


def load_dotenv_value(key: str, env_path: str | Path = ".env") -> str | None:
    """Read a single KEY=VALUE entry from a .env file without mutating os.environ."""
    path = Path(env_path)
    if not path.is_file():
        return None
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        k, v = stripped.split("=", 1)
        if k.strip() == key:
            val = v.strip().strip('"').strip("'")
            return val or None
    return None


def ensure_dotenv_env(key: str, env_path: str | Path = ".env") -> str | None:
    """Return os.environ[key], falling back to .env and populating os.environ if found."""
    existing = os.environ.get(key)
    if existing:
        return existing
    val = load_dotenv_value(key, env_path)
    if val:
        os.environ[key] = val
    return val


def atomic_write_file(path: str | Path, writer: Callable[[Path], None]) -> None:
    """Write via a PID-scoped temp file and atomically replace the target path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f"{target.name}.tmp.{os.getpid()}")
    try:
        writer(tmp_path)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def iter_jsonl(path: str | Path, *, allow_malformed: bool = False) -> Iterator[dict[str, Any]]:
    """Stream non-empty JSON object rows from a JSONL file."""
    with Path(path).open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                if allow_malformed:
                    yield {"__malformed__": True}
                    continue
                raise
            if isinstance(obj, dict):
                yield obj
            elif allow_malformed:
                yield {"__malformed__": True}


def retry_io(
    fn: Callable[[], T],
    *,
    max_retries: int = 5,
    base_delay: float = 1.0,
) -> T:
    """Execute an I/O callable with exponential backoff on transient network errors."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except (OSError, ConnectionError, TimeoutError) as exc:
            last_err = exc
            if attempt + 1 < max_retries:
                time.sleep(base_delay * (2**attempt))
    assert last_err is not None
    raise last_err


def trajectory_char_length(messages: Iterable[Message]) -> int:
    """Total character length across content, reasoning_content, and tool calls."""
    return sum(
        len(m.content)
        + len(m.reasoning_content or "")
        + sum(len(tc.name) + len(tc.arguments) for tc in m.tool_calls)
        for m in messages
    )


def count_repeated_tool_calls(messages: Iterable[Message]) -> dict[tuple[str, str], int]:
    """Count occurrences of each (tool_name, stripped_arguments) pair in assistant turns."""
    counts: dict[tuple[str, str], int] = {}
    for msg in messages:
        if msg.role != "assistant":
            continue
        for tc in msg.tool_calls:
            key = (tc.name, tc.arguments.strip())
            counts[key] = counts.get(key, 0) + 1
    return counts
