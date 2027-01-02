"""Deterministic domain graders for SWE, Systems ML, and Google Cloud CLI rollouts."""

from __future__ import annotations

import json
import re
import shlex
import statistics
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from rl.sandbox import SandboxInstance
from rl.schema import RLTask, RolloutOutcome

_VALID_GCLOUD_GROUPS = frozenset(
    {
        "auth",
        "artifacts",
        "billing",
        "compute",
        "config",
        "container",
        "iam",
        "kms",
        "logging",
        "monitoring",
        "projects",
        "pubsub",
        "run",
        "secrets",
        "services",
        "sql",
        "storage",
    }
)
_DEPRECATED_GCLOUD_FLAGS = frozenset({"--legacy-auth", "--no-user-output-enabled-v1"})
_DEBUG_FILE_RE = re.compile(r"(?:^|/)(?:debug_.*|tmp_.*|scratch_.*|\.pytest_cache/.*)$")
_CUDA_ONLY_MARKERS = ("triton.jit", "tl.load", "tl.store", "__global__", "cuda", "nvcc", "drkernel")


def is_cuda_only_task(task: RLTask) -> bool:
    """Detect NVIDIA CUDA/Triton tasks that cannot execute natively on Cloud TPU."""
    if task.domain != "systems_ml":
        return False
    haystack = f"{task.source}\n{task.prompt[:2000]}".lower()
    return any(marker in haystack for marker in _CUDA_ONLY_MARKERS)


def validate_gcloud_commands(
    commands: list[str],
    *,
    reference_commands: str = "",
) -> tuple[bool, list[str]]:
    """Deterministically validate gcloud CLI syntax, command groups, and flags."""
    errors: list[str] = []
    gcloud_cmds = [c.strip() for c in commands if "gcloud " in c]
    if not gcloud_cmds:
        return False, ["no_gcloud_command_found"]

    for cmd in gcloud_cmds:
        # Split shell pipelines / chains and inspect every gcloud segment.
        for segment in re.split(r"&&|\|\||;|\|", cmd):
            seg = segment.strip()
            if not seg.startswith("gcloud "):
                continue
            try:
                tokens = shlex.split(seg)
            except ValueError:
                errors.append(f"unbalanced_quotes:{seg[:60]}")
                continue
            if len(tokens) < 3:
                errors.append(f"incomplete_gcloud_command:{seg[:60]}")
                continue
            group = tokens[1]
            if group in ("alpha", "beta") and len(tokens) >= 4:
                group = tokens[2]
            if group not in _VALID_GCLOUD_GROUPS:
                errors.append(f"unknown_gcloud_group:{group}")
            for tok in tokens[2:]:
                flag_name = tok.split("=", 1)[0]
                if flag_name in _DEPRECATED_GCLOUD_FLAGS:
                    errors.append(f"deprecated_flag:{flag_name}")
                if tok.startswith("---") or tok == "--":
                    errors.append(f"malformed_flag:{tok}")

    if reference_commands.strip():
        ref_groups = {
            m.group(1)
            for m in re.finditer(r"\bgcloud\s+(?:alpha\s+|beta\s+)?([a-z-]+)", reference_commands)
        }
        cand_groups = {
            m.group(1)
            for c in gcloud_cmds
            for m in re.finditer(r"\bgcloud\s+(?:alpha\s+|beta\s+)?([a-z-]+)", c)
        }
        missing = sorted(ref_groups - cand_groups)
        if missing:
            errors.append(f"missing_required_service_groups:{','.join(missing)}")

    return len(errors) == 0, errors


class LocalFakeGcpServer:
    """In-memory mock GCP REST server for $0 stateful gcloud verification."""

    def __init__(self) -> None:
        self.resources: dict[str, dict[str, Any]] = {}
        self.request_log: list[tuple[str, str]] = []
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        if self._server is None:
            raise RuntimeError("LocalFakeGcpServer is not started")
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def start(self) -> str:
        parent = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _send(self, code: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                parent.request_log.append(("GET", self.path))
                if self.path in parent.resources:
                    self._send(200, parent.resources[self.path])
                else:
                    items = [
                        v for k, v in parent.resources.items() if k.startswith(self.path.rstrip("/") + "/")
                    ]
                    self._send(200, {"items": items})

            def do_POST(self) -> None:
                parent.request_log.append(("POST", self.path))
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
                payload = json.loads(raw) if raw.strip() else {}
                name = str(payload.get("name") or payload.get("id") or "default")
                key = f"{self.path.rstrip('/')}/{name}"
                record = {"name": name, "state": "READY", **payload}
                parent.resources[key] = record
                self._send(200, record)

            def do_DELETE(self) -> None:
                parent.request_log.append(("DELETE", self.path))
                existed = parent.resources.pop(self.path, None) is not None
                self._send(200 if existed else 404, {"deleted": existed})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def grade_swe_sandbox(
    sandbox: SandboxInstance,
    test_command: str,
    *,
    malformed_tool_json: bool = False,
    malformed_thinking_tags: bool = False,
    hit_turn_limit: bool = False,
    response_tokens: int = 0,
) -> RolloutOutcome:
    """Run deterministic SWE unit tests and diff hygiene checks inside a sandbox."""
    modified = sandbox.modified_files()
    res = sandbox.exec(test_command)
    has_debug = any(_DEBUG_FILE_RE.search(f) for f in modified)
    return RolloutOutcome(
        tests_passed=(res.exit_code == 0 and not res.timed_out),
        modified_files=modified,
        has_leftover_debug_files=has_debug,
        clean_minimal_diff=(len(modified) <= 4 and not has_debug and len(modified) > 0),
        malformed_tool_json=malformed_tool_json,
        malformed_thinking_tags=malformed_thinking_tags,
        command_history=list(sandbox.command_history),
        edited_any_file=len(modified) > 0,
        hit_turn_limit=hit_turn_limit,
        response_tokens=response_tokens,
    )


def grade_systems_ml_sandbox(
    sandbox: SandboxInstance,
    test_command: str,
    *,
    baseline_runtime_ms: float | None = None,
    bench_runs: int = 3,
    malformed_tool_json: bool = False,
    malformed_thinking_tags: bool = False,
    hit_turn_limit: bool = False,
    response_tokens: int = 0,
) -> RolloutOutcome:
    """Grade Systems ML code by compiling, verifying correctness, and timing median runtime."""
    modified = sandbox.modified_files()
    durations: list[float] = []
    passed = True
    for _ in range(max(bench_runs, 1)):
        res = sandbox.exec(test_command)
        if res.exit_code != 0 or res.timed_out:
            passed = False
            break
        durations.append(res.duration_ms)

    median_ms = statistics.median(durations) if (passed and durations) else None
    has_debug = any(_DEBUG_FILE_RE.search(f) for f in modified)
    return RolloutOutcome(
        tests_passed=passed,
        modified_files=modified,
        has_leftover_debug_files=has_debug,
        clean_minimal_diff=(len(modified) <= 4 and not has_debug and len(modified) > 0),
        malformed_tool_json=malformed_tool_json,
        malformed_thinking_tags=malformed_thinking_tags,
        command_history=list(sandbox.command_history),
        edited_any_file=len(modified) > 0,
        hit_turn_limit=hit_turn_limit,
        response_tokens=response_tokens,
        baseline_runtime_ms=baseline_runtime_ms,
        candidate_runtime_ms=median_ms,
    )


def grade_gcloud_rollout(
    commands: list[str],
    *,
    reference_commands: str = "",
    malformed_tool_json: bool = False,
    malformed_thinking_tags: bool = False,
    hit_turn_limit: bool = False,
    response_tokens: int = 0,
) -> RolloutOutcome:
    """Grade a gcloud CLI rollout deterministically without incurring live GCP charges."""
    ok, _ = validate_gcloud_commands(commands, reference_commands=reference_commands)
    return RolloutOutcome(
        tests_passed=ok,
        modified_files=[],
        clean_minimal_diff=ok,
        malformed_tool_json=malformed_tool_json,
        malformed_thinking_tags=malformed_thinking_tags,
        command_history=list(commands),
        edited_any_file=len(commands) > 0,
        hit_turn_limit=hit_turn_limit,
        response_tokens=response_tokens,
    )
