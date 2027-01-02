"""Fast isolated sandbox pool with copy-on-write forking and decoupled tool mounts.

Implements three throughput patterns from the Tencent/MiniMax runtime:
  1. Sub-100ms startup via tmpfs/workdir + Bubblewrap (`bwrap --unshare-net`) on Linux.
  2. Turn-k copy-on-write workspace forking (`cp -a --reflink=auto` or tmpfs copy).
  3. M + N decoupled read-only tool mount (`/opt/agent-tools`) over shared base envs.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class SandboxCommandResult:
    """Result of executing one shell command inside a sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    duration_ms: float


@dataclass
class SandboxInstance:
    """Isolated ephemeral workspace for a single rollout or forked branch."""

    sandbox_id: str
    workdir: Path
    base_env: str
    tools_dir: Path | None = None
    use_bwrap: bool = False
    command_timeout_sec: float = 30.0
    wall_clock_cap_sec: float = 90.0
    created_at: float = field(default_factory=time.monotonic)
    command_history: list[str] = field(default_factory=list)
    initial_files: dict[str, bytes] = field(default_factory=dict)

    def remaining_wall_sec(self) -> float:
        return max(0.0, self.wall_clock_cap_sec - (time.monotonic() - self.created_at))

    def exec(
        self,
        command: str,
        *,
        timeout_sec: float | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> SandboxCommandResult:
        """Execute a shell command inside the sandbox with strict timeout and isolation."""
        self.command_history.append(command)
        rem = self.remaining_wall_sec()
        if rem <= 0.0:
            return SandboxCommandResult(
                exit_code=124,
                stdout="",
                stderr="Sandbox wall-clock cap exceeded",
                timed_out=True,
                duration_ms=0.0,
            )

        effective_timeout = min(
            timeout_sec if timeout_sec is not None else self.command_timeout_sec,
            rem,
        )
        t0 = time.perf_counter()

        env = {
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(self.workdir),
            "TMPDIR": str(self.workdir),
            "TEMP": str(self.workdir),
            "TMP": str(self.workdir),
            "PYTHONUNBUFFERED": "1",
        }
        if platform.system() == "Windows":
            for win_key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT"):
                val = os.environ.get(win_key)
                if val:
                    env[win_key] = val
        if extra_env:
            env.update(extra_env)

        if self.use_bwrap:
            cmd_arg: list[str] | str = [
                "bwrap",
                "--ro-bind", "/", "/",
                "--bind", str(self.workdir), "/workspace",
                "--chdir", "/workspace",
                "--unshare-net",
                "--die-with-parent",
            ]
            if self.tools_dir is not None and self.tools_dir.exists():
                cmd_arg.extend(["--ro-bind", str(self.tools_dir), "/opt/agent-tools"])
            cmd_arg.extend(["--", "sh", "-c", command])
            run_kwargs: dict[str, object] = {"env": env}
        elif platform.system() == "Windows":
            cmd_arg = command
            run_kwargs = {"cwd": str(self.workdir), "env": env, "shell": True}
        else:
            cmd_arg = ["sh", "-c", command]
            run_kwargs = {"cwd": str(self.workdir), "env": env}

        try:
            proc = subprocess.run(
                cmd_arg,
                capture_output=True,
                text=True,
                timeout=max(effective_timeout, 0.1),
                **run_kwargs,  # type: ignore[arg-type]
            )
            return SandboxCommandResult(
                exit_code=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxCommandResult(
                exit_code=124,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr="Command timed out",
                timed_out=True,
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

    def modified_files(self) -> list[str]:
        """Return relative POSIX paths of files created or modified since acquire()."""
        changed: list[str] = []
        seen: set[str] = set()
        for path in sorted(self.workdir.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(self.workdir).as_posix()
            if rel.startswith(".git/"):
                continue
            seen.add(rel)
            content = path.read_bytes()
            if rel not in self.initial_files or self.initial_files[rel] != content:
                changed.append(rel)
        for rel in sorted(self.initial_files):
            if rel not in seen:
                changed.append(rel)
        return changed


class SandboxPool:
    """Manages ephemeral sandboxes and copy-on-write forks on tmpfs or local disk."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        tools_dir: str | Path | None = None,
        base_envs: dict[str, Path] | None = None,
        command_timeout_sec: float = 30.0,
        wall_clock_cap_sec: float = 90.0,
        prefer_bwrap: bool = True,
    ) -> None:
        self.root_dir = Path(root_dir)
        self.root_dir.mkdir(parents=True, exist_ok=True)
        self.tools_dir = Path(tools_dir) if tools_dir else None
        self.base_envs: dict[str, Path] = dict(base_envs or {})
        self.command_timeout_sec = float(command_timeout_sec)
        self.wall_clock_cap_sec = float(wall_clock_cap_sec)
        self.use_bwrap = bool(
            prefer_bwrap
            and platform.system() == "Linux"
            and shutil.which("bwrap") is not None
        )

    @staticmethod
    def _copy_tree_fast(src: Path, dst: Path) -> None:
        if platform.system() == "Linux" and shutil.which("cp") is not None:
            res = subprocess.run(
                ["cp", "-a", "--reflink=auto", str(src), str(dst)],
                capture_output=True,
                check=False,
            )
            if res.returncode == 0:
                return
        shutil.copytree(src, dst)

    def acquire(
        self,
        task_id: str,
        *,
        base_env: str = "default",
        seed_files: dict[str, str | bytes] | None = None,
    ) -> SandboxInstance:
        """Create a fresh isolated sandbox, optionally seeded from a base environment."""
        safe_id = "".join(c if c.isalnum() or c in "-_" else "_" for c in task_id)[:40]
        sb_id = f"{safe_id}_{uuid.uuid4().hex[:8]}"
        workdir = self.root_dir / sb_id

        base_path = self.base_envs.get(base_env)
        if base_path is not None and base_path.is_dir():
            self._copy_tree_fast(base_path, workdir)
        else:
            workdir.mkdir(parents=True, exist_ok=True)

        if seed_files:
            for rel, payload in seed_files.items():
                target = workdir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(payload, bytes):
                    target.write_bytes(payload)
                else:
                    target.write_text(payload, encoding="utf-8")

        initial_snapshot = {
            p.relative_to(workdir).as_posix(): p.read_bytes()
            for p in workdir.rglob("*")
            if p.is_file() and not p.relative_to(workdir).as_posix().startswith(".git/")
        }

        return SandboxInstance(
            sandbox_id=sb_id,
            workdir=workdir,
            base_env=base_env,
            tools_dir=self.tools_dir,
            use_bwrap=self.use_bwrap,
            command_timeout_sec=self.command_timeout_sec,
            wall_clock_cap_sec=self.wall_clock_cap_sec,
            initial_files=initial_snapshot,
        )

    def fork(self, parent: SandboxInstance, branch_index: int) -> SandboxInstance:
        """Fork a sandbox workspace via CoW reflink or fast copy at turn k."""
        sb_id = f"{parent.sandbox_id}_b{branch_index}_{uuid.uuid4().hex[:6]}"
        workdir = self.root_dir / sb_id
        self._copy_tree_fast(parent.workdir, workdir)
        return SandboxInstance(
            sandbox_id=sb_id,
            workdir=workdir,
            base_env=parent.base_env,
            tools_dir=parent.tools_dir,
            use_bwrap=parent.use_bwrap,
            command_timeout_sec=parent.command_timeout_sec,
            wall_clock_cap_sec=parent.wall_clock_cap_sec,
            command_history=list(parent.command_history),
            initial_files=dict(parent.initial_files),
        )

    def release(self, instance: SandboxInstance) -> None:
        """Delete an ephemeral sandbox directory safely."""
        if instance.workdir.exists():
            shutil.rmtree(instance.workdir, ignore_errors=True)
