from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import tempfile
import time


@dataclass(frozen=True)
class SandboxResult:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool
    elapsed_ms: float


class OverlaySandboxRunner:
    """Isolated rollout sandbox with read-only warm dependency cache and immutable test restoration."""

    def __init__(
        self,
        warm_deps_ro_dir: Path,
        tmpfs_root: Path | None = None,
        command_timeout_s: float = 30.0,
        use_bwrap: bool = True,
    ) -> None:
        self.warm_deps_ro_dir = Path(warm_deps_ro_dir)
        self.tmpfs_root = Path(tmpfs_root) if tmpfs_root is not None else Path(tempfile.gettempdir())
        self.command_timeout_s = command_timeout_s
        self.use_bwrap = use_bwrap and (shutil.which("bwrap") is not None)

    def create_workspace(self, repo_snapshot_ro: Path, rollout_id: str) -> Path:
        """Create an isolated writable upperdir copied from a read-only repo snapshot."""
        workdir = self.tmpfs_root / f"rollout_{rollout_id}"
        if workdir.exists():
            shutil.rmtree(workdir)
        shutil.copytree(repo_snapshot_ro, workdir, symlinks=True)
        return workdir

    def restore_immutable_tests(self, workdir: Path, clean_tests_ro: Path, rel_test_path: str = "tests") -> None:
        """Overwrite any agent-modified test directory with the clean read-only grader tests."""
        dst = workdir / rel_test_path
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(clean_tests_ro, dst, symlinks=True)

    def run_command(self, workdir: Path, argv: list[str]) -> SandboxResult:
        """Execute a command with read-only warm deps mounted and private writable workdir."""
        t0 = time.perf_counter()
        if self.use_bwrap:
            cmd = [
                "bwrap",
                "--unshare-net",
                "--die-with-parent",
                "--ro-bind",
                "/usr",
                "/usr",
                "--ro-bind",
                "/bin",
                "/bin",
                "--ro-bind",
                "/lib",
                "/lib",
                "--ro-bind",
                str(self.warm_deps_ro_dir),
                "/opt/warm_deps",
                "--bind",
                str(workdir),
                "/workspace",
                "--chdir",
                "/workspace",
                "--tmpfs",
                "/tmp",
                "--",
                *argv,
            ]
            if Path("/lib64").exists():
                cmd[4:4] = ["--ro-bind", "/lib64", "/lib64"]
            cwd = None
        else:
            cmd = argv
            cwd = str(workdir)

        try:
            proc = subprocess.run(
                cmd,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=self.command_timeout_s,
                check=False,
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SandboxResult(
                returncode=proc.returncode,
                stdout=proc.stdout,
                stderr=proc.stderr,
                timed_out=False,
                elapsed_ms=elapsed,
            )
        except subprocess.TimeoutExpired as exc:
            elapsed = (time.perf_counter() - t0) * 1000.0
            return SandboxResult(
                returncode=-1,
                stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
                timed_out=True,
                elapsed_ms=elapsed,
            )

    def cleanup(self, workdir: Path) -> None:
        if workdir.exists():
            shutil.rmtree(workdir, ignore_errors=True)
