"""Run untrusted Python (written by the model) inside a locked-down Docker container.

The code gets: Python + pandas + matplotlib, its input files (read-only), one output
folder (writable), a time limit, memory/CPU/process limits. It gets NO network,
NO access to the project, NO secrets, and the container is deleted after every run.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
RUNS_DIR = PROJECT_ROOT / ".sandbox_runs"  # on D:, git-ignored
IMAGE = "agent-sandbox:1"
MAX_OUTPUT_CHARS = 8_000
OUTPUT_SUFFIXES = {".png", ".csv", ".txt"}
MAX_KEPT_RUNS = 50


class SandboxError(RuntimeError):
    """The sandbox itself is broken (Docker missing, image not built), not the user's code."""


@dataclass(frozen=True)
class SandboxResult:
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool
    files: tuple[Path, ...] = ()

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out


def _text(value: bytes | str | None) -> str:
    """Timeouts may give bytes even in text mode, so normalise everything to str."""
    if value is None:
        return ""
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="replace")
    return value


def _cap(text: str) -> str:
    if len(text) <= MAX_OUTPUT_CHARS:
        return text
    return text[:MAX_OUTPUT_CHARS] + f"\n... (output truncated, {len(text)} characters in total)"


def prune_runs(runs_dir: Path, keep: int = MAX_KEPT_RUNS) -> int:
    """Delete the oldest run folders so at most `keep` remain. Returns how many were deleted."""
    if not runs_dir.exists():
        return 0
    runs = sorted((p for p in runs_dir.iterdir() if p.is_dir()), key=lambda p: p.stat().st_mtime)
    old = runs[: max(len(runs) - keep, 0)]
    for path in old:
        shutil.rmtree(path, ignore_errors=True)
    return len(old)


class Sandbox:
    def __init__(
        self,
        image: str = IMAGE,
        *,
        timeout_s: float = 20.0,
        memory: str = "512m",
        cpus: str = "1",
        pids_limit: int = 64,
        runs_dir: Path = RUNS_DIR,
        keep_runs: int = MAX_KEPT_RUNS,
    ) -> None:
        self.image = image
        self.timeout_s = timeout_s
        self.memory = memory
        self.cpus = cpus
        self.pids_limit = pids_limit
        self.runs_dir = runs_dir
        self.keep_runs = keep_runs

    def check(self) -> None:
        """Fail fast with a clear message if Docker or the image is missing."""
        try:
            proc = subprocess.run(
                ["docker", "image", "inspect", self.image], capture_output=True, timeout=30
            )
        except FileNotFoundError as exc:
            raise SandboxError("Docker is not installed or not on PATH.") from exc
        if proc.returncode != 0:
            raise SandboxError(
                f"Sandbox image '{self.image}' not found. "
                f"Build it: docker build -t {self.image} sandbox"
            )

    def _docker_args(self, name: str, work: Path) -> list[str]:
        return [
            "docker", "run", "--rm",
            "--name", name,                       # unique, so a timeout can kill THIS container
            "--network", "none",                  # no internet, no leaks
            "--read-only",                        # the container's own files can't change
            "--tmpfs", "/tmp:rw,size=64m",        # small in-memory scratch space
            "--memory", self.memory,
            "--memory-swap", self.memory,         # = memory: no swap to escape the limit
            "--cpus", self.cpus,
            "--pids-limit", str(self.pids_limit), # stops fork/thread bombs
            "--cap-drop", "ALL",                  # no special kernel powers
            "--security-opt", "no-new-privileges",
            "-v", f"{work / 'in'}:/work/in:ro",   # code + data: READ-ONLY
            "-v", f"{work / 'out'}:/work/out:rw", # charts: the only writable mount
            "--workdir", "/work/out",             # so plt.savefig("chart.png") lands in out/
            self.image,
            "python", "/work/in/main.py",
        ]  # fmt: skip

    def run(self, code: str, files: dict[str, str] | None = None) -> SandboxResult:
        """Run `code`; `files` are extra input files (name -> text) placed in /work/in."""
        prune_runs(self.runs_dir, keep=self.keep_runs - 1)  # make room for this run
        run_id = uuid.uuid4().hex[:12]
        work = self.runs_dir / run_id
        (work / "in").mkdir(parents=True)
        (work / "out").mkdir()
        (work / "in" / "main.py").write_text(code, encoding="utf-8")
        for name, content in (files or {}).items():
            if Path(name).name != name or name == "main.py":  # plain names only: no folders, no ../
                raise ValueError(f"Invalid input file name: {name!r}")
            (work / "in" / name).write_text(content, encoding="utf-8")

        name = f"sandbox-{run_id}"
        try:
            proc = subprocess.run(
                self._docker_args(name, work),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout_s,
            )
        except FileNotFoundError as exc:
            raise SandboxError("Docker is not installed or not on PATH.") from exc
        except subprocess.TimeoutExpired as exc:
            self._kill(name)  # the timeout only killed the CLI; the container is still running
            stderr = _text(exc.stderr) + f"\nTimed out after {self.timeout_s:g} seconds."
            return SandboxResult(
                -1, _cap(_text(exc.stdout)), _cap(stderr), True, self._outputs(work)
            )

        return SandboxResult(
            proc.returncode, _cap(proc.stdout), _cap(proc.stderr), False, self._outputs(work)
        )

    def _kill(self, name: str) -> None:
        try:
            subprocess.run(["docker", "kill", name], capture_output=True, timeout=15)
        except Exception:
            logger.exception("Could not kill sandbox container %s", name)

    def _outputs(self, work: Path) -> tuple[Path, ...]:
        out = work / "out"
        return tuple(
            sorted(p for p in out.iterdir() if p.is_file() and p.suffix in OUTPUT_SUFFIXES)
        )
