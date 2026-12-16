"""prune_runs keeps only the newest run folders."""

import os
from pathlib import Path

from agent_platform.sandbox.runner import prune_runs


def test_prune_keeps_the_newest(tmp_path: Path) -> None:
    for i in range(5):
        run = tmp_path / f"run{i}"
        run.mkdir()
        os.utime(run, (1_000 + i, 1_000 + i))  # run4 is the newest
    assert prune_runs(tmp_path, keep=3) == 2
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run2", "run3", "run4"]


def test_prune_missing_folder_is_fine(tmp_path: Path) -> None:
    assert prune_runs(tmp_path / "does-not-exist") == 0
