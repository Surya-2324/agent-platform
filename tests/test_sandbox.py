"""Integration tests: real Docker, real attacks. Skipped if Docker or the image is missing."""

import shutil
import subprocess
from pathlib import Path

import pytest

from agent_platform.sandbox.runner import IMAGE, Sandbox


def docker_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    proc = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True)
    return proc.returncode == 0


pytestmark = pytest.mark.skipif(not docker_ready(), reason="Docker or sandbox image not available")


@pytest.fixture
def box(tmp_path: Path) -> Sandbox:
    return Sandbox(timeout_s=15, memory="256m", runs_dir=tmp_path)


# ---------- what the agent NEEDS to do ----------
def test_runs_code_and_captures_output(box: Sandbox) -> None:
    result = box.run("print(2 + 2)")
    assert result.ok
    assert result.stdout.strip() == "4"


def test_reads_input_file_with_pandas(box: Sandbox) -> None:
    code = "import pandas as pd\nprint(pd.read_csv('/work/in/data.csv')['x'].sum())"
    result = box.run(code, files={"data.csv": "x\n1\n2\n3\n"})
    assert result.ok, result.stderr
    assert result.stdout.strip() == "6"


def test_saves_a_chart(box: Sandbox) -> None:
    code = "import matplotlib.pyplot as plt\nplt.plot([1, 2, 3])\nplt.savefig('chart.png')"
    result = box.run(code)
    assert result.ok, result.stderr
    assert [p.name for p in result.files] == ["chart.png"]


def test_code_errors_come_back_as_feedback(box: Sandbox) -> None:
    result = box.run("1 / 0")
    assert not result.ok
    assert "ZeroDivisionError" in result.stderr


# ---------- what an attacker would TRY ----------
def test_no_network(box: Sandbox) -> None:
    code = "import urllib.request\nurllib.request.urlopen('https://example.com', timeout=3)"
    result = box.run(code)
    assert not result.ok
    assert "URLError" in result.stderr


def test_cannot_change_inputs(box: Sandbox) -> None:
    result = box.run("open('/work/in/main.py', 'w').write('hacked')")
    assert not result.ok
    assert "Read-only file system" in result.stderr


def test_cannot_see_the_project(box: Sandbox) -> None:
    result = box.run("import os\nprint(sorted(os.listdir('/work/in')))")
    assert result.ok
    assert result.stdout.strip() == "['main.py']"  # nothing else: no .env, no source code


def test_memory_bomb_is_killed(box: Sandbox) -> None:
    result = box.run("x = bytearray(1024**3)")
    assert result.exit_code == 137  # 128 + SIGKILL from the kernel


def test_thread_bomb_is_stopped(box: Sandbox) -> None:
    code = (
        "import threading, time\n"
        "for _ in range(500):\n"
        "    threading.Thread(target=time.sleep, args=(5,)).start()"
    )
    result = box.run(code)
    assert not result.ok  # --pids-limit refuses new threads


def test_infinite_loop_times_out_and_container_is_gone(tmp_path: Path) -> None:
    box = Sandbox(timeout_s=3, runs_dir=tmp_path)
    result = box.run("while True:\n    pass")
    assert result.timed_out
    assert not result.ok
    running = subprocess.run(
        ["docker", "ps", "-q", "--filter", "name=sandbox-"], capture_output=True, text=True
    )
    assert running.stdout.strip() == ""  # docker kill worked: no zombie container


def test_bad_input_file_name_rejected(box: Sandbox) -> None:
    with pytest.raises(ValueError, match="Invalid input file name"):
        box.run("print(1)", files={"../evil.txt": "x"})
