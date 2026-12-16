"""run_python: fast unit tests with fakes, plus one real-sandbox integration test."""

from decimal import Decimal
from pathlib import Path
from typing import Any

import psycopg
import pytest

from agent_platform.sandbox.runner import Sandbox, SandboxError, SandboxResult
from agent_platform.tools.python_tool import RunPython, RunPythonArgs


class FakeDb:
    def __init__(
        self,
        columns: list[str] | None = None,
        rows: list[tuple[Any, ...]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.columns = columns or ["x"]
        self.rows = rows or []
        self.error = error
        self.queries: list[str] = []

    def fetch(
        self, query: str, params: tuple[Any, ...] | None = None, max_rows: int = 50
    ) -> tuple[list[str], list[tuple[Any, ...]], bool]:
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.columns, self.rows, False


class FakeBox:
    def __init__(self, result: SandboxResult | None = None, error: Exception | None = None):
        self.result = result or SandboxResult(0, "", "", False)
        self.error = error
        self.calls: list[tuple[str, dict[str, str]]] = []

    def run(self, code: str, files: dict[str, str] | None = None) -> SandboxResult:
        self.calls.append((code, files or {}))
        if self.error:
            raise self.error
        return self.result


def run(db: FakeDb, box: FakeBox, code: str = "print(1)", sql: str | None = None) -> Any:
    return RunPython(db, box).run(RunPythonArgs(code=code, sql=sql))


def test_sql_result_becomes_exact_csv() -> None:
    db = FakeDb(["month", "revenue"], [("1997-01", Decimal("61258.07")), ("1997-02", None)])
    box = FakeBox(SandboxResult(0, "ok\n", "", False))
    result = run(db, box, sql="SELECT month, revenue FROM t")
    assert box.calls[0][1]["data.csv"] == "month,revenue\n1997-01,61258.07\n1997-02,\n"
    assert "2 rows" in result.content


def test_no_sql_means_no_input_files() -> None:
    box = FakeBox(SandboxResult(0, "1\n", "", False))
    run(FakeDb(), box)
    assert box.calls[0][1] == {}


def test_write_sql_rejected_before_anything_runs() -> None:
    db, box = FakeDb(), FakeBox()
    result = run(db, box, sql="DELETE FROM orders")
    assert not result.ok
    assert "read-only" in result.content
    assert db.queries == [] and box.calls == []


def test_sql_error_is_feedback() -> None:
    db, box = FakeDb(error=psycopg.Error("column x does not exist")), FakeBox()
    result = run(db, box, sql="SELECT x FROM t")
    assert not result.ok
    assert "SQL error" in result.content and box.calls == []


def test_output_and_files_reported() -> None:
    box = FakeBox(SandboxResult(0, "42\n", "", False, (Path("run/out/chart.png"),)))
    result = run(FakeDb(), box)
    assert result.ok
    assert "42" in result.content and "chart.png" in result.content


def test_error_shows_the_end_of_the_traceback() -> None:
    stderr = "Traceback...\n" + "x" * 5_000 + "\nZeroDivisionError: division by zero"
    result = run(FakeDb(), FakeBox(SandboxResult(1, "", stderr, False)))
    assert not result.ok
    assert "ZeroDivisionError" in result.content
    assert len(result.content) < 3_000


def test_timeout_explained() -> None:
    result = run(FakeDb(), FakeBox(SandboxResult(-1, "", "", True)))
    assert not result.ok and "Timed out" in result.content


def test_memory_kill_explained() -> None:
    result = run(FakeDb(), FakeBox(SandboxResult(137, "", "", False)))
    assert not result.ok and "too much memory" in result.content


def test_sandbox_down_is_feedback() -> None:
    result = run(FakeDb(), FakeBox(error=SandboxError("Docker is not installed")))
    assert not result.ok and "unavailable" in result.content


def test_silent_code_gets_a_hint() -> None:
    result = run(FakeDb(), FakeBox(SandboxResult(0, "", "", False)))
    assert "print()" in result.content


def test_real_sandbox_reads_the_csv(tmp_path: Path) -> None:
    box = Sandbox(timeout_s=20, runs_dir=tmp_path)
    try:
        box.check()
    except SandboxError:
        pytest.skip("Docker or sandbox image not available")
    db = FakeDb(["revenue"], [(Decimal("10.50"),), (Decimal("20.25"),)])
    code = "import pandas as pd\nprint(pd.read_csv('/work/in/data.csv')['revenue'].sum())"
    result = RunPython(db, box).run(RunPythonArgs(code=code, sql="SELECT revenue FROM t"))
    assert result.ok, result.content
    assert "30.75" in result.content
