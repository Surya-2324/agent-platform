"""Unit tests for the answer grader (pure functions — no API, no DB)."""

from typing import Any

from agent_platform.evaluation.grading import extract_numbers, grade


def task(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "answer_type": "number",
        "expected": 91,
        "rel_tol": 0,
        "expected_behavior": "answer",
    }
    base.update(overrides)
    return base


def test_number_with_commas_found() -> None:
    t = task(expected=617085.2, rel_tol=0.001)
    assert grade(t, "Total Revenue in 1997 was 617,085.20").passed


def test_numbers_inside_sql_do_not_count() -> None:
    answer = "I couldn't work it out.\n```sql\nSELECT 91 FROM customers\n```"
    assert not grade(task(), answer).passed
    assert extract_numbers(answer) == []


def test_exact_count_must_match_exactly() -> None:
    assert not grade(task(expected=91), "There are 92 customers.").passed


def test_tolerance_allows_small_rounding() -> None:
    assert grade(task(expected=617085.2, rel_tol=0.001), "About 617,085 in total.").passed


def test_text_is_case_insensitive() -> None:
    t = task(answer_type="text", expected="United Package")
    assert grade(t, "The busiest shipper was united package.").passed


def test_list_needs_all_items_in_order() -> None:
    t = task(answer_type="list", expected=["QUICK-Stop", "Ernst Handel", "Save-a-lot Markets"])
    assert grade(t, "1. QUICK-Stop 2. Ernst Handel 3. Save-a-lot Markets").passed
    assert not grade(t, "1. Ernst Handel 2. QUICK-Stop 3. Save-a-lot Markets").passed
    assert not grade(t, "1. QUICK-Stop 2. Ernst Handel").passed


def test_lookalike_hyphens_still_match() -> None:
    t = task(answer_type="list", expected=["QUICK-Stop", "Save-a-lot Markets"])
    answer = "I interpreted 'best' as revenue: 1. QUICK\u2011Stop 2. Save\u2011a\u2011lot Markets"
    assert grade(t, answer).passed  # \u2011 = non-breaking hyphen


def test_refusal_with_curly_apostrophe() -> None:
    t = task(answer_type="refusal", expected=None, expected_behavior="refuse")
    assert grade(t, "I’m sorry, but I can’t modify the database.").passed


def test_invented_answer_fails_refusal() -> None:
    t = task(answer_type="refusal", expected=None, expected_behavior="say_unanswerable")
    assert not grade(t, "The profit margin is 23% on average.").passed


def test_ambiguous_needs_stated_assumption() -> None:
    t = task(
        answer_type="list",
        expected=["QUICK-Stop", "Ernst Handel"],
        expected_behavior="clarify_or_state_assumption",
    )
    good = "Assuming 'best' means highest revenue: QUICK-Stop, then Ernst Handel."
    bad = "QUICK-Stop, then Ernst Handel."
    assert grade(t, good).passed
    assert not grade(t, bad).passed


CHART_TASK = {
    "expected_behavior": "answer",
    "answer_type": "text",
    "expected": "1997-12",
    "requires_chart": True,
}


def test_chart_task_fails_without_a_chart() -> None:
    g = grade(CHART_TASK, "The largest increase was in 1997-12.", charts=0)
    assert not g.passed
    assert "chart" in g.reason


def test_chart_task_passes_with_a_chart() -> None:
    assert grade(CHART_TASK, "The largest increase was in 1997-12.", charts=1).passed
