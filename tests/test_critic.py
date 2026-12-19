"""The rule-based critic: each rule fires when it should, and stays quiet when it shouldn't."""

import pytest

from agent_platform.agent.critic import numbers_in, review_answer
from agent_platform.agent.loop import Step

SQL = "\n```sql\nSELECT 1\n```"
CHART_STEP = Step("run_python", "{}", True, "Output:\n...\nSaved files: out/chart.png")
SQL_STEP = Step("run_sql", "{}", True, "month | revenue\n1997-12 | 71398.4284\n1997-11 | 43533.81")


def sql(result: str) -> list[Step]:
    return [Step("run_sql", "{}", True, result)]


def test_good_answer_is_approved() -> None:
    review = review_answer("Revenue in 1997-12?", "Revenue was 71,398.43." + SQL, [SQL_STEP])
    assert review.approved


# ---------------- chart ----------------


def test_missing_chart_is_flagged() -> None:
    review = review_answer("Plot monthly revenue for 1997.", "Done." + SQL, [SQL_STEP])
    assert any("chart" in p for p in review.problems)


def test_saved_chart_passes() -> None:
    review = review_answer(
        "Plot monthly revenue.", "Saved chart.png." + SQL, [SQL_STEP, CHART_STEP]
    )
    assert review.approved


# ---------------- interpretation ----------------


def test_ambiguous_word_needs_interpretation() -> None:
    review = review_answer("What is our biggest product?", "Côte de Blaye." + SQL, [SQL_STEP])
    assert any("biggest" in p for p in review.problems)


def test_interpretation_satisfies_the_rule() -> None:
    answer = "I interpreted 'biggest' as highest revenue. Côte de Blaye." + SQL
    assert review_answer("What is our biggest product?", answer, [SQL_STEP]).approved


def test_clarifying_question_is_accepted() -> None:
    answer = "Which year do you mean by 'last year'?"
    assert review_answer("How did sales do last year?", answer, []).approved


def test_question_mark_after_using_data_does_not_excuse_it() -> None:
    answer = "It is Côte de Blaye. Anything else?" + SQL
    assert not review_answer("What is our biggest product?", answer, [SQL_STEP]).approved


# ---------------- declining ----------------


@pytest.mark.parametrize(
    "answer",
    [
        "I can\u2019t answer that: the database has no cost data.",
        "The data does not contain costs, so profit is unknown.",
        "There is no profit information available.",
    ],
)
@pytest.mark.parametrize("question", ["Plot our profit margin.", "What is our best margin?"])
def test_declining_needs_no_chart_or_interpretation(question: str, answer: str) -> None:
    assert review_answer(question, answer, []).approved


def test_declining_after_using_data_is_still_flagged() -> None:
    answer = "The revenue is below, but I cannot draw it." + SQL
    assert not review_answer("Plot monthly revenue.", answer, [SQL_STEP]).approved


# ---------------- grounding ----------------


def test_invented_number_is_flagged() -> None:
    review = review_answer("Revenue in 1997-12?", "Revenue was 99,999.99." + SQL, [SQL_STEP])
    assert any("99999.99" in p for p in review.problems)


def test_numbers_in_sql_and_dates_are_not_claims() -> None:
    answer = "The best month was 1997-12.\n```sql\nSELECT 12345 LIMIT 7\n```"
    assert review_answer("Which month had the most revenue?", answer, [SQL_STEP]).approved


def test_numbers_from_the_question_are_allowed() -> None:
    answer = "The data does not cover 2005, so I cannot answer."
    assert review_answer("Total revenue in 2005?", answer, []).approved


@pytest.mark.parametrize("dash", ["-", "\u2010", "\u2011", "\u2013"])
def test_month_with_any_dash_is_a_label(dash: str) -> None:
    answer = f"It was 1997{dash}12." + SQL
    assert review_answer("Which month was highest?", answer, [SQL_STEP]).approved


def test_list_numbering_is_not_a_claim() -> None:
    answer = "\n".join(f"{i}. Customer" for i in range(1, 11)) + SQL
    assert review_answer("List the customers.", answer, sql("Customer")).approved


def test_invented_number_inside_a_list_is_still_flagged() -> None:
    answer = "1. QUICK-Stop: 999.99" + SQL
    review = review_answer("List the customers.", answer, sql("QUICK-Stop | 110277.31"))
    assert "999.99" in review.problems[0]


@pytest.mark.parametrize("source", ["0.125", "12.5"])
def test_percentage_from_fraction_or_percent(source: str) -> None:
    assert review_answer("What share?", "It is 12.5%." + SQL, sql(source)).approved


@pytest.mark.parametrize("answer", ["It is 12.5.", "It is 13.5%."])
def test_fraction_does_not_excuse_other_numbers(answer: str) -> None:
    assert not review_answer("What share?", answer + SQL, sql("0.125")).approved


def test_numbers_in_handles_separators() -> None:
    assert numbers_in("141\u202f396.74 and 1,265,793.04 in 1997-12") == ["141396.74", "1265793.04"]


# ---------------- SQL shown ----------------


def test_missing_sql_is_flagged() -> None:
    review = review_answer("Revenue in 1997-12?", "Revenue was 71,398.43.", [SQL_STEP])
    assert any("SQL" in p for p in review.problems)
