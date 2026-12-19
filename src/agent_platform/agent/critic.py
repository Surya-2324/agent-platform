"""Rule-based critic: cheap, instant checks that the answer did everything the question asked.

No LLM, so it is free, deterministic and never flaky. Each rule targets a failure we have
SEEN in evals (T19: no chart, T25: no interpretation) or a core rule (no invented numbers).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from agent_platform.agent.loop import Step

CHART_WORDS = re.compile(r"\b(plot|chart|graph|visuali[sz]e)\b", re.IGNORECASE)
AMBIGUOUS_WORDS = re.compile(r"\b(best|biggest|top|most popular|last year)\b", re.IGNORECASE)
CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
DATES = re.compile(r"\b\d{4}-\d{2}(?:-\d{2})?\b")  # 1997-12 is a label, not a quantity
THIN_SPACE_IN_NUMBER = re.compile(r"(?<=\d)[\u00a0\u202f\u2009](?=\d{3}(?!\d))")  # 141 396.74
NUMBER = re.compile(r"(\d[\d,]*(?:\.\d+)?)(\s?%)?")  # group 2: is it a percentage?
LIST_MARKER = re.compile(r"^\s*\d{1,2}[.)]\s", re.MULTILINE)  # "1. QUICK-Stop": not a claim
# Look-alike dashes LLMs often produce: "1997\u201112" must still be seen as the date 1997-12
DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
# "I can't answer that": then a chart or an interpretation would make no sense
DECLINED = re.compile(
    r"\b(can't|cannot|can not|unable to|not (?:available|possible)"
    r"|(?:doesn't|does not|don't|do not) (?:have|contain|include|cover)"
    r"|no (?:\w+ ){0,2}(?:data|information))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Review:
    problems: tuple[str, ...] = ()

    @property
    def approved(self) -> bool:
        return not self.problems


def _find_numbers(text: str) -> list[tuple[str, bool]]:
    """(number, is it a percentage?) without thousands separators or date labels."""
    text = THIN_SPACE_IN_NUMBER.sub("", DATES.sub(" ", text.translate(DASHES)))
    return [(m.replace(",", ""), bool(percent)) for m, percent in NUMBER.findall(text)]


def numbers_in(text: str) -> list[str]:
    """Numbers as written ('141396.74', '91'), without thousands separators or date labels."""
    return [value for value, _ in _find_numbers(text)]


def _grounded(value: str, is_percent: bool, sources: set[float]) -> bool:
    """True if some source number, rounded like the answer, equals it (128809.7899 ~ 128809.79).
    A percentage may also come from a fraction: 0.125 in the data, 12.5% in the answer."""
    n = float(value)
    decimals = len(value.split(".")[1]) if "." in value else 0
    return any(
        round(s, decimals) == n or (is_percent and round(s * 100, decimals) == n) for s in sources
    )


def review_answer(question: str, answer: str, steps: Sequence[Step], context: str = "") -> Review:
    """Check one final answer. `context` = text the agent was allowed to know (definitions)."""
    problems: list[str] = []
    prose = CODE_BLOCK.sub(" ", answer)  # numbers inside the SQL are not claims
    used_data = any(s.tool in ("run_sql", "run_python") and s.ok for s in steps)

    declined = not used_data and bool(DECLINED.search(prose.replace("\u2019", "'")))
    chart_saved = any(s.tool == "run_python" and s.ok and ".png" in s.result for s in steps)

    if CHART_WORDS.search(question) and not chart_saved and not declined:
        problems.append(
            "The question asks for a chart, but no chart was saved. "
            "Use run_python and save it with plt.savefig('<name>.png')."
        )

    word = AMBIGUOUS_WORDS.search(question)
    asks_user = "?" in prose and not used_data  # a clarifying question is allowed instead
    if word and "interpret" not in answer.lower() and not asks_user and not declined:
        w = word.group(0)
        problems.append(
            f"The question uses the ambiguous word '{w}'. "
            f"Start the answer with: I interpreted '{w}' as <meaning>."
        )

    allowed = " ".join([question, context, *(s.result for s in steps)])
    sources = {float(v) for v in numbers_in(allowed)}
    claims = dict.fromkeys(_find_numbers(LIST_MARKER.sub(" ", prose)))
    ungrounded = [v for v, percent in claims if not _grounded(v, percent, sources)]
    if ungrounded:
        problems.append(
            "These numbers do not appear in any tool result: "
            + ", ".join(ungrounded[:5])
            + ". Only report numbers a query returned, or run a query that returns them."
        )

    if used_data and "```" not in answer:
        problems.append("Show the SQL you used in a ```sql code block.")

    return Review(tuple(problems))
