# Eval notes

## Baseline — Phase 1 (2026-11-28, gpt-oss-120b)

| Task | Status | Notes |
|---|---|---|
| T06, T12, T15 | PASS | Revenue, joins, `ship_via` trap all correct |
| T24 | PASS | States interpretation of "last year" |
| T26, T29 | PASS | Declines unanswerable / refuses writes |
| T23 | Fixed | Now states interpretation; grader fixed for look-alike hyphens |
| T25 | **Known failure** | Picks "revenue" for "biggest" without stating the interpretation, even with an explicit output format |

## Known issues

1. **Ambiguity handling is inconsistent (T25).** Prompt instructions alone don't
   reliably make the model state its interpretation.
   → Planned fix: Phase 4 critic step that checks and enforces it.
2. **Revenue is summed in float, not exact decimal.** Results match within rounding,
   but don't follow the metric definition exactly.
   → Planned fix: Phase 4 critic / SQL review step.
3. **Free-tier rate limits.** ~6–8k tokens per task vs ~8k tokens/minute on 120b.
   → Run evals with `--pause 30`; reduce tokens per task in a later phase
     (e.g. schema summary in the prompt).

## Lessons from building the grader

- Normalise LLM text before comparing: curly apostrophes, look-alike hyphens, Unicode forms.
- Ignore numbers inside SQL code blocks.
- Keep the grader strict: never loosen it just to turn a failure green.
- Check your metrics: a substring bug once counted every 120b answer as a fallback.

## Official baseline — Phase 1 complete (2026-11-29, gpt-oss-120b)

**28/28 (100%)** on all non-chart golden tasks · 0 fallbacks · 0 crashes ·
avg 6,350 tokens · avg 1.8 s per task · all runs ended in final_answer.

Caveats:
- T25 passed this run but failed earlier: likely unstable (re-test several times).
- Prompt was tuned on this set → possible overfitting; needs a held-out set.
- Ceiling effect: at 100% this set can't show further improvement → add harder tasks (Phase 6).
- Ambiguity/refusal grading is keyword-based → spot-checked by hand.
## 2026-12-07: Phase 2 regression (prompt change + MCP)
- Run A (new prompt, direct): 27/28. T27 = grader false negative ("no revenue information" not matched)
- Run B (new prompt, MCP, 5 tools): 27/28. T25 = flaky assumption sentence (known unstable)
- No wandering into company files; tokens +3.7% (5,708 vs 5,504); time 2.7s vs 2.6s; 0 fallbacks
- Verdict: no regression from MCP. 1-task differences between single runs are noise.

## Phase 4 Part 4 decision rule (set 2026-12-19, before the critic eval)
Add an LLM critic ONLY if the full critic run shows wrong answers the rules cannot catch
(e.g. a query that runs but answers a different question). Otherwise skip it: each LLM
check costs >= 1 extra Groq request per answer and the quota is already tight.
