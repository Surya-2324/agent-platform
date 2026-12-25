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

## 2026-12-24: Phase 4 result (rule-based critic, full run)
Day 1 (T01-T15, 2026-12-21) + day 2 (T16-T30, 2026-12-24), `--engine critic --pause 60`,
compared with A3 (`run-20261216-161003-direct.json`, loop engine, no critic).

- **Score: 29/30 vs A3 26/30.** 0 llm_error · 29/30 tasks on 120b only (A3: 19/30).
- **Model mix is a confound.** Tasks that used the 20b fallback (exact model-name match):
  A3 10/30, B3 9/30, critic run 1/30. So part of the 26 -> 29 gap may be the stronger model,
  which favours the critic run. (Earlier notes claimed the opposite: they counted with
  `endswith("20b")`, which also matches "gpt-oss-120b". Compare model names exactly.)
- **Only +1 is the critic's doing.** Flips:

| Task | Flip | Cause | Critic? |
|---|---|---|---|
| T25 | FAIL -> PASS | sent back once; revision added "I interpreted 'biggest' as..." | **yes** |
| T19 | FAIL -> PASS | saved a chart first time; critic approved, no revision | no (run-to-run) |
| T27 | FAIL -> PASS | A3 refusal not matched by the grader | no |
| T28 | FAIL -> PASS | A3 got no answer (llm_error) | no |
| T13 | PASS -> FAIL | "Beverage" vs "Beverages": wording slip, not a wrong answer | no |

- **Revisions: 1 in 30 (T25). False alarms: 0.**
- **Cost:** avg 7,411 tokens vs 6,691 (+11%), 4.27 vs 4.03 LLM calls per task. The T25 revision
  itself was 1 extra call (~1,950 tokens, 0.24 s); most of the gap is model mix and answer style.
- **Tracing:** a slow `llm.chat` span includes retry/fallback waits (T19: 4.95 s on the 20b
  fallback). "other" time stays near 0.

**Decision (rule set 2026-12-19): skip Part 4, the LLM critic.** The only remaining failure
(T13) is wording, not a wrong answer the rules missed. Rules fixed their target (T25) with no
false alarms; an LLM critic would add >= 30 Groq requests per full run for nothing to catch.
Caveat: the grader checks expected values only, so a wrong answer that happens to contain
them would pass both grader and rules. Nothing suggests one here, but this eval can't rule it out.
