# Project status (as of 2026-12-25)

Update this file at the end of every part; CLAUDE.md points here.

## Where we are

**Done and pushed:**
- Phase 0–1: design doc, golden set (30 tasks), LLM client with retries/fallback, ReAct loop.
- Phase 2: read-only DB login, guardrails, grader + eval scripts, MCP servers (sql, files).
- Phase 3: Docker sandbox + `run_python` tool; agent gets charts; third MCP server (python,
  returns real images in Claude Desktop). Direct vs MCP: 26/30 each, MCP is safe.
- Phase 4: same agent rebuilt in LangGraph (`GraphAgent`, parity-tested against the loop),
  plus a rule-based critic (`--engine critic`): checks chart saved, "I interpreted…" for
  ambiguous words, no invented numbers, SQL shown. Up to 2 revisions; never returns
  worse than the draft.
  **Result: 29/30 vs 26/30 baseline, but only +1 (T25) is due to the critic**; the other
  flips were noise or old Groq outages. 1 revision in 30 tasks, 0 false alarms, +11% tokens
  (6,691 -> 7,411 avg). The critic run used the main 120B model only on 29 of 30 tasks,
  so the score measures the main model, not the 20b fallback.
  **Decision (rule set before the run): skip Part 4, the LLM critic.** Only failure left is
  T13, a wording slip ("Beverage" vs "Beverages").
- Phase 5 Part 1: hand-built tracer (spans to `logs/traces/*.jsonl`), on by default in
  `run_eval.py` (`--no-trace` to skip), `scripts/show_trace.py` viewer.

- Phase 5 Part 2a/2b: Phoenix 23.3.0 in docker-compose (`agent-phoenix`, UI + OTLP/HTTP on
  127.0.0.1:6006 only, image pinned, data in the `phoenixdata` volume). Login is off
  (`PHOENIX_ENABLE_AUTH: "false"`): this version turns it on by default inside a container,
  which made trace export fail with 401. OpenTelemetry SDK + OTLP/HTTP exporter installed
  (1.46.2); a test span exported successfully.

**Next:** Phase 5 Part 2c: export the agent's spans to Phoenix via OpenTelemetry.

**Open items:**
- `.env.example` is missing `AGENT_DB_USER` / `AGENT_DB_PASSWORD` (config.py needs them).
- `ask.py` is not traced yet (needs its own `agent.run` root span).
- `evals/tasks/golden_v2.jsonl` exists but is unused; its purpose isn't documented.
- Correction to earlier notes: in traces, retry/rate-limit waits are counted INSIDE
  `llm.chat` spans, not in "other" time (seen in T19: 4.95 s llm span, other 0.1 s).
