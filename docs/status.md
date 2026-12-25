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
  (6,691 -> 7,411 avg). Model mix favours the critic run: tasks on the 20b fallback were
  A3 10/30, B3 9/30, critic 1/30 (exact name match; a substring check once counted 120b
  as 20b), so part of the 26 -> 29 gap may be the stronger model.
  **Decision (rule set before the run): skip Part 4, the LLM critic.** Only failure left is
  T13, a wording slip ("Beverage" vs "Beverages").
- Phase 5 Part 1: hand-built tracer (spans to `logs/traces/*.jsonl`), on by default in
  `run_eval.py` (`--no-trace` to skip), `scripts/show_trace.py` viewer.

- Phase 5 Part 2a/2b: Phoenix 23.3.0 in docker-compose (`agent-phoenix`, UI + OTLP/HTTP on
  127.0.0.1:6006 only, image pinned, data in the `phoenixdata` volume). Login is off
  (`PHOENIX_ENABLE_AUTH: "false"`): this version turns it on by default inside a container,
  which made trace export fail with 401. OpenTelemetry SDK + OTLP/HTTP exporter installed
  (1.46.2).
- Phase 5 Part 2c–2f: `OtelTracer` (OpenInference attribute names, so Phoenix shows model,
  tokens, input/output), `CompositeTracer` (JSONL + Phoenix), `SpanTracer` protocol.
  `--otel` on `run_eval.py` and `ask.py` (both flush on exit, even after a crash); `ask.py`
  is now traced too (JSONL by default, `--no-trace` to skip). Endpoint is 127.0.0.1, not
  localhost (IPv6 on Windows). Checked live: every LLM/tool span nests under its
  `agent.run` (one trace per question). The rule-based critic has no span of its own;
  a revision shows as an extra `llm.chat`.

**Next:** Phase 5 Part 3.

**Open items:**
- `.env.example` is missing `AGENT_DB_USER` / `AGENT_DB_PASSWORD` (config.py needs them).
- `evals/tasks/golden_v2.jsonl` exists but is unused; its purpose isn't documented.
- Correction to earlier notes: in traces, retry/rate-limit waits are counted INSIDE
  `llm.chat` spans, not in "other" time (seen in T19: 4.95 s llm span, other 0.1 s).
