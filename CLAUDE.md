# CLAUDE.md

A data-analyst agent for the Northwind database: an LLM (Groq, via LiteLLM) answers business
questions with read-only SQL tools, a Python sandbox for charts, and company files. It is built
in phases (see `docs/design.md`); every change is judged by the golden eval set.

**Current status, next steps and open items: see `docs/status.md`** (read it first; update it at the end of each part).

## Commands (Windows, PowerShell; `uv` manages everything)

```powershell
uv run ruff format src tests scripts      # run all four before every commit
uv run ruff check src tests scripts
uv run mypy src tests scripts             # strict mode
uv run pytest                             # fast, no LLM; one sandbox test skips without Docker

docker compose up -d                      # Postgres (agent-db); wait for (healthy)
uv run python scripts/ask.py "How many customers are in Germany?"   # --engine loop|graph|critic, --mcp
uv run python scripts/run_eval.py --ids T19,T25 --engine critic --pause 60   # costs Groq quota
uv run python scripts/compare_runs.py --base OLD.json --new DAY1.json DAY2.json
uv run python scripts/show_trace.py --task T19
```

## Layout

- `src/agent_platform/agent/`: `loop.py` (original ReAct loop, `build_agent`, `mcp_agent`),
  `graph.py` (same agent in LangGraph, optional critic node), `critic.py` (rule-based answer
  checks), `prompts.py` (system prompt + `evals/metric_definitions.md`).
- `tools/`: `Tool`/`ToolRegistry`/`Toolbox` (`base.py`), SQL tools, `run_python`, MCP client.
- `mcp_servers/`: three stdio servers (sql, files, python). Also registered in Claude Desktop.
- `sandbox/runner.py`: Docker sandbox for model-written Python (image `agent-sandbox:1`).
- `observability/tracing.py`: hand-built JSONL tracer, written to `logs/traces/`.
- `evaluation/grading.py`: pure grader. `evals/tasks/golden_v1.jsonl` is the 30-task set the
  eval uses; `evals/results/` holds committed run results.

## Rules

- **The agent's database login is read-only** (`agent_database_url`). Never give the agent the
  admin URL; tools also accept only a single `SELECT`/`WITH` (`clean_select` in `tools/sql.py`).
- **Do the maths in SQL or `run_python`, never in the model's head.** The critic flags numbers
  that appear in no tool result.
- **Never loosen the grader to turn a failure green.** A wording slip (T13 "Beverage" vs
  "Beverages") stays a fail. Fix the agent or the prompt instead.
- **`loop.Agent` and `GraphAgent` must behave identically** without the critic:
  `tests/test_agent.py` runs every test on both engines. Keep it that way.
- **Tests use fakes, never the real LLM** (`FakeModel`, `reply`, `call` in `tests/test_agent.py`).
- Tool errors are returned as `ToolResult(False, ...)` feedback, never raised to the agent.

## Evals and the Groq quota

- Free tier: **100 requests/day and 8,000 tokens/minute per model**. One task is about
  4–6 requests and 6–10k tokens, so a full 30-task run does not fit in one day: split it
  (T01–T15, T16–T30) and merge with `compare_runs.py --new A.json B.json`.
- When quota runs out, the client falls back to `gpt-oss-20b`; a run that is mostly fallback
  measures the small model. Check the model mix before comparing scores.
- Exclude `llm_error` tasks from conclusions and rerun only those; never rerun real failures.
- Decide success criteria before a run and write them in `docs/eval-notes.md` (see the
  Phase 4 decision rule). Record each run's conclusion there too.
- Don't commit one-off smoke-test results; keep `evals/results/` for real runs.

## Gotchas

- **Docker Desktop is installed at `D:\Docker`**, not `C:\Program Files`. It stops on reboot:
  start it, then `docker compose up -d`. `run_eval.py` aborts early if the DB or sandbox is down.
- Long eval runs started from a Claude session die if the session ends; prefer the user's terminal.
- **Pre-commit's end-of-file fixer** rejects eval result JSON (no final newline): add one before
  committing, or re-stage and commit again.
- In PowerShell, `git commit -F -` with a here-string fails; write the message to a file and
  use `git commit -F <file>`.
- In traces, retry and rate-limit waits are counted inside `llm.chat` spans, not in "other".
- Postgres `ROUND(x, 2)` fails on the float money columns; cast first: `ROUND(x::numeric, 2)`.
- `.env` holds secrets (never commit it). `config.py` also requires `AGENT_DB_PASSWORD`,
  which `.env.example` does not list yet.
