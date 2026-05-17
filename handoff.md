# FX Strategy Generation Engine — Session Handoff

**Date:** 2026-05-16
**Branch:** master
**Last Commit:** `4069368` — docs: update system_architecture.md to reflect Phase 1 single-hypothesis design

---

## What Was Completed

### Phase 1: State Schema Updates (v2 Single-Pipeline Support)
- [x] `core/state.py` — Extended schema:
  - `ResearchPlan` model (theme, pairs, horizon, risk constraints, sources, num hypotheses = 3)
  - `PipelineResult` model (encapsulated pipeline outcome)
  - `StrategyState` TypedDict with single-pipeline execution fields:
    - `pipeline_stopped: bool` — explicit stop signal for Reject & Stop
    - `hypothesis`, `attempt`, `strategy_versions`, `critique_history`
    - `current_strategy_spec`, `current_backtest_results`, `backtest_code`, `backtest_error`
    - `loop_exit_reason`, `human_decision_gate2`, `human_notes_gate2`, `strategy_card`
  - `Hypothesis`, `StrategySpec`, `BacktestResults`, `Critique`, `CritiqueIssue` models

### Phase 2: Prompt Files (7 Base + 4 Variants)
- [x] `prompts/planner.txt` — Query planning (natural language → structured ResearchPlan)
- [x] `prompts/source_parser.txt` — Data compression (raw data → relevant facts)
- [x] `prompts/research.txt` — Hypothesis generation from compressed sources
- [x] `prompts/strategy_designer.txt` — Hypothesis → executable strategy spec
- [x] `prompts/backtest.txt` — Signal logic generation (compute_indicators + generate_signals)
- [x] `prompts/risk_critic.txt` — Backtest evaluation (7 ordered checks)
- [x] `prompts/strategy_card.txt` — Markdown strategy card generation
- [x] `prompts/strategy_designer_cot.txt` — Chain-of-Thought variant
- [x] `prompts/strategy_designer_fewshot.txt` — Few-shot variant with 2 examples
- [x] `prompts/risk_critic_cot.txt` — Chain-of-Thought variant
- [x] `prompts/risk_critic_fewshot.txt` — Few-shot variant with 2 examples

### Phase 3: Planner Agent
- [x] `agents/planner.py` — Parses raw_query → structured ResearchPlan via LLM

### Phase 3.5: Data Router Agent
- [x] `agents/data_router.py` — Deterministic routing layer (no LLM):
  - Extracts unique currencies from `target_pairs` (e.g., `EURUSD` → `EUR` + `USD`)
  - Maps currencies to FX tickers (`=X` suffix), FRED yield series, and COT codes
  - Demo scope: 4 major currencies (USD, EUR, GBP, JPY)
  - Generates contextual Tavily and arXiv search queries
  - Outputs structured `DataRequest` consumed by source parser

### Phase 4: Source Parser Agents
- [x] `agents/source_parser.py` — Dynamic tool fetching + parallel LLM parsing:
  - 5 source tools: Tavily, arXiv, FX data, FRED, COT
  - ThreadPoolExecutor for both fetch and parse phases
  - Graceful error handling per source

### Phase 5: Research Agent
- [x] `agents/research.py` — Consumes parsed sources → ranked candidate hypotheses
  - Validates each hypothesis against `Hypothesis` Pydantic model

### Phase 6: Pipeline Subgraph (Phase 2 — Kept for Future)
- [x] `graph/subgraph.py` — Isolated strategy pipeline (`PipelineState` TypedDict):
  - **Unused in Phase 1** — all pipeline nodes are inlined into main graph
  - Preserved for Phase 2 parallel multi-hypothesis execution
  - Nodes: `strategy_designer` → `backtest` → `risk_critic` → `human_gate_2` → `strategy_card_writer`
  - Reflexion loop: max 3 attempts, stuck loop detection, rolling critique summary
  - Gate #2 interrupt: approve / modify / reject

### Phase 7: Remaining Agents
- [x] `agents/strategy_designer.py` — DONE (from earlier)
- [x] `agents/risk_critic.py` — DONE (from earlier)
- [x] `agents/backtest.py` — Signal code generation + sandbox execution:
  - Invokes LLM with `prompts/backtest.txt` to generate `compute_indicators` and `generate_signals`
  - Wraps generated code in `backtest_runner/template.py` scaffold
  - Runs via `backtest_runner/sandbox.py` with 30s timeout
  - One automatic retry on sandbox failure
  - Falls back to zeroed metrics on persistent failure
- [x] `agents/strategy_card.py` — Markdown strategy card generation:
  - Consumes hypothesis, final spec, backtest results, critique history, iteration history
  - Generates human-readable strategy card via LLM with `prompts/strategy_card.txt`

### Phase 8: Main Graph Builder
- [x] `graph/builder.py` — Main `StateGraph` with inlined pipeline nodes:
  - Flow: `planner` → `data_router` → `source_parser` → `research` → `human_gate_1` → `prepare_pipeline_data` → `strategy_designer` → `backtest` → `risk_critic` → `human_gate_2` → `strategy_card_writer` → `finalize`
  - Gate #1: radio buttons enforce exactly 1 hypothesis selection (of 3 generated)
  - Three explicit actions: **Approve Selected**, **Reject & Redirect**, **Reject & Stop**
  - `Reject & Stop` sets `pipeline_stopped=True` and routes to END
  - `Reject & Redirect` updates `raw_query` and loops back to `research`
  - Reflexion loop: `risk_critic` conditionally routes back to `strategy_designer` (max 3 attempts)
  - Checkpointer: `MemorySaver()` (ephemeral, Phase 2 will use `SqliteSaver`)

### Phase 9: Streamlit UI
- [x] `app.py` — Full Streamlit entry point:
  - Query input with example prompt
  - "Run Pipeline" button streams graph up to first interrupt
  - Planner Preview expander (theme, pairs, horizon, sources, num hypotheses)
  - Gate #1: **radio buttons** enforce exactly 1 hypothesis selection (of 3)
  - Three action buttons: **Approve Selected**, **Reject & Redirect**, **Reject & Stop**
  - `Reject & Redirect` reveals text input for new query on-demand
  - Gate #2: strategy spec JSON, backtest results JSON, critique verdict, iteration history; Approve / Modify / Reject
  - Final output: rendered markdown strategy card in expander
  - `_resume_and_check_interrupts(decision)` helper: encapsulates repeated stream resume + interrupt check + rerun pattern (eliminated ~60 lines of duplication)
  - Thread-scoped state via `uuid.uuid4()`

### Phase 10: Integration Tests
- [x] `tests/test_integration.py` — pytest suite:
  - `ResearchPlan` model instantiation
  - `PipelineResult` model instantiation
  - `Hypothesis` validation
  - `StrategySpec` validation
  - Backtest sandbox smoke test
  - Main graph compilation (`build_graph`)
  - Pipeline subgraph compilation (`build_pipeline_subgraph`)
- [x] `tests/run_smoke_tests.py` — Standalone smoke test runner
- [x] `tests/smoke_test.py` — End-to-end test script (happy path + reject paths)

### Recent Fixes & Refactors
- [x] **Markdown fence stripping** — `core/llm.py`: Added `strip_markdown_fences()` helper; all agents now strip ` ```json ... ``` ` wrappers before JSON parsing
- [x] **Research agent fallback** — `agents/research.py`: Auto-fills missing fields (rationale, evidence, pairs, horizon, confidence) with defaults when LLM output is incomplete
- [x] **Risk critic normalization** — `agents/risk_critic.py`: Normalizes `specific_issues` from strings to `CritiqueIssue` dicts; ensures `reasoning` field exists
- [x] **Helper extraction** — `app.py`: Extracted `_resume_and_check_interrupts()` to eliminate duplicated stream resume boilerplate across 6+ UI handlers

### LangSmith + PromptFoo Integration
- [x] `requirements.txt` — Added `langsmith>=0.1.0`, `promptfoo>=0.100.0`
- [x] `core/config.py` — Added LangSmith env vars (project: `fx-strategy-engine`)
- [x] `core/llm.py` — Added langsmith imports, refactored to kwargs dict
- [x] `agents/strategy_designer.py` — Full agent with `@traceable(run_type="llm")`
- [x] `agents/risk_critic.py` — Full agent with `@traceable(run_type="llm")`
- [x] `evals/promptfooconfig.yaml` — 3 providers (Ring, Gemini, DeepSeek via OpenRouter)
- [x] `evals/strategy_designer_tests.yaml` — 5 test cases × 3 prompt variants
- [x] `evals/risk_critic_tests.yaml` — 5 test cases × 3 prompt variants
- [x] `evals/run_evals.py` — Runner script: 30 eval combos, summary table, exit codes

### Existing Components (Previously Built)
- [x] `core/config.py` — Env vars, timeouts, model names
- [x] `core/llm.py` — OpenRouter LLM factory
- [x] `tools/` — Tavily, arXiv, FX data, FRED, COT (all return strings)
- [x] `backtest_runner/template.py` — Fixed backtest scaffold
- [x] `backtest_runner/sandbox.py` — Subprocess executor with timeout

---

## What's In Progress

**ALL PHASES COMPLETE.** Phases 1–10 are implemented and committed. No active development in progress.

---

## Known Issues / Technical Debt

| Issue | Location | Severity | Notes |
|-------|----------|----------|-------|
| Backtest template robustness | `backtest_runner/template.py` | ✅ FIXED | Now enforces stop-loss, max-hold-period, position sizing from spec, session filters, and proper 70/30 IS/OOS Sharpe split. JPY-aware pip multiplier (100 vs 10,000). |
| COT data parsing is brittle | `tools/cot_data.py` | Medium | Scrapes HTML from `cftc.gov` and parses with pipe-delimited `pd.read_csv`. Will break if CFTC changes page layout or file format. |
| Persistent checkpointer | `graph/builder.py` | Medium | Currently uses `MemorySaver` (ephemeral). Phase 2 will migrate to `SqliteSaver` or `PostgresSaver` for production. |
| JPY pip value calculation | `backtest_runner/template.py` | ✅ FIXED | Template now detects JPY pairs and uses `pip_multiplier = 100` instead of 10,000. |
| Markdown fences in LLM output | `agents/*.py` | ✅ FIXED | Added `strip_markdown_fences()` in `core/llm.py`; all JSON-parsing agents now strip markdown fences before `json.loads()`. |
| Error handling in Streamlit UI | `app.py` | ✅ FIXED | All `graph.stream()` calls wrapped in try/except with `st.error()` display, traceback logging, and "Clear Error & Restart" button. |
| Data tool hardcoding | `tools/fred_data.py`, `tools/cot_data.py` | ✅ FIXED | `data_router` node maps `target_pairs` dynamically to FX tickers, FRED series, and COT currencies. Demo scope: 4 majors. |
| Research agent fragility | `agents/research.py` | ✅ FIXED | Auto-fills missing fields (rationale, evidence, pairs, horizon, confidence) when LLM output is incomplete. |
| Risk critic schema mismatch | `agents/risk_critic.py` | ✅ FIXED | Normalizes `specific_issues` from strings to `CritiqueIssue` dicts; ensures `reasoning` field exists. |

---

## Architecture Decisions

1. **LLM:** `langchain_openai.ChatOpenAI` with OpenRouter base URL (not `langchain-openrouter` package) — fewer deps, well-tested
2. **State schema:** `TypedDict` for LangGraph, `BaseModel` for validation at agent boundaries
3. **Data sources:** All tools return strings for direct LLM prompt injection (no DataFrame serialization issues)
4. **Backtest approach:** Fixed template with LLM filling in signal logic only (not full scaffolding)
5. **Reflexion loop:** Max 3 attempts, stuck loop detection, rolling critique summary window
6. **Single pipeline (Phase 1):** Inlined nodes in main graph (no `Send`/subgraph). Phase 2 will add parallel multi-hypothesis support.
7. **Gate #1 enforcement:** Radio buttons (exactly 1) instead of checkboxes (multi-select) to force conviction decision
8. **Prompt variants:** Zero-shot (direct), CoT, Few-shot — evaluated via PromptFoo across 3 free models
9. **Tracing:** LangSmith on strategy_designer and risk_critic only (can expand later)
10. **Helper extraction:** `_resume_and_check_interrupts()` in `app.py` eliminates duplicated stream resume boilerplate

---

## API Keys Required

| Key | Env Var | Status |
|-----|---------|--------|
| OpenRouter | `OPENROUTER_API_KEY` | ⚠️ User must fill in `.env` |
| Tavily | `TAVILY_API_KEY` | ⚠️ User must fill in `.env` |
| LangSmith | `LANGSMITH_API_KEY` | Optional — only needed for tracing |
| FRED | None needed | ✅ Free, no key required |
| CFTC COT | None needed | ✅ Free, direct CSV download |

---

## Next Steps (Priority Order)

### Current Session: Component Test Suite
Build a **pytest component test suite** with live LLM/tool calls and static test inputs. Each test is independent — one failure does not block others.

**Test Plan:**

| Test File | Agent Tested | Live Calls | Static Input | Validations |
|-----------|--------------|------------|--------------|-------------|
| `tests/test_planner.py` | Planner | OpenRouter LLM | `raw_query` string | `ResearchPlan` schema, theme/pairs extraction |
| `tests/test_data_router.py` | Data Router | None | `research_plan` dict | `DataRequest` schema, ticker mapping |
| `tests/test_source_parser.py` | Source Parser | Tavily, arXiv, yfinance, FRED, COT | `research_plan` + `data_request` | `parsed_sources` structure, fact count |
| `tests/test_research.py` | Research | OpenRouter LLM | `research_plan` + `parsed_sources` | 3 hypotheses, `Hypothesis` schema |
| `tests/test_strategy_designer.py` | Strategy Designer | OpenRouter LLM | Hypothesis dict | `StrategySpec` schema, backtestable rules |
| `tests/test_backtest.py` | Backtest | OpenRouter LLM + yfinance + sandbox | `StrategySpec` (simple SMA crossover) | `BacktestResults` schema, non-zero metrics |
| `tests/test_risk_critic.py` | Risk Critic | OpenRouter LLM | Spec + results + attempt | `Critique` schema, verdict logic |
| `tests/test_strategy_card.py` | Strategy Card | OpenRouter LLM | Full pipeline state | Markdown output, required sections |
| `tests/test_graph_routing.py` | Graph routing | None | Mock `StrategyState` dicts | Conditional edge routing logic |

**Design Decisions:**
- Use current model (free) — `openrouter/owl-alpha`
- Backtest test uses **simple StrategySpec** (SMA crossover) for fast sandbox execution
- Flaky live tool calls (Tavily down, FRED slow) → **skip with warning**, not fail
- Pytest with `conftest.py` for shared fixtures (`compiled_graph`, `thread_config`)
- One PR for all test files
- Est. cost: ~$0.05 per full run, ~100s total

### Future Sessions
2. **Evaluate prompt variants:** Run `evals/run_evals.py` + PromptFoo to compare zero-shot vs CoT vs few-shot performance
3. **Demo preparation:** Record walkthrough showing planner → research → approval → pipeline → strategy card flow
4. **Address remaining technical debt:** COT data parsing brittleness

---

## Files to Touch Next

```
tests/
  conftest.py                     # SHARED — pytest fixtures (graph, thread_id)
  test_planner.py                 # NEW — live LLM → ResearchPlan validation
  test_data_router.py             # NEW — deterministic routing tests
  test_source_parser.py           # NEW — live tool calls → parsed_sources
  test_research.py                # NEW — live LLM → 3 hypotheses
  test_strategy_designer.py       # NEW — live LLM → StrategySpec
  test_backtest.py                # NEW — live LLM + yfinance + sandbox
  test_risk_critic.py             # NEW — live LLM → Critique
  test_strategy_card.py           # NEW — live LLM → markdown card
  test_graph_routing.py           # NEW — mock state → routing logic

tools/
  cot_data.py                     # HARDEN — add fallback parsing or API-based COT data source

evals/
  run_evals.py                     # RUN — execute PromptFoo evaluations across prompt variants

app.py                             # POLISH — UI refinements for demo readiness
```

---

## Important Notes

- **AGENTS.md protocol:** Before committing any code, present changes to user for review, explain reasoning, wait for explicit approval
- **v2 Plan file:** `.opencode/plans/2026-05-15-fx-strategy-engine-v2.md` contains complete implementation plan
- **No commits without approval:** Even trivial fixes require review per AGENTS.md
- **PromptFoo requires Node.js:** `npm install -g promptfoo` to run evals
- **LangSmith tracing:** Set `LANGSMITH_TRACING=true` in `.env` to enable
