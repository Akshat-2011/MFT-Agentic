# FX Strategy Generation Engine — Session Handoff

**Date:** 2026-05-16
**Branch:** master
**Last Commit:** `04d6913` — Phase 6-10: Complete strategy pipeline subgraph, backtest agent, strategy card, main graph with parallel Send, Streamlit UI, and integration tests

---

## What Was Completed

### Phase 1: State Schema Updates (v2 Multi-Pipeline Support)
- [x] `core/state.py` — Extended schema:
  - `ResearchPlan` model (theme, pairs, horizon, risk constraints, sources, num hypotheses)
  - `PipelineResult` model (isolated pipeline state: hypothesis, spec, backtest, critique, card)
  - `StrategyState` TypedDict for parallel pipelines, multi-approval Gate #1, aggregated output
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

### Phase 6: Pipeline Subgraph
- [x] `graph/subgraph.py` — Isolated strategy pipeline (`PipelineState` TypedDict):
  - Nodes: `strategy_designer` → `backtest` → `risk_critic` → `human_gate_2` → `strategy_card_writer`
  - Reflexion loop: max 3 attempts, stuck loop detection (same issues across consecutive critiques), rolling critique summary
  - Gate #2 interrupt: presents strategy spec, backtest results, critique, iteration history; supports approve / modify / reject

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
- [x] `graph/builder.py` — Main `StateGraph` with parallel `Send` subgraphs:
  - Flow: `planner` → `source_parser` → `research` → `human_gate_1` → `prepare_pipeline` → parallel `pipeline` subgraphs → `aggregate`
  - Gate #1 interrupt: presents research plan + candidate hypotheses; supports multi-select approve or reject + redirect
  - Redirect loop: rejected queries route back to `research` with new direction
  - `Send` spawns one pipeline per approved hypothesis with isolated `PipelineState`
  - `operator.add` on `pipeline_results` aggregates outputs from parallel runs
  - Checkpointer: `InMemorySaver()`

### Phase 9: Streamlit UI
- [x] `app.py` — Full Streamlit entry point:
  - Query input with example prompt
  - "Run Pipeline" button streams graph up to first interrupt
  - Planner Preview expander (theme, pairs, horizon, sources, num hypotheses)
  - Gate #1: checkbox multi-select for hypotheses, notes field, Approve / Reject & Redirect
  - Gate #2: strategy spec JSON, backtest results JSON, critique verdict, iteration history; Approve / Modify / Reject
  - Final output: rendered markdown strategy cards in expanders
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
- [x] `tests/run_smoke_tests.py` — Standalone smoke test runner (same tests as pytest, no pytest dependency)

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
| Persistent checkpointer | `graph/builder.py`, `graph/subgraph.py` | ✅ FIXED | Replaced `InMemorySaver` with `SqliteSaver` from `langgraph-checkpoint-sqlite`. State now persists to `checkpoints.db`. |
| Integration tests expanded | `tests/test_pipeline.py` | ✅ FIXED | New `test_pipeline.py` with 6 pytest cases covering backtest success, retry logic, persistent failure, sandbox execution, markdown fence stripping, and JPY pip multiplier. |
| JPY pip value calculation | `backtest_runner/template.py` | ✅ FIXED | Template now detects JPY pairs and uses `pip_multiplier = 100` instead of 10,000. |
| Markdown fences in LLM output | `agents/backtest.py` | ✅ FIXED | Added `_strip_code_fences()` helper that strips ` ```python ... ``` ` wrappers before injecting into template. |
| Error handling in Streamlit UI | `app.py` | ✅ FIXED | All 6 `graph.stream()` calls wrapped in try/except with `st.error()` display, traceback logging, and "Clear Error & Restart" button. |
| Data tool hardcoding | `tools/fred_data.py`, `tools/cot_data.py` | ✅ FIXED | Added `data_router` node that maps `target_pairs` dynamically to FX tickers, FRED series, and COT currencies. Demo scope: 4 majors (USD, EUR, GBP, JPY). |

---

## Architecture Decisions

1. **LLM:** `langchain_openai.ChatOpenAI` with OpenRouter base URL (not `langchain-openrouter` package) — fewer deps, well-tested
2. **State schema:** `TypedDict` for LangGraph, `BaseModel` for validation at agent boundaries
3. **Data sources:** All tools return strings for direct LLM prompt injection (no DataFrame serialization issues)
4. **Backtest approach:** Fixed template with LLM filling in signal logic only (not full scaffolding)
5. **Reflexion loop:** Max 3 attempts, stuck loop detection, rolling critique summary window
6. **Parallel pipelines:** Each approved hypothesis spawns its own subgraph via `Send`
7. **Prompt variants:** Zero-shot (direct), CoT, Few-shot — evaluated via PromptFoo across 3 free models
8. **Tracing:** LangSmith on strategy_designer and risk_critic only (can expand later)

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

1. **Run full end-to-end tests:** Execute the Streamlit app against a real query, walk through Gate #1 and Gate #2, verify strategy cards render correctly
2. **Evaluate prompt variants:** Run `evals/run_evals.py` + PromptFoo to compare zero-shot vs CoT vs few-shot performance on strategy designer and risk critic
3. **Demo preparation:** Prepare a recorded walkthrough or live demo script showing planner → research → approval → pipeline → strategy card flow
4. **Address remaining technical debt:** See "Known Issues / Technical Debt" above — only COT data parsing brittleness remains

---

## Files to Touch Next

```
tools/
  cot_data.py      # HARDEN — add fallback parsing or API-based COT data source

evals/
  run_evals.py     # RUN — execute PromptFoo evaluations across prompt variants

app.py             # POLISH — UI refinements for demo readiness
```

---

## Important Notes

- **AGENTS.md protocol:** Before committing any code, present changes to user for review, explain reasoning, wait for explicit approval
- **v2 Plan file:** `.opencode/plans/2026-05-15-fx-strategy-engine-v2.md` contains complete implementation plan
- **No commits without approval:** Even trivial fixes require review per AGENTS.md
- **PromptFoo requires Node.js:** `npm install -g promptfoo` to run evals
- **LangSmith tracing:** Set `LANGSMITH_TRACING=true` in `.env` to enable
