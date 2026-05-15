# FX Strategy Generation Engine — Session Handoff

**Date:** 2026-05-14
**Branch:** master
**Last Commit:** `51e92de` — feat(phases 1-3): bootstrap project, core schema, llm factory, and tools layer

---

## What Was Completed

### Phase 1: Project Bootstrap
- [x] Directory structure: `core/`, `agents/`, `graph/`, `backtest_runner/`, `tools/`, `prompts/`
- [x] `requirements.txt` with all dependencies (LangGraph 0.2.x, yfinance, streamlit, tavily-python, arxiv, pandas-datareader)
- [x] `.env` template (user fills in `OPENROUTER_API_KEY` and `TAVILY_API_KEY`)
- [x] `core/config.py` — centralized config (timeouts, model names, spread costs)

### Phase 2: Core Schema & LLM Factory
- [x] `core/state.py` — Pydantic v2 models:
  - `Hypothesis` (title, rationale, evidence, pairs, horizon, confidence)
  - `StrategySpec` (full strategy spec with entry/exit/stop/sizing/sessions)
  - `BacktestResults` (sharpe, drawdown, win rate, profit factor, session breakdown)
  - `CritiqueIssue` + `Critique` (verdict, issues, reasoning)
  - `StrategyState` TypedDict (17 keys for LangGraph state management)
- [x] `core/llm.py` — OpenRouter LLM factory via `langchain_openai.ChatOpenAI` with base URL override

### Phase 3: Tools Layer (5 Data Sources)
- [x] `tools/tavily_search.py` — Live macro news search
- [x] `tools/arxiv_search.py` — Academic FX papers
- [x] `tools/fx_data.py` — yfinance FX OHLCV + ATR14 volatility regime + VIX
- [x] `tools/fred_data.py` — FRED yield differentials (US-Germany 10Y) + DXY index
- [x] `tools/cot_data.py` — CFTC COT legacy report for EUR/GBP/JPY positioning

---

## What's In Progress

**Phase 4: Backtest Runner** — NOT STARTED
- Fixed backtest template (`backtest_runner/template.py`)
- Sandboxed subprocess executor (`backtest_runner/sandbox.py`)

**Phase 5: Agent Nodes** — NOT STARTED
- Prompt files in `prompts/` (research, strategy_designer, backtest, risk_critic, strategy_card)
- 5 agent nodes: research, strategy_designer, backtest, risk_critic, strategy_card

**Phase 6: LangGraph Orchestration** — NOT STARTED
- `graph/builder.py` — StateGraph with human gates, reflexion loop, conditional edges

**Phase 7: Streamlit UI** — NOT STARTED
- `app.py` — Demo interface with interrupt handling for both gates

**Phase 8: Integration & Demo** — NOT STARTED
- Integration tests, README, demo signals

---

## Architecture Decisions

1. **LLM:** `langchain_openai.ChatOpenAI` with OpenRouter base URL (not `langchain-openrouter` package) — fewer deps, well-tested
2. **State schema:** `TypedDict` for LangGraph, `BaseModel` for validation at agent boundaries
3. **Data sources:** All tools return strings for direct LLM prompt injection (no DataFrame serialization issues)
4. **Backtest approach:** Fixed template with LLM filling in signal logic only (not full scaffolding)
5. **Reflexion loop:** Max 3 attempts, stuck loop detection, rolling critique summary window

---

## API Keys Required

| Key | Env Var | Status |
|-----|---------|--------|
| OpenRouter | `OPENROUTER_API_KEY` | ⚠️ User must fill in `.env` |
| Tavily | `TAVILY_API_KEY` | ⚠️ User must fill in `.env` |
| FRED | None needed | ✅ Free, no key required |
| CFTC COT | None needed | ✅ Free, direct CSV download |

---

## Next Steps (Phase 4 Priority)

Implement `backtest_runner/template.py` and `backtest_runner/sandbox.py`:
1. Build fixed backtest scaffold that wraps LLM-generated signal code
2. Execute in sandboxed subprocess with 30s timeout
3. Capture results JSON + stderr for self-correction retry
4. Verify with smoke test

---

## Files to Touch Next

```
backtest_runner/
  template.py      # NEW — fixed backtest scaffold
  sandbox.py       # NEW — subprocess executor

agents/
  __init__.py      # exists
  research.py      # NEW — calls all 5 tools
  strategy_designer.py  # NEW
  backtest.py      # NEW
  risk_critic.py   # NEW
  strategy_card.py # NEW

prompts/
  research.txt     # NEW
  strategy_designer.txt  # NEW
  backtest.txt     # NEW
  risk_critic.txt  # NEW
  strategy_card.txt # NEW

graph/
  builder.py       # NEW — LangGraph orchestration

app.py             # NEW — Streamlit entry point
```

---

## Important Notes

- **AGENTS.md protocol:** Before committing any code, present changes to user for review, explain reasoning, wait for explicit approval
- **Plan file:** `docs/superpowers/plans/2026-05-14-fx-strategy-engine.md` contains complete implementation plan with exact code blocks
- **No commits without approval:** Even trivial fixes require review per AGENTS.md
