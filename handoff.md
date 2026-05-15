# FX Strategy Generation Engine — Session Handoff

**Date:** 2026-05-15
**Branch:** master
**Last Commit:** `88b5ea2` — Add LangSmith tracing + PromptFoo eval framework

---

## What Was Completed

### Phase 1: State Schema Updates (v2 Multi-Pipeline Support)
- [x] `core/state.py` — Extended schema:
  - `ResearchPlan` model (theme, pairs, horizon, risk constraints, sources, num hypotheses)
  - `PipelineResult` model (isolated pipeline state: hypothesis, spec, backtest, critique, card)
  - Updated `StrategyState` TypedDict for parallel pipelines, multi-approval Gate #1, aggregated output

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

### Phase 4: Source Parser Agents
- [x] `agents/source_parser.py` — Parallel tool fetching + parallel LLM parsing:
  - 5 source tools: Tavily, arXiv, FX data, FRED, COT
  - ThreadPoolExecutor for both fetch and parse phases
  - Graceful error handling per source

### Phase 5: Research Agent
- [x] `agents/research.py` — Consumes parsed sources → ranked candidate hypotheses
  - Validates each hypothesis against `Hypothesis` Pydantic model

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

**Phase 6: Pipeline Subgraph** — NOT STARTED
- `graph/subgraph.py` — Isolated strategy pipeline (designer → backtest → critic → gate 2 → card)

**Phase 7: Remaining Agents** — PARTIALLY DONE
- [x] `agents/strategy_designer.py` — DONE
- [x] `agents/risk_critic.py` — DONE
- [ ] `agents/backtest.py` — NOT STARTED
- [ ] `agents/strategy_card.py` — NOT STARTED

**Phase 8: Main Graph Builder** — NOT STARTED
- `graph/builder.py` — Main StateGraph with parallel `Send` subgraphs

**Phase 9: Streamlit UI** — NOT STARTED
- `app.py` — Planner preview + multi-approval Gate #1 + Gate #2 + final cards

**Phase 10: Integration Tests** — NOT STARTED
- `tests/test_integration.py` — Schema validation + sandbox smoke tests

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

1. **Phase 6:** Implement `graph/subgraph.py` — isolated pipeline subgraph
2. **Phase 7:** Implement `agents/backtest.py` and `agents/strategy_card.py`
3. **Phase 8:** Implement `graph/builder.py` — main graph with `Send` parallel pipelines
4. **Phase 9:** Implement `app.py` — Streamlit UI with planner preview + multi-approval
5. **Phase 10:** Write integration tests and run smoke tests

---

## Files to Touch Next

```
graph/
  subgraph.py      # NEW — isolated strategy pipeline subgraph
  builder.py       # NEW — main LangGraph with Send

agents/
  backtest.py      # NEW — signal code generation + sandbox execution
  strategy_card.py # NEW — markdown strategy card writer

app.py             # NEW — Streamlit entry point

tests/
  test_integration.py  # NEW — smoke tests
```

---

## Important Notes

- **AGENTS.md protocol:** Before committing any code, present changes to user for review, explain reasoning, wait for explicit approval
- **v2 Plan file:** `.opencode/plans/2026-05-15-fx-strategy-engine-v2.md` contains complete implementation plan
- **No commits without approval:** Even trivial fixes require review per AGENTS.md
- **PromptFoo requires Node.js:** `npm install -g promptfoo` to run evals
- **LangSmith tracing:** Set `LANGSMITH_TRACING=true` in `.env` to enable
