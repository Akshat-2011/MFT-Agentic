# FX Strategy Generation Engine — System Architecture

**Version:** 2.0  
**Last Updated:** 2026-05-16  
**Status:** All phases complete (1–10)

---

## 1. System Overview

An agentic pipeline that generates, backtests, and refines FX trading strategies with two human-in-the-loop approval gates and an autonomous reflexion loop for self-correction. The system produces a production-ready Strategy Card as its final output.

The human only sees strategies that have already survived multiple rounds of automated critique and self-correction. The PM controls two critical decisions: *which idea is worth testing*, and *whether the result is worth trading*.

**Key capability:** Multiple hypotheses can be approved in parallel, each spawning an isolated pipeline that runs concurrently.

---

## 2. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              STREAMLIT UI (app.py)                           │
│  Query Input → Planner Preview → Gate #1 → Gate #2 → Strategy Cards         │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         MAIN GRAPH (graph/builder.py)                        │
│                                                                              │
│   START → planner → data_router → source_parser → research → human_gate_1 ──┐
│                                                                 │             │
│                                                                 ▼             │
│                                                    ┌─────────────────────┐   │
│                                                    │  route_after_gate1  │   │
│                                                    │  (reject → loop back)│   │
│                                                    └─────────────────────┘   │
│                                                                 │             │
│                                                                 ▼             │
│                                                    prepare_pipeline           │
│                                                                 │             │
│                                                                 ▼             │
│                             ┌──────────────────────────────────────┐        │
│                             │   spawn_pipelines (parallel Send)    │        │
│                             │   One subgraph per approved hypothesis│        │
│                             └──────────────────────────────────────┘        │
│                                    │                                        │
│                    ┌───────────────┼───────────────┐                        │
│                    ▼               ▼               ▼                        │
│            ┌──────────┐   ┌──────────┐   ┌──────────┐                      │
│            │ Pipeline │   │ Pipeline │   │ Pipeline │                      │
│            │    #1    │   │    #2    │   │    #N    │                      │
│            └────┬─────┘   └────┬─────┘   └────┬─────┘                      │
│                 │              │              │                             │
│                 └──────────────┼──────────────┘                             │
│                                ▼                                            │
│                           aggregate → END                                   │
│                                                                              │
│   Checkpointer: SqliteSaver ("checkpoints.db")                               │
└─────────────────────────────────────────────────────────────────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    PIPELINE SUBGRAPH (graph/subgraph.py)                     │
│                                                                              │
│   START → strategy_designer → backtest → risk_critic ──┐                  │
│                                                          │                  │
│                    ┌─────────────────────────────────────┘                  │
│                    │  FAIL + attempts < 3 → loop back                        │
│                    │  PASS / CONDITIONAL / max attempts → exit               │
│                    ▼                                                         │
│            human_gate_2 ──┬── approve → strategy_card_writer → END         │
│                           ├── modify  → strategy_designer (loop back)       │
│                           └── reject  → END                                 │
│                                                                              │
│   Checkpointer: SqliteSaver ("checkpoints.db")                               │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Tech Stack

| Component | Technology | Version |
|---|---|---|
| Orchestration | LangGraph | 0.2.x |
| LLM Access | langchain-openai (OpenRouter base URL) | ≥0.1.0 |
| LLM Models | inclusionai/ring-2.6-1t:free (default), google/gemini-2.5-pro, deepseek/deepseek-chat | via OpenRouter |
| UI | Streamlit | ≥1.35.0 |
| State Validation | Pydantic v2 | ≥2.0.0 |
| Data | yfinance, pandas, pandas-datareader | — |
| Web Search | Tavily | — |
| Academic Search | arXiv API | — |
| Checkpointer | langgraph-checkpoint-sqlite | ≥1.0.0 |
| Tracing | LangSmith | ≥0.1.0 |
| Evaluations | PromptFoo | ≥0.100.0 |

---

## 4. Data Flow

### 4.1 Pre-Pipeline Phase (Single, Sequential)

| Step | Agent | Input | Output | Key Behavior |
|---|---|---|---|---|
| 1 | **Planner** | `raw_query` (natural language) | `research_plan` (structured) | Parses user intent into `ResearchPlan` JSON |
| 2 | **Data Router** | `research_plan` | `data_request` (structured) | Deterministic: extracts currencies from `target_pairs`, maps to FX tickers / FRED series / COT codes |
| 3 | **Source Parser** | `research_plan` + `data_request` | `parsed_sources` | Fetches 5 data sources in parallel using dynamically determined parameters, compresses each with lightweight LLM |
| 4 | **Research** | `parsed_sources` + `research_plan` | `candidate_hypotheses` | Generates 3 ranked hypotheses with validation |
| 5 | **Human Gate #1** | `candidate_hypotheses` | `approved_hypothesis_indices` | Multi-select approval or reject + redirect |

### 4.2 Pipeline Phase (Parallel, Per-Hypothesis)

Each approved hypothesis spawns an isolated subgraph:

| Step | Agent | Input | Output | Key Behavior |
|---|---|---|---|---|
| 5 | **Strategy Designer** | `hypothesis` + `human_notes` + `critique_history` | `current_strategy_spec` | Converts hypothesis to executable strategy JSON |
| 6 | **Backtest** | `current_strategy_spec` | `current_backtest_results` + `backtest_code` | Generates signal code, runs in sandbox, retries once on failure |
| 7 | **Risk Critic** | `spec` + `results` + `error` + `critique_history` | `critique_history` (appended) | 7 ordered checks, structured critique JSON |
| 8 | **Reflexion Loop** | `critique_history` | routing decision | Max 3 attempts, stuck loop detection, max-hold / stop-loss enforced |
| 9 | **Human Gate #2** | `strategy` + `results` + `critique` + `history` | `human_decision_gate2` | Approve / Modify / Reject |
| 10 | **Strategy Card Writer** | All pipeline state | `strategy_card` (markdown) | Production-ready documentation |

### 4.3 Aggregation Phase

All pipeline results are collected via `operator.add` on `pipeline_results`. The `aggregate` node extracts `strategy_card` strings into `final_strategy_cards` for UI rendering.

---

## 5. State Schema

### 5.1 Main Graph State (`StrategyState` — `TypedDict`)

```python
class StrategyState(TypedDict):
    # Input
    raw_query: str
    
    # Planning
    research_plan: dict              # ResearchPlan model_dump()
    
    # Data routing
    data_request: dict               # DataRequest model_dump()
    
    # Research phase
    parsed_sources: list[dict]
    candidate_hypotheses: list[dict] # Hypothesis model_dump() × 3
    approved_hypothesis_indices: list[int]
    human_notes_gate1: str
    
    # Parallel pipelines (aggregated via operator.add)
    pipeline_results: Annotated[list[dict], operator.add]
    
    # Final output
    final_strategy_cards: list[str]
```

### 5.2 Pipeline Subgraph State (`PipelineState` — `TypedDict`)

```python
class PipelineState(TypedDict):
    hypothesis: dict
    human_notes_gate1: str
    attempt: int                     # 1, 2, 3
    strategy_versions: list[dict]    # Full spec per attempt
    critique_history: list[dict]     # Structured critique per attempt
    current_strategy_spec: dict
    current_backtest_results: dict
    backtest_code: str
    backtest_error: str
    loop_exit_reason: str            # pass | conditional | max_attempts | stuck | fail
    human_decision_gate2: str        # approve | modify | reject
    human_notes_gate2: str
    strategy_card: str
    pipeline_results: list[dict]
```

### 5.3 Pydantic Validation Models

- `ResearchPlan` — Query parsing output
- `DataRequest` — Routing output (FX tickers, FRED series, COT currencies, search queries)
- `Hypothesis` — Research agent output (title, rationale, evidence, pairs, horizon, confidence)
- `StrategySpec` — Designer output (entry/exit, stops, sizing, sessions, filters)
- `BacktestResults` — Sandbox output (sharpe, drawdown, win rate, trade count, IS/OOS metrics)
- `Critique` / `CritiqueIssue` — Critic output (verdict, issues, fixes)
- `PipelineResult` — Encapsulated pipeline outcome

---

## 6. Agent Details

### 6.1 Planner (`agents/planner.py`)
- **Temperature:** 0.0
- **Reads:** `raw_query`
- **Writes:** `research_plan`
- **Prompt:** `prompts/planner.txt`
- **Behavior:** Parses natural language into structured `ResearchPlan` with theme, pairs, horizon, risk constraints, data sources, and number of hypotheses.

### 6.2 Data Router (`agents/data_router.py`)
- **LLM:** None (deterministic)
- **Reads:** `research_plan`
- **Writes:** `data_request`
- **Behavior:**
  - Extracts unique currencies from `target_pairs` (e.g., `EURUSD` → `EUR` + `USD`)
  - Maps currencies to FX tickers (`=X` suffix), FRED yield series, and COT codes via hardcoded lookup tables
  - Demo scope: 4 major currencies (USD, EUR, GBP, JPY)
  - Generates contextual Tavily and arXiv search queries from theme + pairs
  - No LLM call — fast, deterministic, zero hallucination risk

### 6.3 Source Parser (`agents/source_parser.py`)
- **Reads:** `research_plan`, `data_request`
- **Writes:** `parsed_sources`
- **Behavior:** 
  - Fetches 5 data sources in parallel via `ThreadPoolExecutor` using parameters from `data_request`
  - FX data: uses `data_request.fx_tickers` instead of hardcoded pairs
  - FRED data: uses `data_request.fred_series` instead of US-Germany only
  - COT data: uses `data_request.cot_currencies` instead of all 4 unconditionally
  - Tavily / arXiv: uses contextual queries from `data_request`
  - Parses each raw source into 2-5 concise facts via lightweight LLM calls (also parallel)
  - Graceful per-source error handling

### 6.3 Research (`agents/research.py`)
- **Temperature:** 0.3
- **Reads:** `research_plan`, `parsed_sources`
- **Writes:** `candidate_hypotheses`
- **Prompt:** `prompts/research.txt`
- **Behavior:** Generates exactly 3 ranked hypotheses. Validates each against `Hypothesis` Pydantic model.

### 6.4 Strategy Designer (`agents/strategy_designer.py`)
- **Temperature:** 0.1
- **Reads:** `hypothesis`, `human_notes_gate1`, `critique_history`, `current_strategy_spec`
- **Writes:** `current_strategy_spec`, `strategy_versions`, `attempt`
- **Prompt:** `prompts/strategy_designer.txt` (+ CoT / few-shot variants)
- **Behavior:** 
  - Converts hypothesis to executable `StrategySpec` JSON
  - On retry, receives rolling critique summary (last critique full, prior critiques in 1 line each)
  - Only modifies flagged components on retry

### 6.5 Backtest (`agents/backtest.py`)
- **Temperature:** 0.0
- **Reads:** `current_strategy_spec`
- **Writes:** `current_backtest_results`, `backtest_code`, `backtest_error`
- **Prompt:** `prompts/backtest.txt`
- **Behavior:**
  - LLM generates `compute_indicators()` and `generate_signals()` functions
  - Strips markdown code fences (` ```python ... ``` `) from LLM output
  - Injects spec variables (STOP_LOSS, MAX_HOLD_PERIOD, etc.) into generated script
  - Wraps in fixed template scaffold (`backtest_runner/template.py`)
  - Executes in sandboxed subprocess with 30s timeout
  - One automatic retry on failure
  - Falls back to zeroed metrics on persistent failure

### 6.6 Risk Critic (`agents/risk_critic.py`)
- **Temperature:** 0.0
- **Reads:** `current_strategy_spec`, `current_backtest_results`, `attempt`, `backtest_error`, `critique_history`
- **Writes:** `critique_history` (appended)
- **Prompt:** `prompts/risk_critic.txt` (+ CoT / few-shot variants)
- **Checks (in order):**
  1. **BACKTEST_ERROR** — Code failed to execute → FAIL
  2. **SPREAD_COST_SENSITIVITY** — Net PnL should be >60% of gross
  3. **SESSION_FILTER** — No illiquid session trading (e.g., EUR/USD in Asian session)
  4. **OVERFITTING** — IS Sharpe / OOS Sharpe > 1.5 → overfit
  5. **TRADE_FREQUENCY** — >50 trades for statistical significance
  6. **DRAWDOWN** — <15% for MFT strategy
  7. **SHARPE_THRESHOLD** — OOS Sharpe > 0.5
- **Stuck loop detection:** If same issues persist across attempts → FAIL with escalation
- **Verdicts:** `PASS` | `CONDITIONAL` | `FAIL`

### 6.7 Strategy Card Writer (`agents/strategy_card.py`)
- **Temperature:** 0.2
- **Reads:** All pipeline state
- **Writes:** `strategy_card`, `pipeline_results`
- **Prompt:** `prompts/strategy_card.txt`
- **Behavior:** Generates production-ready Markdown document with rationale, spec, backtest results, risk assessment, monitoring triggers, and reflexion history.

---

## 7. Human Gates

### 7.1 Gate #1 — Idea Approval (`graph/builder.py`)

**Trigger:** After Research Agent outputs 3 hypotheses.

**UI:** Three strategy cards displayed with:
- Title and rationale
- Currency pairs, horizon, confidence
- Multi-select checkboxes
- Notes / modifications text area

**Actions:**
- **Approve Selected** — One or more hypotheses proceed to parallel pipelines
- **Reject All & Redirect** — Provide new query, loops back to `research` node

**State updates:**
- `approved_hypothesis_indices` — list of selected indices
- `human_notes_gate1` — free-text notes

### 7.2 Gate #2 — Strategy Approval (`graph/subgraph.py`)

**Trigger:** After reflexion loop exits (PASS, CONDITIONAL, max attempts, or stuck loop).

**UI displays:**
- Final strategy spec (JSON)
- Backtest results (metrics)
- Critic's final verdict and reasoning
- Exit reason (pass / conditional / max_attempts / stuck / fail)
- Full iteration history: attempt 1 → attempt 2 → attempt 3

**Actions:**
- **Approve for Paper Trading** → Strategy Card Writer
- **Request Modifications** → free-text, re-enters Strategy Designer
- **Reject** → Pipeline terminates

**State updates:**
- `human_decision_gate2` — "approve" | "modify" | "reject"
- `human_notes_gate2` — free-text notes
- `loop_exit_reason` — why the loop exited

---

## 8. Reflexion Loop

**Trigger:** Risk Critic returns `FAIL` and `attempt < 3`

**Termination conditions:**

| Condition | Exit Route | Reason |
|---|---|---|
| Critic returns `PASS` or `CONDITIONAL` | Gate #2 | `pass` / `conditional` |
| `attempt == 3` | Gate #2 | `max_attempts` |
| Same issues as previous attempt | Gate #2 | `stuck` |
| Strategy Designer returns `cannot_fix` | Gate #2 | `cannot_fix` |

**Context management:** Rolling summary window. Only the last critique is passed in full; prior critiques are compressed to 1 line each (verdict + issue list). This caps critique context at ~500 tokens regardless of attempt count.

**Iteration history:** Preserved in `strategy_versions[]` and `critique_history[]` for full audit trail display.

---

## 9. Backtest System

### 9.1 Architecture

```
Strategy Spec
     │
     ▼
LLM generates signal code (compute_indicators + generate_signals)
     │
     ▼
Strip markdown fences + inject spec variables
     │
     ▼
Wrap in fixed template scaffold (backtest_runner/template.py)
     │
     ▼
Execute in sandboxed subprocess (backtest_runner/sandbox.py)
     │
     ▼
Parse results.json → BacktestResults validation
```

### 9.2 Template Features

The template (`backtest_runner/template.py`) provides:
- **Data fetching:** 2 years of hourly OHLCV from yfinance
- **Signal execution:** Calls user-provided `compute_indicators()` and `generate_signals()`
- **Stop-loss enforcement:** Parses spec string ("30 pips" or "1.5x ATR")
- **Max hold enforcement:** Parses spec string ("8 hours" → 8 bars)
- **Position sizing:** Reads from spec ("fixed" → 1.0, "1%" → 0.01)
- **Session filtering:** Enforces `TRADING_SESSIONS` whitelist
- **Filter support:** `no_weekend`, session filters
- **JPY-aware pips:** `pip_multiplier = 100` for JPY pairs, `10000` for others
- **IS/OOS split:** 70/30 trade split with separate Sharpe calculation
- **Metrics:** Sharpe, max drawdown, win rate, profit factor, trade count, avg hold, gross/net PnL, per-session breakdown

### 9.3 Sandbox

- `subprocess.run()` with 30s timeout
- Isolated temp directory
- Captures stdout/stderr
- One retry on failure with error feedback to LLM
- Returns structured dict: `{"success": bool, "results": dict, "error": str}`

---

## 10. Parallel Pipeline Design

**Why parallel:** A portfolio manager may want to test multiple hypotheses simultaneously rather than sequentially.

**How it works:**
1. Gate #1 allows multi-select approval of hypotheses
2. `spawn_pipelines()` creates one `Send()` per approved index
3. Each `Send()` initializes an isolated `PipelineState` with the hypothesis
4. All pipeline subgraphs run concurrently
5. `operator.add` on `pipeline_results` collects outputs
6. `aggregate_results()` extracts strategy cards for UI display

**Isolation:** Each pipeline has its own:
- `attempt` counter
- `strategy_versions` history
- `critique_history`
- `current_strategy_spec` and `current_backtest_results`

---

## 11. Checkpointer & State Persistence

**Implementation:** `SqliteSaver.from_conn_string("checkpoints.db")`

**Why:** `InMemorySaver` loses all state on process restart. SQLite persistence ensures:
- Graph state survives Streamlit app restarts
- Human can resume from an interrupt after refresh
- Multiple users can have isolated threads (via `thread_id`)

**File:** `checkpoints.db` (ignored in `.gitignore`)

---

## 12. Prompt Variant System

**Purpose:** Evaluate which prompt format produces the best agent outputs.

**Variants per agent:**
- **Zero-shot:** Direct instruction (`strategy_designer.txt`, `risk_critic.txt`)
- **Chain-of-Thought:** Step-by-step reasoning before output (`*_cot.txt`)
- **Few-shot:** 2 examples included (`*_fewshot.txt`)

**Evaluation:** `evals/run_evals.py` runs PromptFoo across all 3 variants × 3 providers (Ring, Gemini, DeepSeek via OpenRouter) = 30 combinations.

**Agents with variants:**
- Strategy Designer
- Risk Critic

---

## 13. LangSmith Tracing

**Traced agents:**
- `agents/strategy_designer.py` — `@traceable(run_type="llm")`
- `agents/risk_critic.py` — `@traceable(run_type="llm")`

**Config:** Set `LANGSMITH_TRACING=true` in `.env`

**Project:** `fx-strategy-engine`

---

## 14. Error Handling

### 14.1 Streamlit UI (`app.py`)
All `graph.stream()` calls wrapped in try/except:
- `st.error()` displays friendly message
- `traceback.print_exc()` logs full error to console
- `interrupt_type = "error"` triggers error display section
- "Clear Error & Restart" button wipes session state

### 14.2 Backtest Agent (`agents/backtest.py`)
- One automatic retry on sandbox failure
- Falls back to zeroed metrics on persistent failure
- Returns `backtest_error` string for Risk Critic evaluation

### 14.3 Source Parser (`agents/source_parser.py`)
- Per-source error isolation
- Failed sources return error message as parsed fact
- Other sources continue normally

---

## 15. File Structure

```
MFT-Agentic/
├── .env                          # API keys (user-managed)
├── requirements.txt
├── app.py                        # Streamlit entry point
├── handoff.md                    # Session handoff documentation
├── system_architecture.md        # This file
├── core/
│   ├── __init__.py
│   ├── state.py                  # Pydantic models + TypedDict state
│   ├── llm.py                    # OpenRouter LLM factory
│   └── config.py                 # Constants, timeouts, model names
├── agents/
│   ├── __init__.py
│   ├── planner.py                # Query → ResearchPlan
│   ├── data_router.py            # Deterministic: pairs → tickers/series/codes
│   ├── source_parser.py          # Parallel tool fetch + parse
│   ├── research.py               # Hypothesis generation
│   ├── strategy_designer.py      # Strategy spec generation
│   ├── backtest.py               # Signal code + sandbox execution
│   ├── risk_critic.py            # Backtest evaluation
│   └── strategy_card.py          # Markdown card generation
├── graph/
│   ├── __init__.py
│   ├── builder.py                # Main StateGraph with parallel Send
│   └── subgraph.py               # Isolated pipeline subgraph
├── backtest_runner/
│   ├── __init__.py
│   ├── template.py               # Fixed backtest scaffold
│   └── sandbox.py                # Subprocess executor
├── tools/
│   ├── __init__.py
│   ├── tavily_search.py          # Tavily wrapper
│   ├── arxiv_search.py           # arXiv API wrapper
│   ├── fx_data.py                # yfinance FX data + VIX
│   ├── fred_data.py              # FRED macro data
│   └── cot_data.py               # CFTC COT positioning
├── prompts/
│   ├── planner.txt
│   ├── source_parser.txt
│   ├── research.txt
│   ├── strategy_designer.txt
│   ├── backtest.txt
│   ├── risk_critic.txt
│   ├── strategy_card.txt
│   ├── strategy_designer_cot.txt
│   ├── strategy_designer_fewshot.txt
│   ├── risk_critic_cot.txt
│   └── risk_critic_fewshot.txt
├── tests/
│   ├── test_integration.py       # Model + graph compilation tests
│   ├── test_pipeline.py          # End-to-end mock-LLM pipeline tests
│   └── run_smoke_tests.py        # Standalone smoke test runner
└── evals/
    ├── promptfooconfig.yaml
    ├── strategy_designer_tests.yaml
    ├── risk_critic_tests.yaml
    └── run_evals.py              # PromptFoo evaluation runner
```

---

## 16. Key Design Decisions

### 16.1 Why LangGraph over a simple chain?
Multi-agent systems with conditional branching (reflexion loop, two human gates) require explicit graph state management. LangGraph handles interrupts for human-in-the-loop natively and supports parallel subgraph execution via `Send`.

### 16.2 Why a fixed backtest template?
LLMs generate plausible but broken pandas code when given full freedom. A fixed scaffold with clearly marked fill-in zones dramatically increases first-run success rate. The template handles all the messy backtest mechanics; the LLM only writes signal logic.

### 16.3 Why two human gates?
- **Gate #1 (idea approval):** Prevents wasting compute on directions the PM has already rejected.
- **Gate #2 (strategy approval):** Ensures nothing goes to paper trading without sign-off.
- More gates would slow the loop to the point of defeating the purpose.

### 16.4 Why max 3 reflexion attempts?
Empirically, if a strategy spec hasn't improved after 3 rewrites, the hypothesis itself is flawed — not the spec. Escalating to the human at that point is the correct behavior.

### 16.5 Why parallel pipelines?
A PM may want to compare multiple hypotheses side-by-side. Rather than forcing sequential execution, each approved hypothesis gets its own isolated pipeline with full state isolation.

### 16.6 Why SqliteSaver instead of InMemorySaver?
Streamlit apps restart frequently (on code changes, user refreshes). In-memory state loss would force users to restart from scratch. SQLite persistence allows resuming from interrupts.

### 16.7 Why a deterministic data router instead of an LLM?
We considered using an LLM to dynamically select FRED series and COT codes, but rejected it because:
1. **Speed:** Deterministic routing adds ~0ms latency vs ~1–2s for an LLM call
2. **Reliability:** No risk of hallucinating invalid FRED series codes
3. **Simplicity:** Hardcoded lookup tables for 4 major currencies are trivial to maintain for a demo
4. **Fallback:** Empty or unrecognized pairs gracefully fall back to the full 4-currency dashboard

For production expansion beyond 4 currencies, an LLM-based router with validated output could replace the deterministic one.

---

## 17. API Keys Required

| Key | Env Var | Required | Source |
|---|---|---|---|
| OpenRouter | `OPENROUTER_API_KEY` | ✅ Yes | https://openrouter.ai/keys |
| Tavily | `TAVILY_API_KEY` | ✅ Yes | https://tavily.com |
| LangSmith | `LANGSMITH_API_KEY` | ❌ Optional | https://smith.langchain.com |

FRED and CFTC COT data require no API keys.

---

## 18. Known Issues / Technical Debt

| Issue | Location | Severity | Status |
|---|---|---|---|
| COT data parsing is brittle | `tools/cot_data.py` | Medium | Open — scrapes HTML from CFTC, may break if format changes |
| langgraph-checkpoint version conflict | `requirements.txt` | Low | Warning — `langgraph-checkpoint` 4.x installed but `langgraph 0.2.76` wants `<3.0.0`. Imports work fine. |

All other items from the original technical debt list have been resolved in commit `1b6ed2c`.

---

## 19. Next Steps

1. **End-to-end testing:** Run Streamlit app with real query, walk through both gates
2. **Prompt evaluation:** Run `evals/run_evals.py` to compare prompt variants
3. **Demo preparation:** Record walkthrough showing full pipeline flow
4. **COT data hardening:** Add fallback parsing or API-based COT source
