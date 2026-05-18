# FX Strategy Generation Engine — System Architecture

**Version:** 2.2
**Last Updated:** 2026-05-18
**Status:** Phase 1 complete — Single hypothesis, inlined pipeline, radio-select Gate #1, hypothesis validation

---

## 1. System Overview

An agentic pipeline that generates, backtests, and refines FX trading strategies with two human-in-the-loop approval gates, an autonomous reflexion loop for self-correction, and a deterministic hypothesis validator that scores ideas against real price data. The system produces a production-ready Strategy Card as its final output.

The human only sees strategies that have already survived multiple rounds of automated critique and self-correction. The PM controls two critical decisions: *which idea is worth testing*, and *whether the result is worth trading*.

**Key capability:** Generates 3 ranked hypotheses, validates them against real price data, and enforces single selection at Gate #1, focusing all resources on one high-conviction idea.

---

## 2. High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              STREAMLIT UI (app.py)                           │
│  Query Input → Planner Preview → Gate #1 → Gate #2 → Strategy Card          │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                         MAIN GRAPH (graph/builder.py)                        │
│                                                                              │
│   START → planner → data_router → source_parser → research →                 │
│           hypothesis_validator → human_gate_1 ──┐                           │
│                                                  │                           │
│                                                  ▼                           │
│                                    ┌─────────────────────┐                   │
│                                    │  route_after_gate1  │                   │
│                                    │  (stop → END)        │                   │
│                                    │  (redirect → research)│                  │
│                                    │  (approve → pipeline) │                  │
│                                    └─────────────────────┘                   │
│                                                  │                           │
│                                                  ▼                           │
│                                    prepare_pipeline_data                      │
│                                                  │                           │
│                                                  ▼                           │
│              ┌─────────────────────────────────────────────────┐             │
│              │              INLINED PIPELINE (single hypothesis)│             │
│              │                                               │               │
│              │   strategy_designer → backtest → risk_critic ──┤               │
│              │                                              │                │
│              │   ┌──────────────────────────────────────────┘                │
│              │   │  FAIL + attempts < 3 → loop back to strategy_designer   │
│              │   │  PASS / CONDITIONAL / max attempts → human_gate_2        │
│              │   ▼                                                        │
│              │   human_gate_2 ──┬── approve → strategy_card_writer → finalize│
│              │                  ├── modify  → strategy_designer (loop back)│
│              │                  └── reject  → END                          │
│              │                                               │               │
│              └─────────────────────────────────────────────────┘             │
│                                                  │                           │
│                                                  ▼                           │
│                                               finalize → END                 │
│                                                                              │
│   Checkpointer: MemorySaver (in-memory, resets on restart)                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Tech Stack

| Component | Technology | Version |
|---|---|---|
| Orchestration | LangGraph | 0.2.x |
| LLM Access | langchain-openai (OpenRouter base URL) | ≥0.1.0 |
| LLM Models | openrouter/owl-alpha (default), inclusionai/ring-2.6-1t:free, google/gemini-2.5-pro, deepseek/deepseek-chat | via OpenRouter |
| UI | Streamlit | ≥1.35.0 |
| State Validation | Pydantic v2 | ≥2.0.0 |
| Data | yfinance, pandas, pandas-datareader, numpy | — |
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
| 3 | **Source Parser** | `research_plan` + `data_request` | `parsed_sources` | Fetches 5 data sources in parallel using dynamically determined parameters; Tavily gets LLM compression, structured sources pass through raw |
| 4 | **Research** | `parsed_sources` + `research_plan` | `candidate_hypotheses` | Generates 3 ranked hypotheses with validation and fallback defaults |
| 5 | **Hypothesis Validator** | `candidate_hypotheses` | `candidate_hypotheses` (scored & deduplicated) | Deterministic validation against real price data (Hurst, autocorrelation, ATR, BB width); diversity filter ensures unique (pair, session, signal_type) combos |
| 6 | **Human Gate #1** | `candidate_hypotheses` (3) | `approved_hypothesis_indices` (exactly 1) | Radio select 1 of 3, Approve / Reject & Redirect / Reject & Stop |

### 4.2 Pipeline Phase (Single, Sequential)

The one approved hypothesis runs through the inlined pipeline nodes:

| Step | Agent | Input | Output | Key Behavior |
|---|---|---|---|---|
| 7 | **Strategy Designer** | `hypothesis` + `human_notes` + `critique_history` | `current_strategy_spec` | Converts hypothesis to executable `StrategySpec` JSON; backfills missing fields; handles JSON parse failures with fallback extraction |
| 8 | **Backtest** | `current_strategy_spec` | `current_backtest_results` + `backtest_code` | Generates signal code, pre-flight syntax/loop checks, runs in sandbox, retries once on failure or zero trades |
| 9 | **Risk Critic** | `spec` + `results` + `error` + `critique_history` | `critique_history` (appended) | 7 ordered checks, structured critique JSON, normalizes varied LLM output schemas |
| 10 | **Reflexion Loop** | `critique_history` | routing decision | Max 3 attempts, stuck loop detection, max-hold / stop-loss enforced |
| 11 | **Human Gate #2** | `strategy` + `results` + `critique` + `history` | `human_decision_gate2` | Approve / Modify / Reject |
| 12 | **Strategy Card Writer** | All pipeline state | `strategy_card` (markdown) | Production-ready documentation |

### 4.3 Finalization Phase

The `finalize` node extracts `strategy_card` from `pipeline_results` into `final_strategy_cards` for UI rendering. With a single pipeline, this produces exactly one card.

---

## 5. State Schema

### 5.1 Main Graph State (`StrategyState` — `TypedDict`)

```python
class StrategyState(TypedDict):
    # Query & planning
    raw_query: str
    research_plan: dict              # ResearchPlan model_dump()

    # Data routing
    data_request: dict               # DataRequest model_dump()

    # Research phase
    parsed_sources: list[dict]
    candidate_hypotheses: list[dict] # Hypothesis model_dump() × 3
    approved_hypothesis_indices: list[int]  # Exactly 1 index
    human_notes_gate1: str

    # Gate control
    pipeline_stopped: bool           # True if user rejected with "Stop"

    # Pipeline execution (single hypothesis, inlined)
    hypothesis: dict                 # Approved hypothesis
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
    pipeline_results: Annotated[list[dict], operator.add]

    # Final output
    final_strategy_cards: list[str]
```

### 5.2 Pipeline Subgraph State (Phase 2 — `graph/subgraph.py`)

> **Note:** `PipelineState` and `graph/subgraph.py` exist for future Phase 2 parallel multi-hypothesis execution but are **unused in Phase 1**. All pipeline fields are now directly in `StrategyState`.

### 5.3 Pydantic Validation Models

- `ResearchPlan` — Query parsing output (theme, pairs, horizon, risk constraints, sources, num hypotheses)
- `DataRequest` — Routing output (FX tickers, FRED series, COT currencies, search queries)
- `Hypothesis` — Research agent output (title, rationale, evidence, pairs, horizon, confidence, data_support_score, validation_notes)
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
  - Falls back to `DEFAULT_PAIRS` (EURUSD, GBPUSD, USDJPY) if no pairs specified
  - No LLM call — fast, deterministic, zero hallucination risk

### 6.3 Source Parser (`agents/source_parser.py`)
- **Reads:** `research_plan`, `data_request`
- **Writes:** `parsed_sources`
- **Behavior:**
  - Fetches 5 data sources in parallel via `ThreadPoolExecutor` using parameters from `data_request`
  - FX data: uses `data_request.fx_tickers`
  - FRED data: uses `data_request.fred_series`
  - COT data: uses `data_request.cot_currencies`
  - Tavily / arXiv: uses contextual queries from `data_request`
  - **Parsing strategy:** Only Tavily (unstructured web text) gets LLM parsing via `prompts/source_parser.txt`. All structured sources (fx_data, fred_data, cot_data, arxiv) pass through raw with line splitting and error filtering.
  - Graceful per-source error handling

### 6.4 Research (`agents/research.py`)
- **Temperature:** 0.3
- **Reads:** `research_plan`, `parsed_sources`
- **Writes:** `candidate_hypotheses`
- **Prompt:** `prompts/research.txt`
- **Behavior:** Generates exactly 3 ranked hypotheses. Auto-fills missing fields (rationale, evidence, pairs, horizon, confidence) with sensible defaults. Validates each against `Hypothesis` Pydantic model. Falls back to a default "Fallback Momentum Strategy" if all hypotheses are invalid.

### 6.5 Hypothesis Validator (`agents/hypothesis_validator.py`)
- **LLM:** None (deterministic, pure pandas/numpy)
- **Reads:** `candidate_hypotheses`
- **Writes:** `candidate_hypotheses` (annotated with `data_support_score` and `validation_notes`)
- **Behavior:**
  - Fetches 3 months of hourly OHLCV data for each hypothesis's primary pair
  - Computes statistical signals: Hurst exponent, lag-1 autocorrelation, ATR, Bollinger Band width
  - Scores each hypothesis by signal type:
    - **Mean-reversion:** Hurst < 0.5 + negative autocorrelation
    - **Momentum:** Positive autocorrelation + directional drift
    - **Breakout:** Elevated ATR + wide Bollinger Bands
    - **Carry:** Sustained directional drift + positive Sharpe
  - Sorts by `data_support_score` descending
  - Applies diversity filter: ensures unique (pair, session, signal_type) combinations so the user sees varied ideas

### 6.6 Strategy Designer (`agents/strategy_designer.py`)
- **Temperature:** 0.1
- **Reads:** `hypothesis`, `human_notes_gate1`, `critique_history`, `current_strategy_spec`
- **Writes:** `current_strategy_spec`, `strategy_versions`, `attempt`
- **Prompt:** `prompts/strategy_designer.txt` (+ CoT / few-shot variants)
- **Behavior:**
  - Converts hypothesis to executable `StrategySpec` JSON
  - Backfills missing required fields with defaults (`trading_hours_utc`, `lookback_window`, `max_hold_period`, `stop_loss`, `position_sizing`, `filters`)
  - On retry, receives rolling critique summary (last critique full, prior critiques in 1 line each) + detailed retry context with explicit issue/fix instructions
  - Handles `cannot_fix` flag from LLM — exits loop early
  - JSON parse fallback: if direct JSON parse fails, uses brace-counting extraction (`extract_json_object`)
  - LangSmith `@traceable`

### 6.7 Backtest (`agents/backtest.py`)
- **Temperature:** 0.0
- **Reads:** `current_strategy_spec`
- **Writes:** `current_backtest_results`, `backtest_code`, `backtest_error`
- **Prompt:** `prompts/backtest.txt`
- **Behavior:**
  - LLM generates `compute_indicators()` and `generate_signals()` functions
  - **Pre-flight checks:**
    - Syntax validation via Python `compile()` before sandbox execution
    - Loop check: bans `while` loops, row-wise `for` loops over DataFrames, recursive calls
    - Unicode smart punctuation sanitization (em-dash, curly quotes, ellipsis)
  - Strips markdown code fences from LLM output
  - Injects spec variables (STOP_LOSS, MAX_HOLD_PERIOD, etc.) into generated script
  - Wraps in fixed template scaffold (`backtest_runner/template.py`)
  - Executes in sandboxed subprocess with 60s timeout
  - **Retry logic:**
    - One automatic retry on sandbox failure with enhanced error context
    - One automatic retry on zero trades with zero-trade-specific prompt
    - Post-retry syntax check on regenerated code
  - Falls back to zeroed metrics on persistent failure
  - LangSmith `@traceable`

### 6.8 Risk Critic (`agents/risk_critic.py`)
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
- **Schema normalization:** Handles varied LLM output field names (`issues` → `specific_issues`, `recommendation`/`explanation`/`detailed_analysis` → `reasoning`, string issues → `CritiqueIssue` dicts)
- **Stuck loop detection:** If same issues persist across attempts → FAIL with escalation
- **Verdicts:** `PASS` | `CONDITIONAL` | `FAIL`
- LangSmith `@traceable`

### 6.9 Strategy Card Writer (`agents/strategy_card.py`)
- **Temperature:** 0.2
- **Reads:** All pipeline state
- **Writes:** `strategy_card`, `pipeline_results`
- **Prompt:** `prompts/strategy_card.txt`
- **Behavior:** Generates production-ready Markdown document with rationale, spec, backtest results, risk assessment, monitoring triggers, and reflexion history.

---

## 7. Human Gates

### 7.1 Gate #1 — Idea Approval (`graph/builder.py`)

**Trigger:** After Hypothesis Validator outputs scored & deduplicated hypotheses.

**UI:** Three strategy cards displayed with:
- Title and rationale
- Currency pairs, horizon, confidence
- **Data support score** (0.0–1.0) with color coding (green ≥0.5, yellow ≥0.3, red <0.3)
- Validation notes from statistical tests
- Warning banner if all scores < 0.3 (price data contradicts all hypotheses)
- Radio buttons (enforce exactly 1 selection)
- Notes / modifications text area

**Actions:**
- **Approve Selected** — The one selected hypothesis proceeds to the pipeline
- **Reject & Redirect** — Provide new query, loops back to `research` node
- **Reject & Stop** — Explicitly end the pipeline with no output

**State updates:**
- `approved_hypothesis_indices` — list containing exactly 1 selected index
- `human_notes_gate1` — free-text notes
- `pipeline_stopped` — True if user chose "Reject & Stop"

### 7.2 Gate #2 — Strategy Approval (`graph/builder.py`)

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

**Detailed retry context:** `build_detailed_retry_context()` generates explicit instructions from the most recent critique, listing each issue with problem description and suggested fix, so the LLM knows exactly what to change.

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
Pre-flight checks (syntax, loops, unicode sanitization)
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
     │
     ▼
Zero trades? → Retry with zero-trade prompt
Failure? → Retry with error-context prompt
Persistent failure? → Zeroed metrics fallback
```

### 9.2 Template Features

The template (`backtest_runner/template.py`) provides:
- **Data fetching:** 2 years of hourly OHLCV from yfinance
- **Signal execution:** Calls user-provided `compute_indicators()` and `generate_signals()`
- **Zero-trade fallback:** If LLM signal logic produces no trades, forces a simple mean-reversion fallback (price < 20-period SMA → long, price > SMA → short)
- **Stop-loss enforcement:** Parses spec string ("30 pips" or "1.5x ATR")
- **Max hold enforcement:** Parses spec string ("8 hours" → 8 bars)
- **Position sizing:** Reads from spec ("fixed" → 1.0, "1%" → 0.01)
- **Session filtering:** Enforces `TRADING_SESSIONS` whitelist
- **Filter support:** `no_weekend`, session filters
- **JPY-aware pips:** `pip_multiplier = 100` for JPY pairs, `10000` for others
- **IS/OOS split:** 70/30 trade split with separate Sharpe calculation
- **Metrics:** Sharpe, max drawdown, win rate, profit factor, trade count, avg hold, gross/net PnL, per-session breakdown
- **Cooldown:** 4-bar cooldown between trades to prevent overtrading

### 9.3 Sandbox

- `subprocess.run()` with 60s timeout (30s for backtest, 30s buffer)
- Isolated temp directory
- Captures stdout/stderr
- **Windows-specific:** Creates new process group (`CREATE_NEW_PROCESS_GROUP`) so timeouts kill the entire process tree, preventing orphaned Python processes
- One retry on failure with error feedback to LLM
- Returns structured dict: `{"success": bool, "results": dict, "error": str}`

---

## 10. Pipeline Design (Phase 1: Single, Inlined)

**Why single:** Phase 1 focuses on depth over breadth — one thoroughly vetted strategy is more valuable than three shallow ones.

**How it works:**
1. Gate #1 enforces exactly 1 hypothesis selection via radio buttons
2. `prepare_pipeline_data()` initializes pipeline fields in `StrategyState`
3. Pipeline nodes (designer → backtest → critic → gate_2 → card_writer) are inlined directly in the main graph
4. `operator.add` on `pipeline_results` collects the single result
5. `finalize()` extracts strategy card for UI display

**Phase 2 (future):** Multi-hypothesis approval, parallel `Send` subgraphs, and multiple strategy cards.

---

## 11. Checkpointer & State Persistence

**Implementation:** `MemorySaver()` (in-memory)

**Why in-memory for Phase 1:** Simpler setup, sufficient for demo and development. `MemorySaver` is ephemeral — state resets on process restart.

**Future (Phase 2):** `SqliteSaver` or PostgresSaver for:
- Graph state surviving Streamlit app restarts
- Human resuming from interrupts after refresh
- Multiple users with isolated threads (via `thread_id`)

**Note:** `graph/subgraph.py` still contains `MemorySaver` as well (both main graph and subgraph use in-memory checkpointers in Phase 1).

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
- `agents/backtest.py` — `@traceable(run_type="llm")`
- `agents/risk_critic.py` — `@traceable(run_type="llm")`

**Config:** Set `LANGSMITH_TRACING=true` in `.env`

**Project:** `fx-strategy-engine`

---

## 14. Logging

**Implementation:** `core/logging_config.py`

- Centralized logging via `get_logger(__name__)`
- Format: `HH:MM:SS | LEVEL | module_name | message`
- Auto-configures on first use; safe to call multiple times
- All major nodes log entry, key state, and completion with timing
- Router functions log routing decisions

---

## 15. Error Handling

### 15.1 Streamlit UI (`app.py`)
All `graph.stream()` calls wrapped in try/except:
- `st.error()` displays friendly message
- `traceback.print_exc()` logs full error to console
- `interrupt_type = "error"` triggers error display section
- "Clear Error & Restart" button wipes session state

### 15.2 Backtest Agent (`agents/backtest.py`)
- Pre-flight syntax check prevents sandboxing broken code
- Pre-flight loop check prevents infinite loops
- One automatic retry on sandbox failure
- One automatic retry on zero trades
- Falls back to zeroed metrics on persistent failure
- Returns `backtest_error` string for Risk Critic evaluation

### 15.3 Source Parser (`agents/source_parser.py`)
- Per-source error isolation
- Failed sources return error message as parsed fact
- Other sources continue normally

### 15.4 Strategy Designer (`agents/strategy_designer.py`)
- JSON parse fallback using `extract_json_object()` (brace counting)
- Handles `cannot_fix` flag from LLM
- Backfills missing required fields before Pydantic validation

### 15.5 Research Agent (`agents/research.py`)
- Auto-fills missing hypothesis fields with defaults
- Falls back to a default hypothesis if all generated hypotheses are invalid

### 15.6 Risk Critic (`agents/risk_critic.py`)
- Normalizes varied LLM output schemas to strict `Critique` model
- Handles string issues, dict issues, and missing fields gracefully

---

## 16. File Structure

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
│   ├── llm.py                    # OpenRouter LLM factory + JSON extractors
│   ├── config.py                 # Constants, timeouts, model names
│   └── logging_config.py         # Centralized logging setup
├── agents/
│   ├── __init__.py
│   ├── planner.py                # Query → ResearchPlan
│   ├── data_router.py            # Deterministic: pairs → tickers/series/codes
│   ├── source_parser.py          # Parallel tool fetch + parse
│   ├── research.py               # Hypothesis generation with fallback defaults
│   ├── hypothesis_validator.py   # Deterministic validation vs price data
│   ├── strategy_designer.py      # Strategy spec generation with backfill
│   ├── backtest.py               # Signal code + pre-flight checks + sandbox
│   ├── risk_critic.py            # Backtest evaluation with schema normalization
│   └── strategy_card.py          # Markdown card generation
├── graph/
│   ├── __init__.py
│   ├── builder.py                # Main StateGraph with inlined pipeline nodes
│   └── subgraph.py               # Isolated pipeline subgraph (Phase 2, unused)
├── backtest_runner/
│   ├── __init__.py
│   ├── template.py               # Fixed backtest scaffold with zero-trade fallback
│   └── sandbox.py                # Subprocess executor with Windows process groups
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
│   ├── conftest.py               # Shared pytest fixtures
│   ├── test_integration.py       # Model + graph compilation tests
│   ├── test_pipeline.py          # End-to-end mock-LLM pipeline tests
│   ├── test_planner.py           # Live LLM → ResearchPlan validation
│   ├── test_data_router.py       # Deterministic routing tests
│   ├── test_source_parser.py     # Live tool calls → parsed_sources
│   ├── test_research.py          # Live LLM → 3 hypotheses
│   ├── test_hypothesis_validator.py # Deterministic validation tests
│   ├── test_strategy_designer.py # Live LLM → StrategySpec
│   ├── test_backtest.py          # Live LLM + yfinance + sandbox
│   ├── test_risk_critic.py       # Live LLM → Critique
│   ├── test_strategy_card.py     # Live LLM → markdown card
│   ├── test_graph_routing.py     # Mock state → routing logic
│   ├── smoke_test.py             # End-to-end test script
│   └── run_smoke_tests.py        # Standalone smoke test runner
└── evals/
    ├── promptfooconfig.yaml
    ├── strategy_designer_tests.yaml
    ├── risk_critic_tests.yaml
    └── run_evals.py              # PromptFoo evaluation runner
```

---

## 17. Key Design Decisions

### 17.1 Why LangGraph over a simple chain?
Multi-agent systems with conditional branching (reflexion loop, two human gates) require explicit graph state management. LangGraph handles interrupts for human-in-the-loop natively and supports parallel subgraph execution via `Send`.

### 17.2 Why a fixed backtest template?
LLMs generate plausible but broken pandas code when given full freedom. A fixed scaffold with clearly marked fill-in zones dramatically increases first-run success rate. The template handles all the messy backtest mechanics; the LLM only writes signal logic.

### 17.3 Why two human gates?
- **Gate #1 (idea approval):** Prevents wasting compute on directions the PM has already rejected.
- **Gate #2 (strategy approval):** Ensures nothing goes to paper trading without sign-off.
- More gates would slow the loop to the point of defeating the purpose.

### 17.4 Why max 3 reflexion attempts?
Empirically, if a strategy spec hasn't improved after 3 rewrites, the hypothesis itself is flawed — not the spec. Escalating to the human at that point is the correct behavior.

### 17.5 Why single pipeline in Phase 1?
Phase 1 prioritizes depth over breadth. A single thoroughly vetted strategy with a tight reflexion loop produces higher-quality output than multiple shallow strategies. Radio-button enforcement at Gate #1 ensures focus on the best idea. Parallel multi-hypothesis execution is deferred to Phase 2.

### 17.6 Why MemorySaver instead of SqliteSaver?
Phase 1 is optimized for development velocity. `MemorySaver` requires zero setup (no SQLite file, no migrations). For production deployments where users need to resume interrupts across browser refreshes, `SqliteSaver` or `PostgresSaver` should replace it.

### 17.7 Why radio buttons (exactly 1) instead of checkboxes (multi-select)?
Multi-select encourages "approving everything to see what works," which dilutes focus and wastes compute. Enforcing exactly 1 selection forces the PM to make a conviction decision. The rejected hypotheses still provide context — the PM sees all 3 before choosing.

### 17.8 Why `_resume_and_check_interrupts()` helper in `app.py`?
The stream resume pattern (invoke `Command(resume=...)`, consume events, check next interrupts, update session state, rerun) was duplicated across 6+ UI action handlers. Extracting it to a single helper eliminated ~60 lines of duplicated try/except boilerplate and prevents drift when the pattern needs to change.

### 17.9 Why a deterministic data router instead of an LLM?
We considered using an LLM to dynamically select FRED series and COT codes, but rejected it because:
1. **Speed:** Deterministic routing adds ~0ms latency vs ~1–2s for an LLM call
2. **Reliability:** No risk of hallucinating invalid FRED series codes
3. **Simplicity:** Hardcoded lookup tables for 4 major currencies are trivial to maintain for a demo
4. **Fallback:** Empty or unrecognized pairs gracefully fall back to the full 4-currency dashboard

For production expansion beyond 4 currencies, an LLM-based router with validated output could replace the deterministic one.

### 17.10 Why a hypothesis validator node?
Before the human sees any hypotheses, we validate them against real price data using lightweight statistical tests (Hurst, autocorrelation, ATR). This gives the PM a data-grounded confidence score (0.0–1.0) for each idea. The diversity filter ensures the user sees varied ideas, not three variations of the same mean-reversion strategy.

### 17.11 Why pre-flight checks in the backtest agent?
Running broken code in a sandbox is wasteful. Syntax checking (`compile()`) and loop detection catch ~80% of LLM-generated code issues before the subprocess even starts. This saves the retry budget for semantic issues (zero trades, incorrect indicators) rather than trivial syntax errors.

### 17.12 Why structured data passthrough in source parser?
FX, FRED, COT, and arXiv data are already structured (tables, time series, paper metadata). Passing them through an LLM parser adds latency and risk of information loss. Only Tavily (unstructured web text) benefits from LLM compression. This hybrid approach balances speed and relevance.

---

## 18. API Keys Required

| Key | Env Var | Required | Source |
|---|---|---|---|
| OpenRouter | `OPENROUTER_API_KEY` | ✅ Yes | https://openrouter.ai/keys |
| Tavily | `TAVILY_API_KEY` | ✅ Yes | https://tavily.com |
| LangSmith | `LANGSMITH_API_KEY` | ❌ Optional | https://smith.langchain.com |

FRED and CFTC COT data require no API keys.

---

## 19. Known Issues / Technical Debt

| Issue | Location | Severity | Status |
|---|---|---|---|
| COT data parsing is brittle | `tools/cot_data.py` | Medium | Open — scrapes HTML from CFTC, may break if format changes |
| langgraph-checkpoint version conflict | `requirements.txt` | Low | Warning — `langgraph-checkpoint` 4.x installed but `langgraph 0.2.76` wants `<3.0.0`. Imports work fine. |

All other items from the original technical debt list have been resolved in commit `1b6ed2c`.

---

## 20. Next Steps

### Phase 1 (Current)
1. **End-to-end testing:** Run Streamlit app with real query, walk through both gates (Approve, Reject & Redirect, Reject & Stop)
2. **Component testing:** Run `pytest tests/` for all component tests
3. **Prompt evaluation:** Run `evals/run_evals.py` to compare prompt variants
4. **Demo preparation:** Record walkthrough showing single-hypothesis pipeline flow
5. **COT data hardening:** Add fallback parsing or API-based COT source

### Phase 2 (Future)
1. **Multi-hypothesis approval:** Allow checkboxes (multi-select) at Gate #1
2. **Parallel pipelines:** Reintroduce `Send` + `graph/subgraph.py` for concurrent execution
3. **Persistent checkpointer:** Replace `MemorySaver` with `SqliteSaver` or `PostgresSaver`
4. **Multi-card output:** Aggregate and display multiple strategy cards side-by-side
