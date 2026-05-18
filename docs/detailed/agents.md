# Agents — Detailed Documentation

The `agents/` module contains all LLM-powered and deterministic nodes in the graph. Each agent is a pure function that reads from `StrategyState` and returns a dictionary of updates.

---

## 1. `agents/planner.py` — Query → ResearchPlan

**Node name:** `planner`

**Function signature:**
```python
def planner_node(state: dict) -> dict:
    """Parses natural language query into structured ResearchPlan."""
```

### Behavior
1. Reads `raw_query` from state
2. Loads `prompts/planner.txt` as system prompt
3. Invokes LLM with temperature `0.0`
4. Strips markdown fences and parses JSON
5. Validates against `ResearchPlan` Pydantic model
6. Returns `{"research_plan": plan.model_dump()}`

### Prompt (`prompts/planner.txt`)
Instructs the LLM to parse a natural language trading query into a structured JSON object with fields: theme, target_pairs, preferred_horizon, risk_constraints, session_preferences, strategy_type_hint, data_sources_needed, num_hypotheses_requested.

### Error Handling
- Markdown fences are stripped before JSON parsing (`strip_markdown_fences`)
- `json.JSONDecodeError` will propagate up and be caught by Streamlit UI try/except

---

## 2. `agents/data_router.py` — Deterministic Data Routing

**Node name:** `data_router`

**Function signature:**
```python
def data_router_node(state: dict) -> dict:
    """Maps research_plan to a structured DataRequest."""
```

### Behavior
1. Reads `research_plan` from state
2. Extracts currencies from `target_pairs` (e.g., `EURUSD` → `EUR`, `USD`)
3. Maps currencies to:
   - FX tickers: append `=X` suffix (`EURUSD` → `EURUSD=X`)
   - FRED series: hardcoded lookup (`USD` → `DGS10`, `EUR` → `IRLTLT01EZM156N`)
   - COT codes: hardcoded lookup (`EUR` → `099741`)
4. Generates contextual search queries for Tavily and arXiv from theme + pairs
5. Returns `{"data_request": request.model_dump()}`

### Currency Extraction (`_extract_currencies`)
```python
def _extract_currencies(pairs: list[str]) -> list[str]:
    # "EURUSD" → ["EUR", "USD"]
    # "GBPJPY" → ["GBP", "JPY"]
    # Non-standard pairs fall back to substring search against known currencies
```

### Hardcoded Mappings (Demo Scope: 4 Majors)

| Currency | FX Ticker | FRED Series | COT Code |
|---|---|---|---|
| USD | USD=X | DGS10 (US 10Y Treasury) | 095741 |
| EUR | EUR=X | IRLTLT01EZM156N (Germany 10Y) | 099741 |
| GBP | GBP=X | IRLTLT01GBM156N (UK 10Y Gilt) | 096742 |
| JPY | JPY=X | IRLTLT01JPM156N (Japan 10Y) | 097741 |

### Fallback
If `target_pairs` is empty, falls back to `DEFAULT_PAIRS = ["EURUSD", "GBPUSD", "USDJPY"]`.

### Design Decision: No LLM
The Data Router is intentionally deterministic (zero LLM calls) for:
- **Speed:** ~0ms vs ~1–2s for an LLM call
- **Reliability:** No hallucination risk for FRED series codes
- **Simplicity:** 4-currency lookup tables are trivial to maintain

---

## 3. `agents/source_parser.py` — Parallel Data Fetching & Parsing

**Node name:** `source_parser`

**Function signature:**
```python
def source_parser_node(state: dict) -> dict:
    """Calls all needed tools in parallel using parameters from data_request."""
```

### Behavior
1. Reads `research_plan` and `data_request` from state
2. Builds a dynamic dict of tool call lambdas based on `data_sources_needed`
3. **Step 1 — Fetch:** Executes all tool calls in parallel via `ThreadPoolExecutor(max_workers=5)`
4. **Step 2 — Parse:**
   - **Tavily** (unstructured web text): Parsed via lightweight LLM call with `prompts/source_parser.txt`
   - **FX, FRED, COT, arXiv** (structured data): Pass through raw with line splitting and error filtering; cap at 50 facts to protect context window
5. Returns `{"parsed_sources": parsed_sources}`

### Tool Mapping

| Source | Tool Function | Parameters from `data_request` |
|---|---|---|
| fx_data | `tools.fx_data.get_recent_fx_summary` + `get_vix_summary` | `fx_tickers` |
| fred_data | `tools.fred_data.get_macro_summary_for_currencies` | `cot_currencies` |
| cot_data | `tools.cot_data.get_cot_for_currencies` | `cot_currencies` |
| tavily | `tools.tavily_search.search_macro_context` | `tavily_queries[0]` |
| arxiv | `tools.arxiv_search.search_fx_papers` | `arxiv_queries[0]` |

### Error Handling
- Per-source isolation: one failed source does not block others
- Failed sources return `{"source_type": "...", "relevant_facts": ["Error fetching ..."]}`
- Fetch timeouts and exceptions are caught and logged as warnings

### Performance
- Typical execution time: 3–8 seconds (dominated by network I/O)
- Parallel fetch provides ~3x speedup over sequential

---

## 4. `agents/research.py` — Hypothesis Generation

**Node name:** `research`

**Function signature:**
```python
def research_node(state: dict) -> dict:
    """Generates ranked candidate hypotheses from parsed sources."""
```

### Behavior
1. Reads `research_plan` and `parsed_sources` from state
2. Builds compressed context string from parsed sources
3. Loads `prompts/research.txt` as system prompt
4. Invokes LLM with temperature `0.3`
5. Strips markdown fences and parses JSON
6. **Auto-fills missing fields** for each hypothesis:
   - Missing `rationale` → `"No rationale provided by model."`
   - Missing `supporting_evidence` → `["No evidence provided."]`
   - Missing `currency_pairs` → `plan.target_pairs` or `["EURUSD=X"]`
   - Missing `signal_horizon` → `plan.preferred_horizon` or `"hours"`
   - Missing `confidence` → `0.5`
7. Validates each hypothesis against `Hypothesis` Pydantic model
8. **Fallback:** If no valid hypotheses, returns a default "Fallback Momentum Strategy"
9. Returns `{"candidate_hypotheses": hypotheses}`

### Prompt (`prompts/research.txt`)
Instructs the LLM to generate exactly N ranked hypotheses from the provided research plan and parsed data sources. Each hypothesis must include title, rationale, supporting evidence, currency pairs, signal horizon, and confidence score.

### Error Handling
- Incomplete LLM output is repaired with sensible defaults rather than failing
- Invalid hypotheses are skipped with a warning log
- Total failure falls back to a generic momentum hypothesis so the pipeline never stalls

---

## 5. `agents/hypothesis_validator.py` — Deterministic Validation

**Node name:** `hypothesis_validator`

**Function signature:**
```python
def hypothesis_validator_node(state: dict) -> dict:
    """Validate all candidate hypotheses against price data."""
```

### Behavior
1. Reads `candidate_hypotheses` from state
2. For each hypothesis:
   - Fetches 3 months of hourly OHLCV from yfinance for the primary pair
   - Infers `signal_type` from title/rationale (mean_reversion, momentum, breakout, carry)
   - Computes statistical signals based on signal type
   - Assigns `data_support_score` (0.0–1.0) and `validation_notes`
3. Sorts all hypotheses by `data_support_score` descending
4. Applies diversity filter: selects up to `num_hypotheses_requested` hypotheses with unique (pair, session, signal_type) combinations
5. Returns `{"candidate_hypotheses": diverse_hypotheses}`

### Scoring Functions

#### Mean-Reversion (`_score_mean_reversion`)
- **Hurst exponent** via R/S analysis:
  - `< 0.45` → +0.5 (mean-reverting)
  - `> 0.55` → +0.0 (trending)
  - Otherwise → +0.25 (neutral)
- **Lag-1 autocorrelation of returns**:
  - `< -0.05` → +0.5 (reverts)
  - `> 0.05` → +0.0 (trends)
  - Otherwise → +0.25 (neutral)

#### Momentum (`_score_momentum`)
- **Positive autocorrelation**: `> 0.05` → +0.5
- **Directional drift**: `|net_return| > volatility * 0.5` → +0.5

#### Breakout (`_score_breakout`)
- **Elevated ATR**: `ATR > ATR_mean * 1.2` → +0.5
- **Wide Bollinger Bands**: `BB_width > 0.02` → +0.5

#### Carry (`_score_carry`)
- **Sustained drift**: `|net_return| > 2.0%` → +0.5
- **Positive Sharpe**: `Sharpe > 0.3` → +0.5

### Diversity Filter (`_select_diverse_hypotheses`)
```python
def _select_diverse_hypotheses(hypotheses, max_count=3):
    # Greedy selection ensuring unique (pair, session, signal_type) combos
    # Prevents showing the user 3 variations of the same mean-reversion idea
```

### Session Extraction (`_extract_session`)
Infers trading session from hypothesis title via keyword matching:
- `tokyo`, `asian` → "tokyo"
- `london`, `european` → "london"
- `new york`, `ny `, `us session`, `american` → "new_york"

### Performance
- Typical execution time: 2–5 seconds per hypothesis (dominated by yfinance download)
- Sequential execution (could be parallelized with `ThreadPoolExecutor` in future)

### Design Decision: No LLM
Pure pandas/numpy statistical tests. Fast, deterministic, and grounded in actual price data.

---

## 6. `agents/strategy_designer.py` — Hypothesis → Strategy Spec

**Node name:** `strategy_designer`

**Function signature:**
```python
def strategy_designer_node(state: dict) -> dict:
    """Converts hypothesis to executable StrategySpec JSON."""
```

### Behavior
1. Reads `hypothesis`, `human_notes_gate1`, `critique_history`, `current_strategy_spec` from state
2. Increments `attempt` counter
3. Builds critique context:
   - Rolling summary: prior critiques compressed to 1 line each
   - Detailed retry context: explicit issue/fix instructions from last critique
4. Loads `prompts/strategy_designer.txt` as system prompt
5. Invokes LLM with temperature `0.1`
6. Cleans LLM output: strips markdown fences, attempts JSON parse
7. **JSON fallback:** If direct parse fails, uses `extract_json_object()` (brace counting)
8. **Backfills missing fields:** `trading_hours_utc`, `lookback_window`, `max_hold_period`, `stop_loss`, `position_sizing`, `filters`
9. Validates against `StrategySpec` Pydantic model
10. Appends to `strategy_versions` history
11. Returns `{"current_strategy_spec": spec, "strategy_versions": versions, "attempt": attempt}`

### Field Backfilling (`_backfill_strategy_spec`)

| Field | Default | Derivation |
|---|---|---|
| `trading_hours_utc` | `["00:00-23:59"]` | Inferred from `trading_sessions` via `_SESSION_HOURS` lookup |
| `lookback_window` | `"30 bars"` | Static default |
| `max_hold_period` | `"8 hours"` | Static default |
| `stop_loss` | `"30 pips"` | Static default |
| `position_sizing` | `"fixed"` | Static default |
| `filters` | `[]` | Empty list |

Session hours lookup:
```python
_SESSION_HOURS = {
    "tokyo": "00:00-09:00",
    "london": "07:00-16:00",
    "ny": "13:00-22:00",
    "asian": "00:00-09:00",
    "european": "07:00-16:00",
    "american": "13:00-22:00",
}
```

### Critique Context (`build_critique_context`)
```python
# Attempt 1: FAIL — issues: OVERFITTING, SHARPE_THRESHOLD
# Attempt 2: FAIL — issues: SESSION_FILTER
#
# --- CURRENT CRITIQUE (Attempt 3) ---
# Verdict: FAIL
# - OVERFITTING: IS Sharpe 2.1 vs OOS Sharpe 0.3
#   Suggested fix: Add session filter or reduce indicator count
```

### Detailed Retry Context (`build_detailed_retry_context`)
```python
# === PREVIOUS ATTEMPT FAILED ===
# Verdict: FAIL
# Reasoning: Strategy is overfit to in-sample data...
#
# Specific failures you MUST address:
# 1. ISSUE: OVERFITTING
#    PROBLEM: IS Sharpe 2.1 vs OOS Sharpe 0.3
#    FIX: Add session filter or reduce indicator count
#
# === END OF FAILURE REPORT ===
```

### Error Handling
- `cannot_fix` flag: If the LLM sets `"cannot_fix": true`, the node returns early with `loop_exit_reason: "cannot_fix"`
- JSON parse failure: Falls back to `extract_json_object()`, then returns `loop_exit_reason: "llm_json_error"` if that also fails
- LangSmith `@traceable(run_type="llm", name="strategy_designer")`

---

## 7. `agents/backtest.py` — Signal Code Generation & Sandbox Execution

**Node name:** `backtest`

**Function signature:**
```python
def backtest_node(state: dict) -> dict:
    """Generates signal code, runs pre-flight checks, executes in sandbox."""
```

### Behavior
1. Reads `current_strategy_spec` from state
2. Loads `prompts/backtest.txt` as system prompt
3. Invokes LLM with temperature `0.0` to generate `compute_indicators()` and `generate_signals()`
4. **Cleans code:**
   - Strips markdown code fences
   - Sanitizes unicode smart punctuation (em-dash → `--`, curly quotes → straight, ellipsis → `...`)
5. **Injects spec variables:** STOP_LOSS, MAX_HOLD_PERIOD, POSITION_SIZING, FILTERS, TRADING_SESSIONS, TRADING_HOURS_UTC
6. **Pre-flight checks:**
   - `_syntax_check()` — validates via Python `compile()`
   - `_loop_check()` — bans `while` loops, row-wise `for` loops, recursive calls
7. Wraps in `backtest_runner/template.py` scaffold
8. Executes via `backtest_runner/sandbox.run_backtest()`
9. **Retry logic:**
   - If sandbox fails → retry once with error-context prompt (`_build_retry_prompt`)
   - If zero trades → retry once with zero-trade prompt (`_build_zero_trade_retry_prompt`)
   - Post-retry syntax check on regenerated code
10. Validates successful results against `BacktestResults` Pydantic model
11. Returns `{"current_backtest_results": results, "backtest_code": code, "backtest_error": ""}` or failure dict

### Pre-Flight Checks

#### `_syntax_check(code)`
- Calls `compile(code, '<string>', 'exec')`
- On `SyntaxError`: extracts line context (±3 lines) and returns detailed error message
- **Impact:** Catches ~60% of LLM-generated code errors before sandboxing

#### `_loop_check(code)`
- Bans `while` loops (regex: `r'\s*while\s+'`)
- Bans row-wise `for` loops over DataFrames (regex: `r'\s*for\s+.*\s+in\s+df'`)
- Bans recursive calls to `compute_indicators()` or `generate_signals()`
- **Impact:** Prevents infinite loops that would timeout the sandbox

#### `_sanitize_code(code)`
Replaces unicode smart punctuation with ASCII equivalents:
| Unicode | ASCII |
|---|---|
| `\u2014` (em-dash) | `--` |
| `\u2013` (en-dash) | `-` |
| `\u201c` / `\u201d` (curly quotes) | `"` |
| `\u2018` / `\u2019` (curly single) | `'` |
| `\u2026` (ellipsis) | `...` |

**Impact:** Prevents `SyntaxError` from LLMs copying formatted text.

### Retry Prompts

#### `_build_retry_prompt(error, code, spec)`
- Includes the error message
- Extracts line context around the error (±3 lines)
- Adds CRITICAL instruction about boolean operator completeness (`&` and `|` must have expressions on both sides)
- Includes original strategy spec

#### `_build_zero_trade_retry_prompt(code, spec)`
- Lists common causes: missing indicator columns, mutually exclusive conditions, NaN handling, restrictive session filters
- Includes the original code and spec

### Failure Fallback (`_make_failure_result`)
Returns zeroed metrics so the Risk Critic can evaluate the failure:
```python
{
    "sharpe_ratio": 0, "max_drawdown_pct": 0, "win_rate": 0,
    "profit_factor": 0, "total_trades": 0, "avg_hold_hours": 0,
    "gross_pnl_pips": 0, "net_pnl_pips_after_costs": 0,
    "by_session": {}, "in_sample_sharpe": 0, "out_of_sample_sharpe": 0,
    "equity_curve_data": [],
}
```

### LangSmith
`@traceable(run_type="llm", name="backtest")`

---

## 8. `agents/risk_critic.py` — Backtest Evaluation

**Node name:** `risk_critic`

**Function signature:**
```python
def risk_critic_node(state: dict) -> dict:
    """Evaluates strategy + backtest results and produces structured critique."""
```

### Behavior
1. Reads `current_strategy_spec`, `current_backtest_results`, `attempt`, `backtest_error`, `critique_history` from state
2. Loads `prompts/risk_critic.txt` as system prompt
3. Invokes LLM with temperature `0.0`
4. Strips markdown fences and parses JSON
5. **Schema normalization:**
   - `issues` / `issue` → `specific_issues`
   - `recommendation` / `explanation` / `detailed_analysis` → `reasoning`
   - String issues → `CritiqueIssue` dicts
   - Missing `reasoning` → synthesized from issues
6. Validates against `Critique` Pydantic model
7. Appends to `critique_history`
8. Returns `{"critique_history": history}`

### Ordered Checks (in prompt)
1. **BACKTEST_ERROR** — Code failed → `FAIL`
2. **SPREAD_COST_SENSITIVITY** — Net PnL < 60% of gross → issue
3. **SESSION_FILTER** — Trading in illiquid sessions → issue
4. **OVERFITTING** — IS Sharpe / OOS Sharpe > 1.5 → issue
5. **TRADE_FREQUENCY** — ≤50 trades → issue
6. **DRAWDOWN** — Max drawdown ≥15% → issue
7. **SHARPE_THRESHOLD** — OOS Sharpe ≤0.5 → issue

### Verdicts
- `PASS` — All checks passed, proceed to Gate #2
- `CONDITIONAL` — Minor issues, acceptable with caveats
- `FAIL` — Critical issues, retry if attempts remain

### Schema Normalization Details

The LLM may return field names that don't match the strict `Critique` schema. The agent handles:

| LLM Output | Normalized To |
|---|---|
| `issues` (list) | `specific_issues` |
| `issue` (string) | `specific_issues: [{"issue": "..."}]` |
| `recommendation` | `reasoning` |
| `explanation` | `reasoning` |
| `detailed_analysis` (dict) | `reasoning` (flattened to key: value lines) |
| String in `specific_issues` | `CritiqueIssue` dict with defaults |

This normalization makes the agent resilient to prompt/LLM drift.

### LangSmith
`@traceable(run_type="llm", name="risk_critic")`

---

## 9. `agents/strategy_card.py` — Markdown Card Generation

**Node name:** `strategy_card_writer`

**Function signature:**
```python
def strategy_card_node(state: dict) -> dict:
    """Generates production-ready Markdown strategy card."""
```

### Behavior
1. Reads all pipeline state: `hypothesis`, `current_strategy_spec`, `current_backtest_results`, `critique_history`, `strategy_versions`
2. Builds iteration history string from `zip(strategy_versions, critique_history)`
3. Loads `prompts/strategy_card.txt` as system prompt
4. Invokes LLM with temperature `0.2`
5. Constructs `PipelineResult` dict with all state
6. Returns `{"strategy_card": card, "pipeline_results": [result]}`

### Prompt (`prompts/strategy_card.txt`)
Instructs the LLM to write a comprehensive strategy card including:
- Strategy rationale and hypothesis
- Full specification (entry, exit, stops, sizing, sessions, filters)
- Backtest results summary
- Risk assessment and critique summary
- Iteration history (attempts and outcomes)
- Monitoring triggers and next steps

### Output Format
Markdown document suitable for direct use in trading operations documentation.

---

## Agent Summary Table

| Agent | LLM? | Temp | Reads | Writes | Key Feature |
|---|---|---|---|---|---|
| Planner | ✅ | 0.0 | `raw_query` | `research_plan` | Intent parsing |
| Data Router | ❌ | — | `research_plan` | `data_request` | Deterministic routing |
| Source Parser | Hybrid | 0.0 | `research_plan`, `data_request` | `parsed_sources` | Parallel fetch, selective LLM parse |
| Research | ✅ | 0.3 | `research_plan`, `parsed_sources` | `candidate_hypotheses` | Auto-fill defaults + fallback |
| Hypothesis Validator | ❌ | — | `candidate_hypotheses` | `candidate_hypotheses` | Statistical validation + diversity filter |
| Strategy Designer | ✅ | 0.1 | `hypothesis`, `critique_history` | `current_strategy_spec` | Field backfill, JSON fallback, retry context |
| Backtest | ✅ | 0.0 | `current_strategy_spec` | `current_backtest_results` | Pre-flight checks, sandbox, retry |
| Risk Critic | ✅ | 0.0 | `spec`, `results`, `error` | `critique_history` | Schema normalization, 7 ordered checks |
| Strategy Card | ✅ | 0.2 | All pipeline state | `strategy_card` | Markdown generation |
