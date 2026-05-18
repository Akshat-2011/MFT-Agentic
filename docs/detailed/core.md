# Core Components — Detailed Documentation

The `core/` module provides shared infrastructure used by all agents and the graph builder: state schemas, LLM access, configuration, and logging.

---

## 1. `core/state.py` — Pydantic Models & TypedDict State

**Purpose:** Defines the data contracts for the entire system. Every agent reads and writes fields from `StrategyState`, but validates its outputs via Pydantic models.

### 1.1 Pydantic Validation Models

#### `ResearchPlan`
```python
class ResearchPlan(BaseModel):
    theme: str
    target_pairs: list[str] = []
    preferred_horizon: str = ""
    risk_constraints: dict = {}
    session_preferences: dict = {}
    strategy_type_hint: str = ""
    data_sources_needed: list[str] = ["tavily", "arxiv", "fx_data", "fred_data", "cot_data"]
    num_hypotheses_requested: int = 3
```
- **Produced by:** Planner agent
- **Consumed by:** Data Router, Source Parser, Research agent
- **Default sources:** All 5 sources are enabled by default, but the Planner can override based on query context.

#### `DataRequest`
```python
class DataRequest(BaseModel):
    fx_tickers: list[str] = []
    fred_series: list[str] = []
    cot_currencies: list[str] = []
    tavily_queries: list[str] = []
    arxiv_queries: list[str] = []
```
- **Produced by:** Data Router agent
- **Consumed by:** Source Parser agent
- **Design:** Flat structure with typed lists. No nested objects — easy to dump to JSON for LLM prompts.

#### `Hypothesis`
```python
class Hypothesis(BaseModel):
    title: str
    rationale: str
    supporting_evidence: list[str]
    currency_pairs: list[str]
    signal_horizon: str
    confidence: float = Field(ge=0.0, le=1.0)
    data_support_score: float = Field(default=0.0, ge=0.0, le=1.0)
    validation_notes: str = Field(default="")
```
- **Produced by:** Research agent (base fields) + Hypothesis Validator (`data_support_score`, `validation_notes`)
- **Consumed by:** Hypothesis Validator, Human Gate #1, Strategy Designer
- **`data_support_score`:** Ground-truth statistical score (0.0–1.0) computed from real price data.
- **`validation_notes`:** Human-readable summary of statistical checks (e.g., "Hurst=0.42 (mean-reverting); Autocorr=-0.08 (negative — reverts)")

#### `StrategySpec`
```python
class StrategySpec(BaseModel):
    name: str
    pair: str
    signal_type: str
    entry_condition: str
    exit_condition: str
    stop_loss: str
    position_sizing: str
    trading_sessions: list[str]
    trading_hours_utc: list[str]
    lookback_window: str
    max_hold_period: str
    filters: list[str] = []
```
- **Produced by:** Strategy Designer agent
- **Consumed by:** Backtest agent, Risk Critic, Strategy Card Writer
- **`trading_hours_utc`:** Inferred from session names by the Strategy Designer if omitted by the LLM.

#### `BacktestResults`
```python
class BacktestResults(BaseModel):
    sharpe_ratio: float
    max_drawdown_pct: float
    win_rate: float
    profit_factor: float
    total_trades: int
    avg_hold_hours: float
    gross_pnl_pips: float
    net_pnl_pips_after_costs: float
    by_session: dict[str, dict]
    in_sample_sharpe: float
    out_of_sample_sharpe: float
    equity_curve_data: list[float] = []
```
- **Produced by:** Backtest sandbox (via `backtest_runner/template.py`)
- **Consumed by:** Risk Critic, Human Gate #2, Strategy Card Writer
- **`by_session`:** Per-session breakdown with Sharpe and trade count.
- **`in_sample_sharpe` / `out_of_sample_sharpe`:** 70/30 trade split for overfitting detection.

#### `Critique` / `CritiqueIssue`
```python
class CritiqueIssue(BaseModel):
    issue: str
    description: str
    suggested_fix: str

class Critique(BaseModel):
    verdict: str  # "PASS" | "CONDITIONAL" | "FAIL"
    attempt: int
    specific_issues: list[CritiqueIssue] = []
    reasoning: str = ""
```
- **Produced by:** Risk Critic agent
- **Consumed by:** Reflexion loop router, Human Gate #2, Strategy Designer (on retry)
- **Schema normalization:** The Risk Critic normalizes varied LLM output field names to this strict schema.

#### `PipelineResult`
```python
class PipelineResult(BaseModel):
    hypothesis: dict = {}
    approved: bool = False
    strategy_spec: dict = {}
    backtest_results: dict = {}
    critique_history: list[dict] = []
    strategy_card: str = ""
    backtest_code: str = ""
    backtest_error: str = ""
    loop_exit_reason: str = ""
    attempt: int = 0
    strategy_versions: list[dict] = []
```
- **Produced by:** Strategy Card Writer agent
- **Purpose:** Encapsulates the full outcome of a single pipeline run for aggregation.

### 1.2 LangGraph State (`StrategyState`)

A `TypedDict` with `Annotated` fields for LangGraph's reducer semantics:

- `pipeline_results: Annotated[list[dict], operator.add]` — Appends new results without overwriting existing ones (supports future multi-pipeline Phase 2).
- All other fields are standard `TypedDict` entries — last write wins.

**Design decision:** `TypedDict` instead of `BaseModel` for LangGraph state because LangGraph internally mutates state via dictionary operations. Pydantic models are used only at agent boundaries for validation.

---

## 2. `core/llm.py` — LLM Factory & JSON Helpers

**Purpose:** Factory for OpenRouter LLM instances and utilities for cleaning LLM output before JSON parsing.

### 2.1 `get_llm(temperature: float = 0.0) -> ChatOpenAI`

```python
def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    kwargs = {
        "model": os.environ.get("DEFAULT_MODEL", "openrouter/owl-alpha"),
        "openai_api_key": os.environ["OPENROUTER_API_KEY"],
        "openai_api_base": "https://openrouter.ai/api/v1",
        "temperature": temperature,
        "max_tokens": 4096,
    }
    return ChatOpenAI(**kwargs)
```

- **Model selection:** Reads `DEFAULT_MODEL` from environment, falls back to `openrouter/owl-alpha` (free tier).
- **Temperature policy:**
  - `0.0` — Planner, Data Router (deterministic), Backtest, Risk Critic
  - `0.1` — Strategy Designer (slight creativity for spec generation)
  - `0.2` — Strategy Card Writer (narrative generation)
  - `0.3` — Research (creative hypothesis generation)

### 2.2 `strip_markdown_fences(text: str) -> str`

Strips markdown code fences (e.g., ` ```json ... ``` `) from LLM output.

**Algorithm:**
1. Strip whitespace
2. Regex search for opening fence pattern `^```(?:\w+)?\s*\n?(.*?)\n?````
3. Return captured group 1 if matched, else return stripped text

**Why:** Many LLMs wrap JSON output in markdown fences even when instructed not to. This helper prevents `json.JSONDecodeError`.

### 2.3 `extract_json_object(text: str) -> str`

Extracts the first top-level JSON object from a string using brace counting.

**Algorithm:**
1. Find first `{`
2. Iterate character by character, tracking:
   - Brace depth (increment on `{`, decrement on `}`)
   - String state (toggle on `"`, respecting `\` escapes)
3. Return substring from first `{` to matching `}`
4. If braces are unbalanced, return from first `{` to end of string (let `json.loads` fail cleanly)

**Why:** Sometimes LLMs return valid JSON followed by explanatory text. Direct `json.loads` fails on trailing text. This extracts just the JSON object.

**Used by:** Strategy Designer (fallback when `strip_markdown_fences` alone is insufficient).

---

## 3. `core/config.py` — Configuration & Constants

**Purpose:** Centralizes environment variable loading and system constants.

```python
OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
TAVILY_API_KEY = os.environ["TAVILY_API_KEY"]

BACKTEST_TIMEOUT = 30
MAX_REFLEXION_ATTEMPTS = 3
SPREAD_COST_PIPS = 0.5
DEFAULT_MODEL = "openrouter/owl-alpha"

# LangSmith Configuration
LANGSMITH_API_KEY = os.environ.get("LANGSMITH_API_KEY", "")
LANGSMITH_PROJECT = os.environ.get("LANGSMITH_PROJECT", "fx-strategy-engine")
LANGSMITH_TRACING = os.environ.get("LANGSMITH_TRACING", "false").lower() == "true"
```

- **Strict env vars:** `OPENROUTER_API_KEY` and `TAVILY_API_KEY` are required — the app crashes on startup if missing. This is intentional: silent failures from missing keys are harder to debug.
- **Optional env vars:** `LANGSMITH_API_KEY` and `LANGSMITH_TRACING` default to disabled.
- **Constants:**
  - `BACKTEST_TIMEOUT = 30` — seconds for sandbox execution (note: `sandbox.py` uses 60s to include buffer)
  - `MAX_REFLEXION_ATTEMPTS = 3` — hard cap on designer→backtest→critic iterations
  - `SPREAD_COST_PIPS = 0.5` — used in template for net PnL calculation
  - `DEFAULT_MODEL = "openrouter/owl-alpha"` — free-tier default

---

## 4. `core/logging_config.py` — Centralized Logging

**Purpose:** Provides consistent, structured logging across all modules.

### 4.1 `setup_logging(level: int = logging.INFO)`

- Configures the root logger with a `StreamHandler` pointing to `sys.stdout`
- Format: `HH:MM:SS | LEVEL | module_name | message`
- Safe to call multiple times — subsequent calls are no-ops (tracked via `_configured` flag)
- Removes existing `StreamHandler`s before adding a new one to prevent duplicate output in notebooks/reloads

### 4.2 `get_logger(name: Optional[str] = None) -> logging.Logger`

- Returns a `logging.Logger` instance
- Auto-calls `setup_logging()` on first use
- **Usage pattern:** Every module starts with:
  ```python
  from core.logging_config import get_logger
  logger = get_logger(__name__)
  ```

### 4.3 Logging Conventions

All major nodes follow this pattern:
- **Entry:** `logger.info("Node | {node_name} | {key_state}")`
- **Completion:** `logger.info("Node | {node_name} | done | {summary} | {elapsed:.2f}s")`
- **Routing:** `logger.info("Router | {source} -> {destination} | {reason}")`
- **Errors:** `logger.error("...", exc_info=True)` for exceptions, `logger.warning("...")` for recoverable issues

Example log output:
```
14:32:10 | INFO     | graph.builder                  | Graph build complete | nodes=12
14:32:15 | INFO     | agents.planner                 | Node | planner | query=I want mean-reversion strategies on EUR/USD...
14:32:18 | INFO     | agents.planner                 | Node | planner | done | theme=mean-reversion pairs=['EURUSD'] sources=['tavily', 'arxiv', 'fx_data', 'fred_data', 'cot_data'] | 3.42s
14:32:18 | INFO     | graph.builder                  | Router | Gate1 -> prepare_pipeline_data
```
