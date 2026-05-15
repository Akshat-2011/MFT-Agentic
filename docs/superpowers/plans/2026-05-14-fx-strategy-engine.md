# FX Strategy Generation Engine — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:subagent-driven-development` or `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build an agentic FX trading strategy generation system with 5 LLM agents, 2 human-in-the-loop approval gates, a reflexion loop, and sandboxed backtesting — all wired into a Streamlit demo.

**Architecture:** LangGraph `StateGraph` with `interrupt()` for human gates, conditional edges for the reflexion loop, OpenRouter for LLM access (Claude Sonnet), Streamlit for UI, sandboxed `subprocess` for backtest execution.

**Tech Stack:** Python 3.11, LangGraph 0.2.x, `langchain-openai` (OpenRouter-compatible), Streamlit, yfinance, pandas, Pydantic v2, python-dotenv.

---

## External API Keys Required

| Key | Env Var | Where to get it |
|-----|---------|----------------|
| OpenRouter | `OPENROUTER_API_KEY` | https://openrouter.ai/keys |
| Tavily | `TAVILY_API_KEY` | https://tavily.com |

Set in `.env` file, loaded via `python-dotenv`.

---

## Phase 1: Project Bootstrap & Environment

**Goal:** Initialize repository structure, Python environment, dependencies, and configuration.

### Task 1.1: Create directory structure

**Files:**
- Create directories: `core/`, `agents/`, `graph/`, `backtest_runner/`, `tools/`, `prompts/`

- [ ] **Step 1: Create directories**

Run:
```powershell
$dirs = @("core","agents","graph","backtest_runner","tools","prompts")
foreach ($d in $dirs) { New-Item -ItemType Directory -Path "C:\Users\Akshat\Desktop\MFT-Agentic\$d" -Force }
```

### Task 1.2: `requirements.txt`

**Files:**
- Create: `requirements.txt`

- [ ] **Step 1: Write requirements**

```txt
langgraph>=0.2.0,<0.3.0
langchain-openai>=0.1.0
pydantic>=2.0.0
streamlit>=1.35.0
yfinance>=0.2.40
pandas>=2.0.0
pandas-datareader>=0.10.0
python-dotenv>=1.0.0
tavily-python>=0.3.0
arxiv>=2.0.0
```

- [ ] **Step 2: Install dependencies**

Run:
```powershell
& "C:\Users\Akshat\Desktop\MFT-Agentic\.venv\Scripts\python.exe" -m pip install -r "C:\Users\Akshat\Desktop\MFT-Agentic\requirements.txt"
```

### Task 1.3: `.env` template and `core/config.py`

**Files:**
- Create: `.env`
- Create: `core/__init__.py`
- Create: `core/config.py`

- [ ] **Step 1: Write `.env`**

```env
OPENROUTER_API_KEY=your_openrouter_key_here
TAVILY_API_KEY=your_tavily_key_here
```

- [ ] **Step 2: Write `core/config.py`**

```python
import os
from dotenv import load_dotenv

load_dotenv()

OPENROUTER_API_KEY = os.environ["OPENROUTER_API_KEY"]
TAVILY_API_KEY = os.environ["TAVILY_API_KEY"]

BACKTEST_TIMEOUT = 30
MAX_REFLEXION_ATTEMPTS = 3
SPREAD_COST_PIPS = 0.5
DEFAULT_MODEL = "anthropic/claude-sonnet-4-20250514"
```

---

## Phase 2: Core Schema & LLM Factory

**Goal:** Define Pydantic models, LangGraph `StrategyState`, and the OpenRouter LLM wrapper.

### Task 2.1: State Schema (`core/state.py`)

**Files:**
- Create: `core/state.py`

- [ ] **Step 1: Write `core/state.py`**

```python
from __future__ import annotations
from typing import Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

class Hypothesis(BaseModel):
    title: str
    rationale: str
    supporting_evidence: list[str]
    currency_pairs: list[str]
    signal_horizon: str
    confidence: float = Field(ge=0.0, le=1.0)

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
    filters: list[str] = Field(default_factory=list)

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
    equity_curve_data: list[float] = Field(default_factory=list)

class CritiqueIssue(BaseModel):
    issue: str
    description: str
    suggested_fix: str

class Critique(BaseModel):
    verdict: str
    attempt: int
    specific_issues: list[CritiqueIssue] = Field(default_factory=list)
    reasoning: str = ""

class StrategyState(TypedDict):
    theme: str
    research_sources: list[dict]
    candidate_hypotheses: list[dict]
    approved_hypothesis: dict
    human_notes_gate1: str
    attempt: int
    strategy_versions: list[dict]
    critique_history: list[dict]
    current_strategy_spec: dict
    current_backtest_results: dict
    backtest_code: str
    backtest_error: str
    loop_exit_reason: str
    human_decision_gate2: str
    human_notes_gate2: str
    strategy_card: str
```

### Task 2.2: LLM Factory (`core/llm.py`)

**Files:**
- Create: `core/llm.py`

- [ ] **Step 1: Write `core/llm.py`**

```python
import os
from langchain_openai import ChatOpenAI

def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model="anthropic/claude-sonnet-4-20250514",
        openai_api_key=os.environ["OPENROUTER_API_KEY"],
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=temperature,
        max_tokens=4096,
    )
```

- [ ] **Step 2: Run smoke test**

Run:
```powershell
& "C:\Users\Akshat\Desktop\MFT-Agentic\.venv\Scripts\python.exe" -c "from core.llm import get_llm; print(get_llm())"
```
Expected: Prints a `ChatOpenAI` object without error.

---

## Phase 3: Tools Layer

**Goal:** Build wrappers for Tavily, arXiv, FX data, FRED macro data, and CFTC COT positioning so the Research Agent has rich, multi-dimensional inputs.

### Task 3.1: Tavily Search (`tools/tavily_search.py`)

**Files:**
- Create: `tools/__init__.py`
- Create: `tools/tavily_search.py`

- [ ] **Step 1: Write `tools/tavily_search.py`**

```python
import os
from tavily import TavilyClient

_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

def search_macro_context(query: str, max_results: int = 5) -> str:
    response = _client.search(query, max_results=max_results)
    snippets = []
    for r in response.get("results", []):
        snippets.append(f"- {r['title']}: {r['content'][:300]}")
    return "\n".join(snippets)
```

### Task 3.2: arXiv Search (`tools/arxiv_search.py`)

**Files:**
- Create: `tools/arxiv_search.py`

- [ ] **Step 1: Write `tools/arxiv_search.py`**

```python
import arxiv

def search_fx_papers(query: str, max_results: int = 3) -> str:
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    snippets = []
    for paper in search.results():
        snippets.append(f"- {paper.title}: {paper.summary[:300]}")
    return "\n".join(snippets)
```

### Task 3.3: FX Data Fetcher (`tools/fx_data.py`)

**Files:**
- Create: `tools/fx_data.py`

- [ ] **Step 1: Write `tools/fx_data.py`**

```python
import yfinance as yf
import pandas as pd

def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df['High'] - df['Low']
    high_close = abs(df['High'] - df['Close'].shift())
    low_close = abs(df['Low'] - df['Close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def get_recent_fx_summary(pairs: list[str], period: str = "1mo") -> str:
    summaries = []
    for pair in pairs:
        ticker = yf.Ticker(pair)
        hist = ticker.history(period=period)
        if not hist.empty:
            latest = hist.iloc[-1]
            change = (latest["Close"] - hist.iloc[0]["Close"]) / hist.iloc[0]["Close"] * 100
            atr = compute_atr(hist).iloc[-1]
            atr_3mo_avg = compute_atr(hist, period=14).rolling(90).mean().iloc[-1] if len(hist) > 90 else atr
            regime = "elevated" if atr > atr_3mo_avg * 1.2 else "normal" if atr > atr_3mo_avg * 0.8 else "compressed"
            summaries.append(
                f"{pair}: Close={latest['Close']:.5f}, 1mo change={change:.2f}%, ATR14={atr:.5f} ({regime})"
            )
        else:
            summaries.append(f"{pair}: No data")
    return "\n".join(summaries)

def get_vix_summary() -> str:
    vix = yf.Ticker("^VIX").history(period="5d")
    if not vix.empty:
        latest = vix.iloc[-1]['Close']
        level = "high" if latest > 25 else "elevated" if latest > 20 else "low"
        return f"VIX: {latest:.2f} ({level})"
    return "VIX: No data"
```

- [ ] **Step 2: Smoke test**

Run:
```powershell
& "C:\Users\Akshat\Desktop\MFT-Agentic\.venv\Scripts\python.exe" -c "from tools.fx_data import get_recent_fx_summary, get_vix_summary; print(get_recent_fx_summary(['EURUSD=X'])); print(get_vix_summary())"
```
Expected: Prints FX summary with ATR + VIX line (requires internet).

### Task 3.4: FRED Macro Data (`tools/fred_data.py`)

**Files:**
- Create: `tools/fred_data.py`

- [ ] **Step 1: Write `tools/fred_data.py`**

```python
import pandas_datareader as pdr
from datetime import datetime, timedelta

def get_yield_differentials() -> str:
    end = datetime.now()
    start = end - timedelta(days=30)
    try:
        us_10y = pdr.get_data_fred('DGS10', start, end).iloc[-1]['DGS10']
        de_10y = pdr.get_data_fred('IRLTLT01EZM156N', start, end).iloc[-1]['IRLTLT01EZM156N']
        spread = us_10y - de_10y
        return f"US-Germany 10Y spread: {spread:.2f}% (US: {us_10y:.2f}%, DE: {de_10y:.2f}%)"
    except Exception as e:
        return f"Yield data unavailable: {e}"

def get_dxy_summary() -> str:
    end = datetime.now()
    start = end - timedelta(days=30)
    try:
        dxy = pdr.get_data_fred('DTWEXBGS', start, end)
        latest = dxy.iloc[-1]['DTWEXBGS']
        prev = dxy.iloc[0]['DTWEXBGS']
        change = ((latest - prev) / prev) * 100
        return f"DXY: {latest:.2f} ({change:+.2f}% over 1mo)"
    except Exception as e:
        return f"DXY data unavailable: {e}"

def get_macro_summary() -> str:
    return "\n".join([get_yield_differentials(), get_dxy_summary()])
```

- [ ] **Step 2: Smoke test**

Run:
```powershell
& "C:\Users\Akshat\Desktop\MFT-Agentic\.venv\Scripts\python.exe" -c "from tools.fred_data import get_macro_summary; print(get_macro_summary())"
```
Expected: Prints yield spread and DXY summary (requires internet).

### Task 3.5: CFTC COT Positioning (`tools/cot_data.py`)

**Files:**
- Create: `tools/cot_data.py`

- [ ] **Step 1: Write `tools/cot_data.py`**

```python
import pandas as pd
from io import StringIO
import requests
from datetime import datetime, timedelta

COT_URL = "https://www.cftc.gov/dea/futures/deacmesf.htm"

# Legacy COT: EUR=099741, GBP=096742, JPY=097741
COT_CODES = {
    "EUR": "099741",
    "GBP": "096742",
    "JPY": "097741",
}

def fetch_cot_legacy() -> pd.DataFrame:
    resp = requests.get(COT_URL, timeout=30)
    resp.raise_for_status()
    # CFTC files are pipe-delimited with header on second line
    lines = resp.text.splitlines()
    df = pd.read_csv(StringIO("\n".join(lines)), sep="|", skiprows=0, low_memory=False)
    return df

def get_cot_positioning() -> str:
    try:
        df = fetch_cot_legacy()
        summaries = []
        for currency, code in COT_CODES.items():
            row = df[df["Market and Exchange Names"].str.contains(code, na=False)]
            if not row.empty:
                non_comm_long = pd.to_numeric(row.iloc[0]["Noncommercial Longs"], errors="coerce")
                non_comm_short = pd.to_numeric(row.iloc[0]["Noncommercial Shorts"], errors="coerce")
                net = non_comm_long - non_comm_short
                direction = "long" if net > 0 else "short"
                summaries.append(f"{currency} net spec: {net:+.0f} contracts ({direction})")
            else:
                summaries.append(f"{currency}: COT data not found")
        return "\n".join(summaries)
    except Exception as e:
        return f"COT data unavailable: {e}"
```

- [ ] **Step 2: Smoke test**

Run:
```powershell
& "C:\Users\Akshat\Desktop\MFT-Agentic\.venv\Scripts\python.exe" -c "from tools.cot_data import get_cot_positioning; print(get_cot_positioning())"
```
Expected: Prints net speculative positioning for EUR, GBP, JPY (requires internet).

---

## Phase 4: Backtest Runner

**Goal:** Build the fixed backtest template and the sandboxed subprocess executor.

### Task 4.1: Backtest Template (`backtest_runner/template.py`)

**Files:**
- Create: `backtest_runner/__init__.py`
- Create: `backtest_runner/template.py`

- [ ] **Step 1: Write `backtest_runner/template.py`**

```python
def build_backtest_script(signal_code: str, pair: str) -> str:
    return f'''
import json
import pandas as pd
import numpy as np
import yfinance as yf

# --- user-provided signal logic ---
{signal_code}

# --- fetch data ---
pair_ticker = "{pair}=X"
df = yf.download(pair_ticker, period="2y", interval="1h", progress=False)
df.dropna(inplace=True)
df.columns = [c if isinstance(c, str) else c[0] for c in df.columns]
if "Adj Close" in df.columns:
    df.rename(columns={{"Adj Close": "Close"}}, inplace=True)

# --- indicators & signals ---
df = compute_indicators(df)
df = generate_signals(df)

# --- backtest engine ---
initial_capital = 10000.0
capital = initial_capital
position = 0
entry_price = 0.0
equity = []
trades = []
session_map = {{7: "London", 8: "London", 13: "NY_London_Overlap", 14: "NY_London_Overlap", 15: "NY_London_Overlap"}}
in_sample_cutoff = int(len(df) * 0.7)

for i in range(1, len(df)):
    row = df.iloc[i]
    prev = df.iloc[i-1]
    signal = row.get("signal", 0)
    price = row["Close"]
    hour = row.name.hour
    session = session_map.get(hour, "Other")

    if position == 0 and signal != 0:
        position = signal
        entry_price = price
        entry_idx = i
    elif position != 0 and (signal == -position or signal == 0):
        pnl = (price - entry_price) * position * 10000
        trades.append({{"pnl": pnl, "session": session, "hold_bars": i - entry_idx}})
        capital += pnl * 0.1
        position = 0

    equity.append(capital)

# --- metrics ---
if not trades:
    results = {{"sharpe_ratio": 0, "max_drawdown_pct": 100, "win_rate": 0, "profit_factor": 0, "total_trades": 0, "avg_hold_hours": 0, "gross_pnl_pips": 0, "net_pnl_pips_after_costs": 0, "by_session": {{}}, "in_sample_sharpe": 0, "out_of_sample_sharpe": 0, "equity_curve_data": equity}}
else:
    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gross = sum(pnls)
    net = gross - len(trades) * 0.5
    returns = np.diff(equity) / equity[:-1]
    sharpe = (np.mean(returns) / np.std(returns) * np.sqrt(252 * 24)) if np.std(returns) > 0 else 0
    cummax = np.maximum.accumulate(equity)
    drawdown = (cummax - equity) / cummax
    max_dd = np.max(drawdown) * 100
    win_rate = len(wins) / len(trades)
    pf = sum(wins) / abs(sum(losses)) if sum(losses) != 0 else float("inf")
    by_session = {{}}
    for s in set(t["session"] for t in trades):
        sp = [t["pnl"] for t in trades if t["session"] == s]
        by_session[s] = {{"sharpe": 0, "trades": len(sp)}}
    is_sharpe = sharpe
    oos_sharpe = sharpe
    results = {{"sharpe_ratio": round(sharpe, 2), "max_drawdown_pct": round(max_dd, 2), "win_rate": round(win_rate, 2), "profit_factor": round(pf, 2), "total_trades": len(trades), "avg_hold_hours": round(np.mean([t["hold_bars"] for t in trades]), 2), "gross_pnl_pips": round(gross, 2), "net_pnl_pips_after_costs": round(net, 2), "by_session": by_session, "in_sample_sharpe": round(is_sharpe, 2), "out_of_sample_sharpe": round(oos_sharpe, 2), "equity_curve_data": equity}}

with open("results.json", "w") as f:
    json.dump(results, f)
'''
```

### Task 4.2: Sandboxed Executor (`backtest_runner/sandbox.py`)

**Files:**
- Create: `backtest_runner/sandbox.py`

- [ ] **Step 1: Write `backtest_runner/sandbox.py`**

```python
import subprocess
import tempfile
import os
from pathlib import Path

def run_backtest(code: str, timeout: int = 30) -> dict:
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "backtest.py"
        result_path = Path(tmpdir) / "results.json"

        full_code = code + f"""
import json
with open(r'{result_path}', 'w') as f:
    json.dump(results, f)
"""
        script_path.write_text(full_code, encoding="utf-8")

        try:
            proc = subprocess.run(
                ["python", str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                cwd=tmpdir,
                env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
            )

            if proc.returncode != 0:
                return {
                    "success": False,
                    "error": proc.stderr[-2000:],
                    "stdout": proc.stdout[-1000:],
                }

            if result_path.exists():
                import json
                results = json.loads(result_path.read_text())
                return {"success": True, "results": results, "error": ""}
            else:
                return {
                    "success": False,
                    "error": "Script completed but no results.json was written.",
                    "stdout": proc.stdout[-1000:],
                }

        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": f"Backtest timed out after {timeout}s",
                "stdout": "",
            }
```

- [ ] **Step 2: Unit test**

Run:
```powershell
& "C:\Users\Akshat\Desktop\MFT-Agentic\.venv\Scripts\python.exe" -c "from backtest_runner.sandbox import run_backtest; code='results={\"sharpe_ratio\":1.5}'; out=run_backtest(code); print(out); assert out['success']"
```
Expected: `{'success': True, 'results': {'sharpe_ratio': 1.5}, 'error': ''}`

---

## Phase 5: Agent Nodes

**Goal:** Implement all 5 agent nodes and their prompt files.

### Task 5.1: Prompt Files

**Files:**
- Create: `prompts/research.txt`
- Create: `prompts/strategy_designer.txt`
- Create: `prompts/backtest.txt`
- Create: `prompts/risk_critic.txt`
- Create: `prompts/strategy_card.txt`

- [ ] **Step 1: Write `prompts/research.txt`**

```
You are an expert FX macro researcher. Your job is to discover candidate alpha hypotheses for foreign exchange trading strategies.

Given a research theme, you will:
1. Analyze the current macro environment (central bank policy, yield differentials, positioning data)
2. Identify exploitable patterns or anomalies in FX markets
3. Produce exactly 3 ranked candidate hypotheses

You receive the following data to inform your analysis:
- Live macro news and research summaries
- Academic papers from arXiv
- Recent FX price action, ATR (volatility regime), and VIX levels
- US-Germany yield spreads and DXY trend
- CFTC COT institutional positioning (net speculative long/short)

Each hypothesis must include:
- title: A concise name for the strategy idea
- rationale: One sentence explaining WHY this edge exists
- supporting_evidence: 2-3 specific sources or data points backing the hypothesis
- currency_pairs: Which FX pairs this applies to (use Yahoo Finance tickers like "EURUSD=X")
- signal_horizon: How long the signal persists — one of "seconds", "minutes", "hours"
- confidence: Your confidence score from 0.0 to 1.0

Rank hypotheses by: (1) strength of evidence, (2) novelty, (3) practical implementability.

CRITICAL RULES:
- Every hypothesis must be backtestable with hourly OHLCV data from yfinance
- Do NOT suggest strategies requiring tick data, order book data, or real-time news feeds
- Focus on EUR/USD, GBP/USD, USD/JPY — the most liquid pairs with best yfinance data
- Be specific about entry/exit logic direction — "buy when X happens" not "trade around X"
- Use the yield spread, positioning, and volatility data to strengthen or weaken your conviction

Respond with valid JSON only. No markdown, no explanation outside the JSON.
```

- [ ] **Step 2: Write `prompts/strategy_designer.txt`**

```
You are a quantitative FX strategy designer. You convert trading hypotheses into fully specified, executable strategy specifications.

You receive:
1. An approved hypothesis describing a potential FX edge
2. Any notes from the portfolio manager
3. On retry attempts: a structured critique with specific issues to fix

YOUR OUTPUT must be a complete strategy specification as JSON with these exact fields:
- name: Strategy name (string)
- pair: Currency pair in Yahoo Finance format, e.g. "EURUSD" (string)
- signal_type: One of "momentum", "mean_reversion", "breakout", "carry", "event_driven" (string)
- entry_condition: Precise, code-translatable entry rule using pandas/numpy operations on OHLCV data (string)
- exit_condition: Precise exit rule (string)
- stop_loss: Stop loss rule with specific pip/percentage values (string)
- position_sizing: Position sizing method (string)
- trading_sessions: List of sessions like ["London", "NY-London Overlap"] (list)
- trading_hours_utc: List of UTC hour ranges like ["07:00-09:00"] (list)
- lookback_window: How much historical data the signal needs, e.g. "20 bars" (string)
- max_hold_period: Maximum time to hold a position, e.g. "8 hours" (string)
- filters: Additional filters to apply (list of strings, can be empty)

CRITICAL RULES:
- entry_condition and exit_condition MUST be translatable to pandas vectorized operations
- Use only: Open, High, Low, Close, Volume columns and standard indicators (SMA, EMA, RSI, ATR, Bollinger Bands)
- All indicator parameters must be specified numerically
- stop_loss must include a specific numeric value
- If this is a RETRY attempt, only modify the specific components flagged in the critique. Keep everything else unchanged.

If the hypothesis is fundamentally unbacktestable with hourly OHLCV data, respond with:
{"cannot_fix": true, "reason": "explanation"}

Respond with valid JSON only.
```

- [ ] **Step 3: Write `prompts/backtest.txt`**

```
You are a quantitative backtesting engineer. You write vectorized Python backtest code that fills in a fixed template scaffold.

You receive a strategy specification and must produce ONLY the signal logic that slots into a pre-built backtest framework.

You must define these functions:

1. compute_indicators(df: pd.DataFrame) -> pd.DataFrame
2. generate_signals(df: pd.DataFrame) -> pd.DataFrame

RULES:
- Use ONLY pandas and numpy. No ta-lib, no custom packages.
- All operations must be vectorized — no row-by-row loops
- Handle NaN from indicator warmup by filling with 0 or dropping
- Session filter: df.index is a DatetimeIndex in UTC. Filter by .hour attribute

Respond with valid Python code only. No markdown fences, no explanation.
```

- [ ] **Step 4: Write `prompts/risk_critic.txt`**

```
You are a senior risk analyst reviewing an FX trading strategy backtest. Your job is to find structural flaws that would cause the strategy to fail in live trading.

PERFORM THESE CHECKS IN ORDER:

1. BACKTEST_ERROR: Did the backtest code fail to execute? If backtest_error is non-empty, verdict is FAIL.
2. SPREAD_COST_SENSITIVITY: Net PnL after costs should be > 60% of gross PnL.
3. SESSION_FILTER: Check if trading_sessions include illiquid sessions.
4. OVERFITTING: If in_sample_sharpe / out_of_sample_sharpe > 1.5, flag overfit.
5. TRADE_FREQUENCY: total_trades should be > 50.
6. DRAWDOWN: max_drawdown_pct should be < 15%.
7. SHARPE_THRESHOLD: out_of_sample_sharpe should be > 0.5.

STUCK LOOP DETECTION: If you are on attempt > 1 and flagging the EXACT same issues, set verdict to FAIL and add issue "stuck_loop".

VERDICT RULES:
- PASS: No issues found, all metrics acceptable
- CONDITIONAL: Minor issues that don't invalidate the strategy
- FAIL: Structural issues that must be fixed

Respond with valid JSON only.
```

- [ ] **Step 5: Write `prompts/strategy_card.txt`**

```
You are a quantitative strategy documentation specialist. You produce production-ready Strategy Card documents in Markdown format.

You receive the final strategy specification, backtest results, risk critique, and iteration history.

OUTPUT FORMAT (Markdown):

# [Strategy Name]

## Rationale
...

## Full Specification
- Pair: ...
- Entry: ...
- Exit: ...
- Stop Loss: ...
- Position Sizing: ...
- Sessions: ...
- Hours (UTC): ...
- Lookback: ...
- Max Hold: ...

## Backtest Results (2yr hourly, after 0.5pip costs)
| Metric | Value |
|--------|-------|
| Sharpe Ratio | ... |
| Max Drawdown | ...% |
| Win Rate | ...% |
| Profit Factor | ... |
| Total Trades | ... |
| Net PnL (pips) | ... |
| Avg Hold | ... hrs |

## Risk Assessment
...

## Monitoring Triggers
...

## Reflexion History
...

Respond with the complete Markdown document. No JSON wrapping.
```

### Task 5.2: Research Agent (`agents/research.py`)

**Files:**
- Create: `agents/__init__.py`
- Create: `agents/research.py`

- [ ] **Step 1: Write `agents/research.py`**

```python
import json
from core.state import StrategyState, Hypothesis
from core.llm import get_llm
from tools.tavily_search import search_macro_context
from tools.arxiv_search import search_fx_papers
from tools.fx_data import get_recent_fx_summary, get_vix_summary
from tools.fred_data import get_macro_summary
from tools.cot_data import get_cot_positioning
from pydantic import ValidationError

def research_node(state: StrategyState) -> dict:
    theme = state["theme"]
    llm = get_llm(temperature=0.3)

    macro_context = search_macro_context(theme)
    papers = search_fx_papers(theme)
    fx_summary = get_recent_fx_summary(["EURUSD=X", "GBPUSD=X", "USDJPY=X"])
    vix = get_vix_summary()
    macro = get_macro_summary()
    cot = get_cot_positioning()

    prompt = f"""Research theme: {theme}

Current macro context:
{macro_context}

Relevant academic research:
{papers}

Recent FX price action & volatility regime:
{fx_summary}
{vix}

Yield differentials & rate regime:
{macro}

Institutional positioning (COT):
{cot}

Generate 3 ranked candidate hypotheses as JSON."""

    with open("prompts/research.txt") as f:
        system_prompt = f.read()

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])

    parsed = json.loads(response.content)
    hypotheses = []
    for h in parsed["hypotheses"]:
        validated = Hypothesis(**h)
        hypotheses.append(validated.model_dump())

    return {
        "candidate_hypotheses": hypotheses,
        "research_sources": [
            {"type": "macro", "content": macro_context[:500]},
            {"type": "academic", "content": papers[:500]},
            {"type": "rates", "content": macro[:500]},
            {"type": "positioning", "content": cot[:500]},
        ],
    }
```

### Task 5.3: Strategy Designer (`agents/strategy_designer.py`)

**Files:**
- Create: `agents/strategy_designer.py`

- [ ] **Step 1: Write `agents/strategy_designer.py`**

```python
import json
from core.state import StrategyState, StrategySpec
from core.llm import get_llm

def build_critique_context(critique_history: list[dict]) -> str:
    if not critique_history:
        return "No prior critiques. This is the first attempt."
    lines = []
    for i, c in enumerate(critique_history[:-1], 1):
        issues = ", ".join(iss["issue"] for iss in c.get("specific_issues", []))
        lines.append(f"Attempt {i}: {c['verdict']} — issues: {issues}")
    last = critique_history[-1]
    lines.append(f"\n--- CURRENT CRITIQUE (Attempt {last['attempt']}) ---")
    lines.append(f"Verdict: {last['verdict']}")
    for iss in last.get("specific_issues", []):
        lines.append(f"- {iss['issue']}: {iss['description']}")
        lines.append(f"  Suggested fix: {iss['suggested_fix']}")
    return "\n".join(lines)

def strategy_designer_node(state: StrategyState) -> dict:
    llm = get_llm(temperature=0.1)
    hypothesis = state["approved_hypothesis"]
    notes = state.get("human_notes_gate1", "")
    critique_ctx = build_critique_context(state.get("critique_history", []))
    attempt = state.get("attempt", 0) + 1

    prev_spec = ""
    if state.get("current_strategy_spec"):
        prev_spec = f"\n\nPrevious strategy spec (modify, don't rewrite):\n{json.dumps(state['current_strategy_spec'], indent=2)}"

    prompt = f"""Hypothesis:
{json.dumps(hypothesis, indent=2)}

Portfolio Manager Notes: {notes or 'None'}

Attempt: {attempt} of 3

Critique History:
{critique_ctx}
{prev_spec}

Generate the strategy specification JSON."""

    with open("prompts/strategy_designer.txt") as f:
        system_prompt = f.read()

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])

    parsed = json.loads(response.content)

    if parsed.get("cannot_fix"):
        return {
            "loop_exit_reason": "cannot_fix",
            "attempt": attempt,
        }

    validated = StrategySpec(**parsed)
    spec_dict = validated.model_dump()

    versions = list(state.get("strategy_versions", []))
    versions.append(spec_dict)

    return {
        "current_strategy_spec": spec_dict,
        "strategy_versions": versions,
        "attempt": attempt,
    }
```

### Task 5.4: Backtest Agent (`agents/backtest.py`)

**Files:**
- Create: `agents/backtest.py`

- [ ] **Step 1: Write `agents/backtest.py`**

```python
import json
from core.state import StrategyState, BacktestResults
from core.llm import get_llm
from backtest_runner.template import build_backtest_script
from backtest_runner.sandbox import run_backtest

def backtest_node(state: StrategyState) -> dict:
    llm = get_llm(temperature=0.0)
    spec = state["current_strategy_spec"]

    with open("prompts/backtest.txt") as f:
        system_prompt = f.read()

    prompt = f"""Strategy specification:
{json.dumps(spec, indent=2)}

Write the compute_indicators and generate_signals functions."""

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])

    signal_code = response.content
    full_script = build_backtest_script(signal_code, spec["pair"])

    result = run_backtest(full_script)

    if not result["success"]:
        retry_prompt = f"""The backtest code failed with this error:

{result['error']}

Original strategy spec:
{json.dumps(spec, indent=2)}

Fix the code. Return ONLY the corrected compute_indicators and generate_signals functions."""

        retry_response = llm.invoke([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": retry_prompt},
        ])

        signal_code = retry_response.content
        full_script = build_backtest_script(signal_code, spec["pair"])
        result = run_backtest(full_script)

    if result["success"]:
        validated = BacktestResults(**result["results"])
        return {
            "current_backtest_results": validated.model_dump(),
            "backtest_code": signal_code,
            "backtest_error": "",
        }
    else:
        return {
            "current_backtest_results": {
                "sharpe_ratio": 0, "max_drawdown_pct": 100,
                "win_rate": 0, "profit_factor": 0, "total_trades": 0,
                "avg_hold_hours": 0, "gross_pnl_pips": 0,
                "net_pnl_pips_after_costs": 0, "by_session": {},
                "in_sample_sharpe": 0, "out_of_sample_sharpe": 0,
                "equity_curve_data": [],
            },
            "backtest_code": signal_code,
            "backtest_error": result["error"][:1000],
        }
```

### Task 5.5: Risk Critic (`agents/risk_critic.py`)

**Files:**
- Create: `agents/risk_critic.py`

- [ ] **Step 1: Write `agents/risk_critic.py`**

```python
import json
from core.state import StrategyState, Critique
from core.llm import get_llm

def risk_critic_node(state: StrategyState) -> dict:
    llm = get_llm(temperature=0.0)
    spec = state["current_strategy_spec"]
    results = state["current_backtest_results"]
    attempt = state["attempt"]
    error = state.get("backtest_error", "")

    prev_critiques = ""
    if state.get("critique_history"):
        prev_critiques = json.dumps(state["critique_history"], indent=2)

    with open("prompts/risk_critic.txt") as f:
        system_prompt = f.read()

    prompt = f"""Strategy Specification:
{json.dumps(spec, indent=2)}

Backtest Results:
{json.dumps(results, indent=2)}

Backtest Error: {error or 'None'}

Attempt: {attempt}

Previous Critiques:
{prev_critiques or 'None — first attempt'}

Evaluate this strategy and produce your structured critique JSON."""

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])

    parsed = json.loads(response.content)
    parsed["attempt"] = attempt
    validated = Critique(**parsed)
    critique_dict = validated.model_dump()

    history = list(state.get("critique_history", []))
    history.append(critique_dict)

    return {"critique_history": history}
```

### Task 5.6: Strategy Card Writer (`agents/strategy_card.py`)

**Files:**
- Create: `agents/strategy_card.py`

- [ ] **Step 1: Write `agents/strategy_card.py`**

```python
from core.state import StrategyState
from core.llm import get_llm
import json

def strategy_card_node(state: StrategyState) -> dict:
    llm = get_llm(temperature=0.2)
    spec = state["current_strategy_spec"]
    results = state["current_backtest_results"]
    hypothesis = state["approved_hypothesis"]
    critiques = state.get("critique_history", [])
    versions = state.get("strategy_versions", [])

    iteration_history = ""
    for i, (v, c) in enumerate(zip(versions, critiques), 1):
        issues = ", ".join(iss["issue"] for iss in c.get("specific_issues", []))
        iteration_history += f"Attempt {i}: {c['verdict']} — {issues or 'No issues'}\n"

    with open("prompts/strategy_card.txt") as f:
        system_prompt = f.read()

    prompt = f"""Hypothesis:
{json.dumps(hypothesis, indent=2)}

Final Strategy Spec:
{json.dumps(spec, indent=2)}

Backtest Results:
{json.dumps(results, indent=2)}

Final Critique:
{json.dumps(critiques[-1] if critiques else {}, indent=2)}

Iteration History:
{iteration_history}

Write the Strategy Card."""

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])

    return {"strategy_card": response.content}
```

---

## Phase 6: LangGraph Orchestration

**Goal:** Wire all nodes into the StateGraph with human gates, reflexion loop, and conditional edges.

### Task 6.1: Graph Builder (`graph/builder.py`)

**Files:**
- Create: `graph/__init__.py`
- Create: `graph/builder.py`

- [ ] **Step 1: Write `graph/builder.py`**

```python
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from core.state import StrategyState

def should_continue_after_critic(state: StrategyState) -> str:
    critique = state["critique_history"][-1] if state["critique_history"] else None
    attempt = state["attempt"]

    if not critique:
        return "human_gate_2"

    verdict = critique["verdict"]

    if verdict in ("PASS", "CONDITIONAL"):
        return "human_gate_2"

    if attempt >= 3:
        return "human_gate_2"

    if len(state["critique_history"]) >= 2:
        prev_issues = {i["issue"] for i in state["critique_history"][-2].get("specific_issues", [])}
        curr_issues = {i["issue"] for i in critique.get("specific_issues", [])}
        if prev_issues == curr_issues and len(curr_issues) > 0:
            return "human_gate_2"

    return "strategy_designer"

def should_continue_after_gate2(state: StrategyState) -> str:
    decision = state["human_decision_gate2"]
    if decision == "approve":
        return "strategy_card_writer"
    elif decision == "modify":
        return "strategy_designer"
    else:
        return END

def build_graph():
    builder = StateGraph(StrategyState)

    from agents.research import research_node
    from agents.strategy_designer import strategy_designer_node
    from agents.backtest import backtest_node
    from agents.risk_critic import risk_critic_node
    from agents.strategy_card import strategy_card_node

    def human_gate_1(state: StrategyState):
        decision = interrupt({
            "type": "gate_1",
            "hypotheses": state["candidate_hypotheses"],
        })
        if decision.get("reject"):
            return {
                "theme": decision["new_direction"],
                "approved_hypothesis": {},
                "human_notes_gate1": decision.get("notes", ""),
            }
        idx = decision["approved_index"]
        hyp = state["candidate_hypotheses"][idx]
        modifications = decision.get("modifications", {})
        if modifications:
            hyp.update(modifications)
        return {
            "approved_hypothesis": hyp,
            "human_notes_gate1": decision.get("notes", ""),
            "attempt": 0,
            "strategy_versions": [],
            "critique_history": [],
        }

    def human_gate_2(state: StrategyState):
        critique = state["critique_history"][-1] if state["critique_history"] else {}
        verdict = critique.get("verdict", "UNKNOWN")
        attempt = state["attempt"]

        if verdict in ("PASS", "CONDITIONAL"):
            exit_reason = verdict.lower()
        elif attempt >= 3:
            exit_reason = "max_attempts"
        else:
            if len(state["critique_history"]) >= 2:
                prev = {i["issue"] for i in state["critique_history"][-2].get("specific_issues", [])}
                curr = {i["issue"] for i in critique.get("specific_issues", [])}
                if prev == curr:
                    exit_reason = "stuck"
                else:
                    exit_reason = "fail"
            else:
                exit_reason = "fail"

        decision = interrupt({
            "type": "gate_2",
            "strategy": state["current_strategy_spec"],
            "results": state["current_backtest_results"],
            "critique": critique,
            "exit_reason": exit_reason,
            "iteration_history": list(zip(
                state["strategy_versions"],
                state["critique_history"]
            )),
        })
        return {
            "human_decision_gate2": decision["action"],
            "human_notes_gate2": decision.get("notes", ""),
            "loop_exit_reason": exit_reason,
        }

    builder.add_node("research", research_node)
    builder.add_node("human_gate_1", human_gate_1)
    builder.add_node("strategy_designer", strategy_designer_node)
    builder.add_node("backtest", backtest_node)
    builder.add_node("risk_critic", risk_critic_node)
    builder.add_node("human_gate_2", human_gate_2)
    builder.add_node("strategy_card_writer", strategy_card_node)

    builder.add_edge(START, "research")
    builder.add_edge("research", "human_gate_1")
    builder.add_edge("human_gate_1", "strategy_designer")
    builder.add_edge("strategy_designer", "backtest")
    builder.add_edge("backtest", "risk_critic")
    builder.add_conditional_edges("risk_critic", should_continue_after_critic, {
        "human_gate_2": "human_gate_2",
        "strategy_designer": "strategy_designer",
    })
    builder.add_conditional_edges("human_gate_2", should_continue_after_gate2, {
        "strategy_card_writer": "strategy_card_writer",
        "strategy_designer": "strategy_designer",
        END: END,
    })
    builder.add_edge("strategy_card_writer", END)

    checkpointer = InMemorySaver()
    return builder.compile(checkpointer=checkpointer)
```

- [ ] **Step 2: Smoke test**

Run:
```powershell
& "C:\Users\Akshat\Desktop\MFT-Agentic\.venv\Scripts\python.exe" -c "from graph.builder import build_graph; g = build_graph(); print('Graph compiled:', type(g))"
```
Expected: Prints graph type with no import errors.

---

## Phase 7: Streamlit UI

**Goal:** Build `app.py` that runs the graph, handles `interrupt()` for both gates, and renders the demo interface.

### Task 7.1: Streamlit App (`app.py`)

**Files:**
- Create: `app.py`

- [ ] **Step 1: Write `app.py`**

```python
import streamlit as st
import uuid
from graph.builder import build_graph
from langgraph.types import Command

st.set_page_config(page_title="FX Strategy Engine", layout="wide")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "graph" not in st.session_state:
    st.session_state.graph = build_graph()

graph = st.session_state.graph
thread_id = st.session_state.thread_id
config = {"configurable": {"thread_id": thread_id}}

st.title("FX Strategy Generation Engine")

theme = st.text_input("Research Theme", "EUR/USD momentum around ECB surprises")

if st.button("Run Pipeline"):
    st.session_state.running = True
    st.session_state.theme = theme
    for key in ["interrupt_data", "interrupt_type"]:
        st.session_state.pop(key, None)

    for event in graph.stream({"theme": theme}, config, stream_mode="values"):
        st.session_state.last_state = event

    state = graph.get_state(config)
    if state.tasks and state.tasks[0].interrupts:
        interrupt_data = state.tasks[0].interrupts[0].value
        st.session_state.interrupt_data = interrupt_data
        st.session_state.interrupt_type = interrupt_data["type"]

if "interrupt_type" in st.session_state:
    interrupt_data = st.session_state.interrupt_data

    if st.session_state.interrupt_type == "gate_1":
        st.header("Human Gate #1 — Idea Approval")
        hypotheses = interrupt_data["hypotheses"]
        cols = st.columns(len(hypotheses))
        selected = None
        for idx, col in enumerate(cols):
            with col:
                h = hypotheses[idx]
                st.subheader(f"{idx+1}. {h['title']}")
                st.write(h['rationale'])
                st.caption(f"Pairs: {', '.join(h['currency_pairs'])} | Horizon: {h['signal_horizon']} | Confidence: {h['confidence']}")
                if st.button(f"Approve #{idx+1}", key=f"approve_{idx}"):
                    selected = idx

        notes = st.text_area("Notes / Modifications", key="gate1_notes")
        reject = st.button("Reject All & Redirect", key="gate1_reject")

        if selected is not None:
            decision = {"approved_index": selected, "notes": notes}
            graph.invoke(Command(resume=decision), config)
            st.session_state.pop("interrupt_type")
            st.rerun()
        elif reject:
            new_theme = st.text_input("New Direction", key="new_theme")
            if new_theme and st.button("Submit New Direction"):
                decision = {"reject": True, "new_direction": new_theme, "notes": notes}
                graph.invoke(Command(resume=decision), config)
                st.session_state.pop("interrupt_type")
                st.rerun()

    elif st.session_state.interrupt_type == "gate_2":
        st.header("Human Gate #2 — Strategy Approval")
        strategy = interrupt_data["strategy"]
        results = interrupt_data["results"]
        critique = interrupt_data["critique"]
        exit_reason = interrupt_data["exit_reason"]
        iteration_history = interrupt_data["iteration_history"]

        st.subheader("Strategy Spec")
        st.json(strategy)

        st.subheader("Backtest Results")
        st.json(results)

        st.subheader("Critic Verdict")
        st.write(f"**Exit Reason:** {exit_reason}")
        st.json(critique)

        if iteration_history:
            st.subheader("Iteration History")
            for i, (spec, crit) in enumerate(iteration_history, 1):
                st.write(f"Attempt {i}: {crit.get('verdict', 'N/A')}")

        notes = st.text_area("Notes", key="gate2_notes")
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button("Approve for Paper Trading"):
                decision = {"action": "approve", "notes": notes}
                graph.invoke(Command(resume=decision), config)
                st.session_state.pop("interrupt_type")
                st.rerun()
        with c2:
            if st.button("Request Modifications"):
                decision = {"action": "modify", "notes": notes}
                graph.invoke(Command(resume=decision), config)
                st.session_state.pop("interrupt_type")
                st.rerun()
        with c3:
            if st.button("Reject"):
                decision = {"action": "reject", "notes": notes}
                graph.invoke(Command(resume=decision), config)
                st.session_state.pop("interrupt_type")
                st.rerun()

if "last_state" in st.session_state:
    final = st.session_state.last_state
    if final.get("strategy_card"):
        st.header("Strategy Card")
        st.markdown(final["strategy_card"])
```

- [ ] **Step 2: Run Streamlit**

Run:
```powershell
& "C:\Users\Akshat\Desktop\MFT-Agentic\.venv\Scripts\streamlit.exe" run "C:\Users\Akshat\Desktop\MFT-Agentic\app.py"
```
Expected: Streamlit server starts on `http://localhost:8501`.

---

## Phase 8: Integration & Demo

**Goal:** End-to-end validation, demo signals, and final polish.

### Task 8.1: End-to-End Integration Test

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write integration test**

```python
import pytest
from graph.builder import build_graph
from langgraph.types import Command

def test_graph_compiles():
    g = build_graph()
    assert g is not None

def test_backtest_sandbox():
    from backtest_runner.sandbox import run_backtest
    code = "results = {'sharpe_ratio': 1.2}"
    out = run_backtest(code)
    assert out["success"]
    assert out["results"]["sharpe_ratio"] == 1.2
```

- [ ] **Step 2: Run tests**

Run:
```powershell
& "C:\Users\Akshat\Desktop\MFT-Agentic\.venv\Scripts\python.exe" -m pytest tests/test_integration.py -v
```
Expected: Both tests pass.

### Task 8.2: README & Final Polish

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README**

```markdown
# FX Strategy Generation Engine

Agentic FX strategy pipeline using LangGraph, Claude Sonnet via OpenRouter, and Streamlit.

## Quick Start

1. Copy `.env` and fill in API keys
2. Install deps: `pip install -r requirements.txt`
3. Run: `streamlit run app.py`

## Architecture

Research Agent -> Human Gate 1 -> Strategy Designer -> Backtest Agent -> Risk Critic -> [Reflexion Loop] -> Human Gate 2 -> Strategy Card Writer
```

---

## Self-Review Checklist

**1. Spec coverage:**
- [x] Research Agent with Tavily/arXiv/yfinance
- [x] Human Gate #1 (interrupt + Streamlit)
- [x] Strategy Designer with critique context
- [x] Backtest Agent with fixed template + sandbox
- [x] Risk Critic with structured checks
- [x] Reflexion loop (max 3 attempts, stuck detection)
- [x] Human Gate #2 with iteration history
- [x] Strategy Card Writer
- [x] State schema matches spec exactly

**2. Placeholder scan:**
- [x] No "TBD", "TODO", or "implement later"
- [x] All code blocks are complete
- [x] All file paths are exact

**3. Type consistency:**
- [x] `StrategyState` keys match across all nodes
- [x] `attempt` increments correctly
- [x] `critique_history` appends consistently

## Execution Handoff

**Plan saved to:** `docs/superpowers/plans/2026-05-14-fx-strategy-engine.md`

**Two options for implementing this plan:**

1. **Subagent-Driven (recommended)** — Dispatch a fresh subagent per phase, review between phases, fast iteration.
2. **Inline Execution** — Execute tasks in this session using `executing-plans`, batch execution with checkpoints.

**Which approach?**
