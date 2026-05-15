# FX Strategy Generation Engine — System Specification

**Version:** 1.0  
**Asset Class:** FX (Forex)  
**Frequency:** Medium-Frequency Trading (MFT)  
**Build Target:** 1-Week Demo  
**Orchestration:** LangGraph  
**Model:** Claude Sonnet (all agents)

---

## 1. System Overview

An agentic pipeline that generates, backtests, and refines FX trading strategies with two human-in-the-loop approval gates and an autonomous reflexion loop for self-correction. The system produces a production-ready Strategy Card as its final output.

The human only sees strategies that have already survived multiple rounds of automated critique and self-correction. The PM controls two critical decisions: *which idea is worth testing*, and *whether the result is worth trading*.

---

## 2. Architecture

```
[Research Agent]
      |
      v
[Strategy Designer] <------------------------------------------+
      |                                                         |
      v                                                         |
HUMAN GATE #1                                          [Reflection Agent]
(Idea Approval)                                                 |
      |                                                         |
      v                                                         |
[Backtest Agent]                                               |
      |                                                         |
      v                                                         |
[Risk Critic Agent] --- FAIL (attempt < 3) --------------------+
      |
      +-- PASS or attempt == 3
      |
      v
HUMAN GATE #2
(Strategy Approval)
      |
      v
[Strategy Card Writer]
```

---

## 3. Agents

### 3.1 Research Agent

**Role:** Discovers candidate alpha hypotheses for a given FX theme.

**Inputs:**
- `theme` — plain-English prompt (e.g. *"EUR/USD reaction to ECB rate surprises"*) or open-ended (*"generate FX strategy ideas for current macro regime"*)

**Process:**
- Searches Tavily for current macro context (yield differentials, central bank stance, FX positioning)
- Queries arXiv/SSRN for academic backing on the theme
- Pulls COT (Commitment of Traders) positioning data from CFTC
- Ranks candidates by novelty and evidence strength

**Outputs:**
- 3 candidate hypotheses, each containing:
  - Title and one-line rationale
  - Supporting evidence (sources)
  - Suggested currency pair(s)
  - Estimated signal horizon (seconds / minutes / hours)

**Tools:** Tavily web search, arXiv API, FRED via `pandas-datareader`

---

### 3.2 Human Gate #1 — Idea Approval

**Trigger:** After Research Agent outputs 3 hypotheses.

**UI:** Three strategy cards displayed side by side. PM can:
- **Approve** one hypothesis as-is
- **Modify** a hypothesis with free-text notes
- **Reject all** and provide a new direction

**Output to pipeline:** `approved_hypothesis` + any `human_notes`

---

### 3.3 Strategy Designer

**Role:** Converts the approved hypothesis into a fully specified, executable strategy JSON.

**Inputs:** `approved_hypothesis`, `human_notes`, and (on subsequent attempts) `critique_history`

**Outputs — Strategy Spec JSON:**

```json
{
  "name": "ECB Surprise Momentum",
  "pair": "EURUSD",
  "signal_type": "momentum",
  "entry_condition": "...",
  "exit_condition": "...",
  "stop_loss": "...",
  "position_sizing": "...",
  "trading_sessions": ["London", "NY-London Overlap"],
  "trading_hours_utc": ["07:00-09:00", "13:00-16:00"],
  "lookback_window": "...",
  "max_hold_period": "...",
  "filters": []
}
```

**Reflexion behaviour:** On attempt > 1, receives `critique_history` and produces a **targeted rewrite** — only modifies the flagged components, does not restart from scratch.

---

### 3.4 Backtest Agent

**Role:** Writes and executes a vectorized backtest from the Strategy Spec.

**Process:**
- Generates Python backtest code using a fixed template (LLM fills in logic, not scaffolding)
- Executes in a sandboxed `subprocess` with 30-second timeout
- Pipes `stderr` back to agent for one self-correction retry if code fails
- Models transaction costs explicitly: 0.5 pip round-trip spread for major pairs

**Data Sources:**
- `yfinance` — hourly OHLCV for FX pairs (e.g. `EURUSD=X`), 2yr history
- `pandas-datareader` / FRED — interest rate differentials, DXY
- Dukascopy (optional upgrade) — tick-level historical data

**Outputs — Backtest Results:**

```json
{
  "sharpe_ratio": 1.1,
  "max_drawdown_pct": 8.3,
  "win_rate": 0.54,
  "profit_factor": 1.6,
  "total_trades": 312,
  "avg_hold_hours": 2.4,
  "gross_pnl_pips": 840,
  "net_pnl_pips_after_costs": 680,
  "by_session": {
    "London": { "sharpe": 1.4, "trades": 180 },
    "NY_London_Overlap": { "sharpe": 0.9, "trades": 132 }
  },
  "in_sample_sharpe": 1.3,
  "out_of_sample_sharpe": 0.9
}
```

---

### 3.5 Risk Critic Agent

**Role:** Evaluates the backtest for structural flaws. Produces a structured critique that drives the reflexion loop.

**Checks performed:**

| Check | Description |
|---|---|
| Spread cost sensitivity | Does alpha survive realistic transaction costs? |
| Session filter | Does the strategy fire in illiquid sessions (Asian session for EUR/USD)? |
| Look-ahead bias | Does any signal calculation use future data? |
| Overfitting | Is in-sample Sharpe significantly higher than out-of-sample? |
| Regime sensitivity | Does it hold up in 2020 (vol spike) and 2022 (rate hike regime)? |
| Trade frequency | Is frequency high enough to be statistically significant? |
| Stuck loop detection | Are the same issues flagged as attempt N-1? Escalate if so. |

**Output — Structured Critique:**

```json
{
  "verdict": "FAIL",
  "attempt": 1,
  "specific_issues": [
    {
      "issue": "no_session_filter",
      "description": "Strategy fires during Asian session where EUR/USD liquidity is thin and spreads widen 3x.",
      "suggested_fix": "Restrict entries to London open (07:00-09:00 UTC) and NY-London overlap (13:00-16:00 UTC)"
    }
  ]
}
```

**Verdicts:** `PASS` | `CONDITIONAL` | `FAIL`

---

### 3.6 Reflexion Loop

**Trigger:** Risk Critic returns `FAIL` and `attempt < 3`

**Termination conditions (any one exits the loop):**

| Condition | Action |
|---|---|
| Critic returns `PASS` or `CONDITIONAL` | Exit to Human Gate #2 |
| `attempt == 3` | Exit to Human Gate #2 with `max_iterations_reached` flag |
| Strategy Designer returns `cannot_fix` | Exit with `FAIL` escalation |
| Same issues flagged as previous attempt | `stuck_loop` detected — exit, surface blocker to PM |

**Iteration history** is preserved in `strategy_versions[]` and `critique_history[]` for full audit trail display in the demo.

---

### 3.7 Human Gate #2 — Strategy Approval

**Trigger:** After loop exits (PASS, CONDITIONAL, or max attempts reached).

**UI displays:**
- Final strategy spec
- Backtest results (equity curve, key metrics)
- Critic's final verdict and reasoning
- Full iteration history: attempt 1 → attempt 2 → attempt 3 (diffs)

**PM options:**
- **Approve for paper trading** — moves to Strategy Card Writer
- **Request modifications** — free-text, re-enters Strategy Designer
- **Reject** — pipeline terminates

---

### 3.8 Strategy Card Writer

**Role:** Produces a production-ready Strategy Card document.

**Output — Strategy Card (Markdown):**

```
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

## Backtest Results
| Metric | Value |
|--------|-------|
| Sharpe Ratio | 1.1 |
| Max Drawdown | 8.3% |
| Win Rate | 54% |
| Net PnL (pips, after costs) | 680 |

## Risk Flags
...

## Monitoring Triggers
(Conditions under which strategy should be paused or turned off)
...

## Reflexion History
Attempt 1: [what changed]
Attempt 2: [what changed]
```

---

## 4. State Schema

```python
class StrategyState(TypedDict):
    # Input
    theme: str

    # Research Agent
    research_sources: list[dict]
    candidate_hypotheses: list[dict]         # 3 ideas

    # Human Gate 1
    approved_hypothesis: dict
    human_notes_gate1: str

    # Iteration tracking
    attempt: int                             # 0, 1, 2 — max 3
    strategy_versions: list[dict]            # full spec per attempt
    critique_history: list[dict]             # structured critique per attempt

    # Current working state
    current_strategy_spec: dict
    current_backtest_results: dict

    # Loop exit reason
    loop_exit_reason: str                    # "pass" | "conditional" | "max_attempts" | "stuck" | "cannot_fix"

    # Human Gate 2
    human_decision_gate2: str               # "approve" | "modify" | "reject"
    human_notes_gate2: str

    # Output
    strategy_card: str
```

---

## 5. Data Stack

| Source | What it provides | Library |
|---|---|---|
| `yfinance` (e.g. `EURUSD=X`) | Hourly OHLCV, 20+ pairs, 2yr history | `yfinance` |
| FRED via `pandas-datareader` | Interest rate differentials, DXY | `pandas-datareader` |
| CFTC COT data | Institutional FX positioning (weekly) | direct CSV download |
| Tavily | Live macro news and research | `tavily-python` |
| arXiv API | Academic signal research | `arxiv` |
| Alpaca free tier | Paper trading API + news feed (optional) | `alpaca-trade-api` |
| Dukascopy | Tick-level historical FX data (optional upgrade) | direct download |

---

## 6. Tech Stack

| Component | Technology |
|---|---|
| Orchestration | LangGraph |
| LLM (all agents) | Claude Sonnet via Anthropic API |
| Backtest execution | Sandboxed `subprocess`, 30s timeout |
| Demo UI | Streamlit |
| Data | `yfinance`, `pandas`, `pandas-datareader` |
| Web search | Tavily |
| Package management | `pip`, `requirements.txt` |

---

## 7. 7-Day Build Plan

| Day | Focus | Deliverable |
|---|---|---|
| **Day 1** | Infrastructure | LangGraph setup, state schema, FX data pipeline, basic 2-node graph running |
| **Day 2** | Research Agent + Strategy Designer | End-to-end idea generation to strategy spec |
| **Day 3** | Human-in-the-loop UI | Streamlit approval screens for both gates |
| **Day 4** | Backtest Agent | Fixed template + sandboxed runner + self-correction retry |
| **Day 5** | Risk Critic + Reflexion Loop + Strategy Card Writer | Full loop with termination logic |
| **Day 6** | Full pipeline on 3 demo signals | Run, debug, save all outputs |
| **Day 7** | Recording + polish | Demo walkthrough recorded, 3 architecture slides prepared |

---

## 8. Demo Signals

Three signals chosen to tell a complete story:

| Signal | Expected outcome | Why it's in the demo |
|---|---|---|
| ECB surprise momentum (EUR/USD) | PASS after 1-2 reflexion iterations | Shows the system working end-to-end |
| VIX mean reversion on EUR/USD | CONDITIONAL — works in trending, not chop | Shows nuanced critique |
| Overfit curve-fit signal | FAIL — Critic catches in-sample/out-of-sample gap | Shows the Critic catching what humans miss |

---

## 9. Demo Script (3.5 minutes)

1. *"I typed one sentence: EUR/USD momentum around ECB surprises"* — **0:00**
2. Research Agent pulls 3 sources, outputs 3 ranked hypotheses — **0:45**
3. PM approves hypothesis #2 (on screen) — **1:00**
4. Strategy Designer outputs full spec JSON — **1:20**
5. Backtest runs, equity curve appears, broken down by session — **1:50**
6. Critic returns FAIL (attempt 1) — flags no session filter — **2:10**
7. Strategy Designer rewrites, Backtest re-runs — Critic returns PASS — **2:40**
8. PM sees final result + iteration history, approves — **2:55**
9. Strategy Card appears — production-ready — **3:10**
10. *"The whole process took 4 minutes. Without this system it takes a quant researcher 2 days."* — **3:30**

---

## 10. Key Design Decisions

**Why LangGraph over a simple chain:**
Multi-agent systems with conditional branching (the reflexion loop, the two human gates) require explicit graph state management. LangGraph handles interrupts for human-in-the-loop natively.

**Why a fixed backtest template:**
LLMs generate plausible but broken pandas code when given full freedom. A fixed scaffold with clearly marked fill-in zones dramatically increases first-run success rate.

**Why two human gates (not one, not zero):**
One gate before backtesting (idea direction) prevents wasting compute on directions the PM has already rejected. One gate after (strategy approval) ensures nothing goes to paper trading without sign-off. More gates would slow the loop to the point of defeating the purpose.

**Why max 3 reflexion attempts:**
Empirically, if a strategy spec hasn't improved after 3 rewrites, the hypothesis itself is flawed — not the spec. Escalating to the human at that point is the correct behaviour.
