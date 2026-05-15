# FX Strategy Generation Engine — 7-Day Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build an agentic FX trading strategy generation system with 5 LLM agents, 2 human gates, a reflexion loop, and sandboxed backtesting — demo-ready in 7 days.

**Architecture:** LangGraph StateGraph with `interrupt()` for human gates, conditional edges for the reflexion loop, OpenRouter for LLM access (Claude Sonnet), Streamlit for UI, sandboxed `subprocess` for backtest execution.

**Tech Stack:** Python 3.11, LangGraph 0.2.x, langchain-openrouter, Streamlit, yfinance, pandas, Pydantic v2

---

## External API Keys Required

| Key | Env Var | Where to get it |
|-----|---------|----------------|
| OpenRouter | `OPENROUTER_API_KEY` | https://openrouter.ai/keys |
| Tavily | `TAVILY_API_KEY` | https://tavily.com |

Set in `.env` file, loaded via `python-dotenv`.

---

## Project Structure

```
MFT-Agentic/
├── .env                          # API keys
├── requirements.txt
├── app.py                        # Streamlit entry point
├── core/
│   ├── __init__.py
│   ├── state.py                  # Pydantic models + TypedDict state
│   ├── llm.py                    # OpenRouter LLM factory
│   └── config.py                 # Constants, timeouts, model names
├── agents/
│   ├── __init__.py
│   ├── research.py               # Research Agent node
│   ├── strategy_designer.py      # Strategy Designer node
│   ├── backtest.py               # Backtest Agent node
│   ├── risk_critic.py            # Risk Critic node
│   └── strategy_card.py          # Strategy Card Writer node
├── graph/
│   ├── __init__.py
│   └── builder.py                # LangGraph graph construction
├── backtest_runner/
│   ├── __init__.py
│   ├── template.py               # Fixed backtest scaffold
│   └── sandbox.py                # subprocess executor
├── tools/
│   ├── __init__.py
│   ├── tavily_search.py          # Tavily wrapper
│   ├── arxiv_search.py           # arXiv API wrapper
│   └── fx_data.py                # yfinance FX data fetcher
└── prompts/
    ├── research.txt
    ├── strategy_designer.txt
    ├── backtest.txt
    ├── risk_critic.txt
    └── strategy_card.txt
```

---

## State Schema (core/state.py)

```python
from __future__ import annotations
from typing import Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

# --- Pydantic models for validation ---

class Hypothesis(BaseModel):
    title: str
    rationale: str
    supporting_evidence: list[str]
    currency_pairs: list[str]
    signal_horizon: str  # "seconds" | "minutes" | "hours"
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
    verdict: str  # "PASS" | "CONDITIONAL" | "FAIL"
    attempt: int
    specific_issues: list[CritiqueIssue] = Field(default_factory=list)
    reasoning: str = ""

# --- LangGraph State ---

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

---

## LLM Factory (core/llm.py)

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

**Decision:** Using `ChatOpenAI` with `base_url` override rather than `langchain-openrouter` package. Reason: fewer dependencies, well-tested pattern, and OpenRouter is OpenAI-API-compatible.

---

## Graph Construction (graph/builder.py)

```python
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import interrupt, Command
from core.state import StrategyState

def should_continue_after_critic(state: StrategyState) -> str:
    """Conditional edge after Risk Critic."""
    critique = state["critique_history"][-1] if state["critique_history"] else None
    attempt = state["attempt"]

    if not critique:
        return "human_gate_2"

    verdict = critique["verdict"]

    # PASS or CONDITIONAL -> exit to human
    if verdict in ("PASS", "CONDITIONAL"):
        return "human_gate_2"

    # Max attempts reached
    if attempt >= 3:
        return "human_gate_2"

    # Stuck loop detection: same issues as previous attempt
    if len(state["critique_history"]) >= 2:
        prev_issues = {i["issue"] for i in state["critique_history"][-2].get("specific_issues", [])}
        curr_issues = {i["issue"] for i in critique.get("specific_issues", [])}
        if prev_issues == curr_issues and len(curr_issues) > 0:
            return "human_gate_2"  # stuck loop

    # FAIL with attempts remaining -> retry
    return "strategy_designer"

def should_continue_after_gate2(state: StrategyState) -> str:
    """Conditional edge after Human Gate 2."""
    decision = state["human_decision_gate2"]
    if decision == "approve":
        return "strategy_card_writer"
    elif decision == "modify":
        return "strategy_designer"
    else:  # reject
        return END

def build_graph():
    builder = StateGraph(StrategyState)

    # Import node functions
    from agents.research import research_node
    from agents.strategy_designer import strategy_designer_node
    from agents.backtest import backtest_node
    from agents.risk_critic import risk_critic_node
    from agents.strategy_card import strategy_card_node

    # Human gate nodes (use interrupt())
    def human_gate_1(state: StrategyState):
        decision = interrupt({
            "type": "gate_1",
            "hypotheses": state["candidate_hypotheses"],
        })
        # decision = {"approved_index": int, "notes": str} or {"reject": True, "new_direction": str}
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
        # Determine exit reason
        critique = state["critique_history"][-1] if state["critique_history"] else {}
        verdict = critique.get("verdict", "UNKNOWN")
        attempt = state["attempt"]

        if verdict in ("PASS", "CONDITIONAL"):
            exit_reason = verdict.lower()
        elif attempt >= 3:
            exit_reason = "max_attempts"
        else:
            # Check stuck loop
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
        # decision = {"action": "approve"|"modify"|"reject", "notes": str}
        return {
            "human_decision_gate2": decision["action"],
            "human_notes_gate2": decision.get("notes", ""),
            "loop_exit_reason": exit_reason,
        }

    # Add nodes
    builder.add_node("research", research_node)
    builder.add_node("human_gate_1", human_gate_1)
    builder.add_node("strategy_designer", strategy_designer_node)
    builder.add_node("backtest", backtest_node)
    builder.add_node("risk_critic", risk_critic_node)
    builder.add_node("human_gate_2", human_gate_2)
    builder.add_node("strategy_card_writer", strategy_card_node)

    # Edges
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

---

## Reflexion Loop — Critique History Without Context Bloat

**Approach chosen:** Rolling summary window. Only the last critique + a 1-line summary of each prior critique is passed to Strategy Designer. This caps the critique context at ~500 tokens regardless of attempt count.

```python
# In strategy_designer.py
def build_critique_context(critique_history: list[dict]) -> str:
    if not critique_history:
        return "No prior critiques. This is the first attempt."

    lines = []
    # Summarize all but last critique in 1 line each
    for i, c in enumerate(critique_history[:-1], 1):
        issues = ", ".join(iss["issue"] for iss in c.get("specific_issues", []))
        lines.append(f"Attempt {i}: {c['verdict']} — issues: {issues}")

    # Include full last critique
    last = critique_history[-1]
    lines.append(f"\n--- CURRENT CRITIQUE (Attempt {last['attempt']}) ---")
    lines.append(f"Verdict: {last['verdict']}")
    for iss in last.get("specific_issues", []):
        lines.append(f"- {iss['issue']}: {iss['description']}")
        lines.append(f"  Fix: {iss['suggested_fix']}")

    return "\n".join(lines)
```

---

## Sandboxed Backtest Execution (backtest_runner/sandbox.py)

```python
import subprocess
import tempfile
import os
from pathlib import Path

def run_backtest(code: str, timeout: int = 30) -> dict:
    """Execute backtest code in a sandboxed subprocess."""
    with tempfile.TemporaryDirectory() as tmpdir:
        script_path = Path(tmpdir) / "backtest.py"
        result_path = Path(tmpdir) / "results.json"

        # Inject result-writing at the end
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
                    "error": proc.stderr[-2000:],  # Cap stderr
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

---

See companion files for full details:
- [Agent Prompts & Node Logic](file:///C:/Users/Akshat/.gemini/antigravity/brain/d1939524-a6d5-426e-81ba-ea37611e4c89/plan_agents.md)
- [Backtest Template & Streamlit UI](file:///C:/Users/Akshat/.gemini/antigravity/brain/d1939524-a6d5-426e-81ba-ea37611e4c89/plan_ui_backtest.md)
- [Day-by-Day Schedule](file:///C:/Users/Akshat/.gemini/antigravity/brain/d1939524-a6d5-426e-81ba-ea37611e4c89/plan_schedule.md)
