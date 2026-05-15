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
