from __future__ import annotations
import operator
from typing import Annotated, Optional
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

# --- Pydantic models for validation ---

class ResearchPlan(BaseModel):
    theme: str
    target_pairs: list[str] = Field(default_factory=list)
    preferred_horizon: str = ""
    risk_constraints: dict = Field(default_factory=dict)
    session_preferences: dict = Field(default_factory=dict)
    strategy_type_hint: str = ""
    data_sources_needed: list[str] = Field(default_factory=lambda: ["tavily", "arxiv", "fx_data", "fred_data", "cot_data"])
    num_hypotheses_requested: int = 3

class DataRequest(BaseModel):
    fx_tickers: list[str] = Field(default_factory=list)
    fred_series: list[str] = Field(default_factory=list)
    cot_currencies: list[str] = Field(default_factory=list)
    tavily_queries: list[str] = Field(default_factory=list)
    arxiv_queries: list[str] = Field(default_factory=list)

class PipelineResult(BaseModel):
    hypothesis: dict = Field(default_factory=dict)
    approved: bool = False
    strategy_spec: dict = Field(default_factory=dict)
    backtest_results: dict = Field(default_factory=dict)
    critique_history: list[dict] = Field(default_factory=list)
    strategy_card: str = ""
    backtest_code: str = ""
    backtest_error: str = ""
    loop_exit_reason: str = ""
    attempt: int = 0
    strategy_versions: list[dict] = Field(default_factory=list)

class Hypothesis(BaseModel):
    title: str
    rationale: str
    supporting_evidence: list[str]
    currency_pairs: list[str]
    signal_horizon: str
    confidence: float = Field(ge=0.0, le=1.0)
    data_support_score: float = Field(default=0.0, ge=0.0, le=1.0)
    validation_notes: str = Field(default="")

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

# --- LangGraph State ---

class StrategyState(TypedDict):
    # Query & planning
    raw_query: str
    research_plan: dict
    
    # Data routing
    data_request: dict
    
    # Research phase
    parsed_sources: list[dict]
    candidate_hypotheses: list[dict]
    approved_hypothesis_indices: list[int]
    human_notes_gate1: str
    
    # Gate control
    pipeline_stopped: bool
    
    # Pipeline execution (single hypothesis)
    hypothesis: dict
    attempt: int
    strategy_versions: list[dict]
    critique_history: list[dict]
    current_strategy_spec: dict
    current_backtest_results: dict
    backtest_results_versions: list[dict]
    backtest_code: str
    backtest_error: str
    loop_exit_reason: str
    human_decision_gate2: str
    human_notes_gate2: str
    strategy_card: str
    pipeline_results: Annotated[list[dict], operator.add]
    
    # Final output
    final_strategy_cards: list[str]
