"""Shared pytest fixtures for the FX Strategy Engine test suite."""

import uuid

import pytest

from core.state import (
    BacktestResults,
    Critique,
    DataRequest,
    Hypothesis,
    PipelineResult,
    ResearchPlan,
    StrategySpec,
)


@pytest.fixture
def compiled_graph():
    """Returns a compiled LangGraph instance using MemorySaver checkpointer."""
    from graph.builder import build_graph

    return build_graph()


@pytest.fixture
def thread_config():
    """Returns a thread-scoped configuration dict with a unique UUID."""
    return {"configurable": {"thread_id": str(uuid.uuid4())}}


@pytest.fixture
def sample_research_plan():
    """Returns a dict representing a valid ResearchPlan."""
    plan = {
        "theme": "EURUSD momentum",
        "target_pairs": ["EURUSD"],
        "preferred_horizon": "intraday",
        "risk_constraints": {"max_drawdown_pct": 5.0},
        "session_preferences": {"primary": "London"},
        "strategy_type_hint": "momentum",
        "data_sources_needed": [
            "tavily",
            "arxiv",
            "fx_data",
            "fred_data",
            "cot_data",
        ],
        "num_hypotheses_requested": 3,
    }
    # Validate against the Pydantic model to ensure fixture stays in sync
    ResearchPlan(**plan)
    return plan


@pytest.fixture
def sample_data_request():
    """Returns a dict representing a valid DataRequest."""
    dr = {
        "fx_tickers": ["EURUSD=X", "GBPUSD=X"],
        "fred_series": ["DGS10", "IRLTLT01EZM156N"],
        "cot_currencies": ["EUR", "GBP", "USD"],
        "tavily_queries": ["EURUSD macro outlook"],
        "arxiv_queries": ["FX momentum strategies"],
    }
    DataRequest(**dr)
    return dr


@pytest.fixture
def sample_hypothesis():
    """Returns a dict representing a valid Hypothesis."""
    hyp = {
        "title": "EURUSD Momentum Breakout",
        "rationale": "Strong directional move after London open with volume confirmation",
        "supporting_evidence": [
            "London session volatility spike",
            "Order flow imbalance",
        ],
        "currency_pairs": ["EURUSD"],
        "signal_horizon": "hours",
        "confidence": 0.75,
    }
    Hypothesis(**hyp)
    return hyp


@pytest.fixture
def sample_strategy_spec():
    """Returns a dict representing a simple SMA crossover StrategySpec
    (lightweight, suitable for fast backtest tests).
    """
    spec = {
        "name": "SMA Crossover",
        "pair": "EURUSD",
        "signal_type": "momentum",
        "entry_condition": "Close > SMA(20)",
        "exit_condition": "Close < SMA(20)",
        "stop_loss": "20 pips",
        "position_sizing": "fixed",
        "trading_sessions": ["London"],
        "trading_hours_utc": ["07:00-09:00"],
        "lookback_window": "20 bars",
        "max_hold_period": "4 hours",
        "filters": [],
    }
    StrategySpec(**spec)
    return spec


@pytest.fixture
def sample_backtest_results():
    """Returns a dict representing valid BacktestResults."""
    results = {
        "sharpe_ratio": 1.5,
        "max_drawdown_pct": 5.0,
        "win_rate": 0.55,
        "profit_factor": 1.8,
        "total_trades": 20,
        "avg_hold_hours": 3.5,
        "gross_pnl_pips": 150.0,
        "net_pnl_pips_after_costs": 140.0,
        "by_session": {"London": {"sharpe": 1.2, "trades": 12}},
        "in_sample_sharpe": 1.6,
        "out_of_sample_sharpe": 1.3,
        "equity_curve_data": [10000.0, 10020.0, 10015.0, 10035.0, 10030.0],
    }
    BacktestResults(**results)
    return results


@pytest.fixture
def sample_critique():
    """Returns a dict representing a valid Critique."""
    critique = {
        "verdict": "CONDITIONAL",
        "attempt": 1,
        "specific_issues": [
            {
                "issue": "Overfitting risk",
                "description": "Sharpe in-sample is significantly higher than out-of-sample",
                "suggested_fix": "Add walk-forward validation or reduce parameter count",
            }
        ],
        "reasoning": "Strategy meets all risk constraints and shows consistent performance.",
    }
    Critique(**critique)
    return critique


@pytest.fixture
def sample_pipeline_result():
    """Returns a dict representing a valid PipelineResult."""
    result = {
        "hypothesis": {},
        "approved": True,
        "strategy_spec": {},
        "backtest_results": {},
        "critique_history": [],
        "strategy_card": "# Strategy Card\n\nSample card.",
        "backtest_code": "",
        "backtest_error": "",
        "loop_exit_reason": "pass",
        "attempt": 1,
        "strategy_versions": [],
    }
    PipelineResult(**result)
    return result
