import pytest
from core.state import ResearchPlan, PipelineResult, Hypothesis, StrategySpec
from backtest_runner.sandbox import run_backtest

def test_research_plan_model():
    plan = ResearchPlan(theme="test", target_pairs=["EURUSD"])
    assert plan.theme == "test"
    assert plan.target_pairs == ["EURUSD"]

def test_pipeline_result_model():
    result = PipelineResult(hypothesis={"title": "test"})
    assert result.hypothesis["title"] == "test"

def test_backtest_sandbox():
    code = 'results = {"sharpe_ratio": 1.2}'
    out = run_backtest(code)
    assert out["success"]
    assert out["results"]["sharpe_ratio"] == 1.2

def test_hypothesis_validation():
    h = Hypothesis(
        title="Test",
        rationale="Test rationale",
        supporting_evidence=["ev1"],
        currency_pairs=["EURUSD=X"],
        signal_horizon="hours",
        confidence=0.5,
    )
    assert h.confidence == 0.5

def test_strategy_spec_validation():
    spec = StrategySpec(
        name="Test",
        pair="EURUSD",
        signal_type="momentum",
        entry_condition="Close > SMA(20)",
        exit_condition="Close < SMA(20)",
        stop_loss="20 pips",
        position_sizing="fixed",
        trading_sessions=["London"],
        trading_hours_utc=["07:00-09:00"],
        lookback_window="20 bars",
        max_hold_period="4 hours",
    )
    assert spec.pair == "EURUSD"

def test_graph_compiles():
    from graph.builder import build_graph
    g = build_graph()
    assert g is not None

def test_subgraph_compiles():
    from graph.subgraph import build_pipeline_subgraph
    sg = build_pipeline_subgraph()
    assert sg is not None
