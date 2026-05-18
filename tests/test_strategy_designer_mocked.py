"""Mocked unit tests for agents.strategy_designer."""

import json
from unittest.mock import patch

import pytest

from agents.strategy_designer import (
    strategy_designer_node,
    _infer_trading_hours,
    _backfill_strategy_spec,
    build_critique_context,
    build_detailed_retry_context,
)
from core.state import StrategySpec


class MockResponse:
    def __init__(self, content: str):
        self.content = content


class MockLLM:
    def __init__(self, response_content: str):
        self._response = MockResponse(response_content)

    def invoke(self, messages):
        return self._response


# ── Helper tests ──────────────────────────────────────────────────

class TestInferTradingHours:
    def test_empty_sessions(self):
        assert _infer_trading_hours([]) == ["00:00-23:59"]

    def test_unknown_session(self):
        assert _infer_trading_hours(["mars"]) == ["00:00-23:59"]

    def test_tokyo(self):
        assert _infer_trading_hours(["Tokyo"]) == ["00:00-09:00"]

    def test_london(self):
        assert _infer_trading_hours(["London"]) == ["07:00-16:00"]

    def test_multiple_sessions(self):
        result = _infer_trading_hours(["Tokyo", "London"])
        assert "00:00-09:00" in result
        assert "07:00-16:00" in result

    def test_deduplicates(self):
        result = _infer_trading_hours(["Tokyo", "tokyo", "asian"])
        # Deduplication is by session name, not by mapped hour
        # "Tokyo" and "asian" are different keys but map to same hour
        assert result.count("00:00-09:00") == 2


class TestBackfillStrategySpec:
    def test_backfills_all_defaults(self):
        parsed = {"name": "Test", "pair": "EURUSD", "signal_type": "momentum",
                  "entry_condition": "x", "exit_condition": "y"}
        result = _backfill_strategy_spec(parsed)
        assert result["trading_hours_utc"] == ["00:00-23:59"]
        assert result["lookback_window"] == "30 bars"
        assert result["max_hold_period"] == "8 hours"
        assert result["stop_loss"] == "30 pips"
        assert result["position_sizing"] == "fixed"
        assert result["filters"] == []

    def test_backfills_trading_hours_from_sessions(self):
        parsed = {"name": "Test", "pair": "EURUSD", "signal_type": "momentum",
                  "entry_condition": "x", "exit_condition": "y",
                  "trading_sessions": ["London"]}
        result = _backfill_strategy_spec(parsed)
        assert result["trading_hours_utc"] == ["07:00-16:00"]

    def test_preserves_existing_values(self):
        parsed = {"name": "Test", "pair": "EURUSD", "signal_type": "momentum",
                  "entry_condition": "x", "exit_condition": "y",
                  "lookback_window": "50 bars", "stop_loss": "10 pips"}
        result = _backfill_strategy_spec(parsed)
        assert result["lookback_window"] == "50 bars"
        assert result["stop_loss"] == "10 pips"


class TestBuildCritiqueContext:
    def test_empty(self):
        assert "No prior critiques" in build_critique_context([])

    def test_with_history(self):
        history = [
            {"verdict": "FAIL", "specific_issues": [{"issue": "overfitting", "description": "d", "suggested_fix": "f"}], "attempt": 1},
            {"verdict": "FAIL", "specific_issues": [{"issue": "drawdown", "description": "d", "suggested_fix": "f"}], "attempt": 2},
        ]
        ctx = build_critique_context(history)
        assert "overfitting" in ctx
        assert "drawdown" in ctx
        assert "CURRENT CRITIQUE" in ctx


class TestBuildDetailedRetryContext:
    def test_empty(self):
        assert build_detailed_retry_context([]) == ""

    def test_with_issues(self):
        history = [
            {"verdict": "FAIL", "specific_issues": [
                {"issue": "x", "description": "d", "suggested_fix": "f"}
            ], "reasoning": "bad", "attempt": 1},
        ]
        ctx = build_detailed_retry_context(history)
        assert "PREVIOUS ATTEMPT FAILED" in ctx
        assert "x" in ctx
        assert "d" in ctx
        assert "f" in ctx


# ── strategy_designer_node ────────────────────────────────────────

@patch("agents.strategy_designer.get_llm")
def test_designer_json_parse_success(mock_get_llm):
    spec_json = json.dumps({
        "name": "SMA Cross",
        "pair": "EURUSD",
        "signal_type": "momentum",
        "entry_condition": "Close > SMA(20)",
        "exit_condition": "Close < SMA(20)",
        "stop_loss": "20 pips",
        "position_sizing": "fixed",
        "trading_sessions": ["London"],
        "trading_hours_utc": ["07:00-16:00"],
        "lookback_window": "20 bars",
        "max_hold_period": "4 hours",
    })
    mock_get_llm.return_value = MockLLM(spec_json)
    state = {"hypothesis": {"title": "H1"}, "attempt": 0}
    result = strategy_designer_node(state)
    assert "current_strategy_spec" in result
    assert result["attempt"] == 1
    assert result["current_strategy_spec"]["pair"] == "EURUSD"


@patch("agents.strategy_designer.get_llm")
def test_designer_json_parse_fail_extract_success(mock_get_llm):
    """Invalid JSON but extract_json_object recovers it."""
    raw = "Some text before {\"pair\": \"GBPUSD\", \"name\": \"Test\", \"signal_type\": \"momentum\", \"entry_condition\": \"x\", \"exit_condition\": \"y\", \"stop_loss\": \"20 pips\", \"position_sizing\": \"fixed\", \"trading_sessions\": [\"London\"], \"trading_hours_utc\": [\"07:00-16:00\"], \"lookback_window\": \"20 bars\", \"max_hold_period\": \"4 hours\"} after"
    mock_get_llm.return_value = MockLLM(raw)
    state = {"hypothesis": {"title": "H1"}, "attempt": 0}
    result = strategy_designer_node(state)
    assert "current_strategy_spec" in result
    assert result["current_strategy_spec"]["pair"] == "GBPUSD"


@patch("agents.strategy_designer.get_llm")
def test_designer_json_parse_fail_extract_fail(mock_get_llm):
    """Completely invalid JSON — returns error dict."""
    mock_get_llm.return_value = MockLLM("not json at all")
    state = {"hypothesis": {"title": "H1"}, "attempt": 0}
    result = strategy_designer_node(state)
    assert result["loop_exit_reason"] == "llm_json_error"
    assert "backtest_error" in result


@patch("agents.strategy_designer.get_llm")
def test_designer_cannot_fix_flag(mock_get_llm):
    mock_get_llm.return_value = MockLLM(json.dumps({"cannot_fix": True}))
    state = {"hypothesis": {"title": "H1"}, "attempt": 0}
    result = strategy_designer_node(state)
    assert result["loop_exit_reason"] == "cannot_fix"


@patch("agents.strategy_designer.get_llm")
def test_designer_with_critique_history(mock_get_llm):
    spec_json = json.dumps({
        "name": "Test", "pair": "EURUSD", "signal_type": "momentum",
        "entry_condition": "x", "exit_condition": "y", "stop_loss": "20 pips",
        "position_sizing": "fixed", "trading_sessions": ["London"],
        "trading_hours_utc": ["07:00-16:00"], "lookback_window": "20 bars",
        "max_hold_period": "4 hours",
    })
    mock_get_llm.return_value = MockLLM(spec_json)
    state = {
        "hypothesis": {"title": "H1"},
        "attempt": 0,
        "critique_history": [
            {"verdict": "FAIL", "specific_issues": [{"issue": "x", "description": "d", "suggested_fix": "f"}], "reasoning": "bad", "attempt": 1}
        ],
    }
    result = strategy_designer_node(state)
    assert "current_strategy_spec" in result


@patch("agents.strategy_designer.get_llm")
def test_designer_with_backtest_error(mock_get_llm):
    spec_json = json.dumps({
        "name": "Test", "pair": "EURUSD", "signal_type": "momentum",
        "entry_condition": "x", "exit_condition": "y", "stop_loss": "20 pips",
        "position_sizing": "fixed", "trading_sessions": ["London"],
        "trading_hours_utc": ["07:00-16:00"], "lookback_window": "20 bars",
        "max_hold_period": "4 hours",
    })
    mock_get_llm.return_value = MockLLM(spec_json)
    state = {
        "hypothesis": {"title": "H1"},
        "attempt": 0,
        "backtest_error": "RuntimeError: crash",
        "backtest_code": "bad code",
    }
    result = strategy_designer_node(state)
    assert "current_strategy_spec" in result


@patch("agents.strategy_designer.get_llm")
def test_designer_with_prev_spec(mock_get_llm):
    spec_json = json.dumps({
        "name": "Test", "pair": "EURUSD", "signal_type": "momentum",
        "entry_condition": "x", "exit_condition": "y", "stop_loss": "20 pips",
        "position_sizing": "fixed", "trading_sessions": ["London"],
        "trading_hours_utc": ["07:00-16:00"], "lookback_window": "20 bars",
        "max_hold_period": "4 hours",
    })
    mock_get_llm.return_value = MockLLM(spec_json)
    state = {
        "hypothesis": {"title": "H1"},
        "attempt": 0,
        "current_strategy_spec": {"pair": "GBPUSD", "name": "Old"},
    }
    result = strategy_designer_node(state)
    assert "current_strategy_spec" in result


@patch("agents.strategy_designer.get_llm")
def test_designer_no_critique_history(mock_get_llm):
    spec_json = json.dumps({
        "name": "Test", "pair": "EURUSD", "signal_type": "momentum",
        "entry_condition": "x", "exit_condition": "y", "stop_loss": "20 pips",
        "position_sizing": "fixed", "trading_sessions": ["London"],
        "trading_hours_utc": ["07:00-16:00"], "lookback_window": "20 bars",
        "max_hold_period": "4 hours",
    })
    mock_get_llm.return_value = MockLLM(spec_json)
    state = {"hypothesis": {"title": "H1"}, "attempt": 0, "critique_history": []}
    result = strategy_designer_node(state)
    assert "current_strategy_spec" in result


@patch("agents.strategy_designer.invoke_with_retry")
def test_designer_llm_failure(mock_invoke):
    mock_invoke.side_effect = Exception("API down")
    state = {"hypothesis": {"title": "H1"}, "attempt": 0}
    result = strategy_designer_node(state)
    assert result["loop_exit_reason"] == "llm_unavailable"
    assert "backtest_error" in result
