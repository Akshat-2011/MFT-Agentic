"""Mocked unit tests for agents.strategy_card."""

from unittest.mock import patch

import pytest

from agents.strategy_card import strategy_card_node


class MockResponse:
    def __init__(self, content: str):
        self.content = content


class MockLLM:
    def __init__(self, response_content: str):
        self._response = MockResponse(response_content)

    def invoke(self, messages):
        return self._response


@patch("agents.strategy_card.get_llm")
def test_strategy_card_success(mock_get_llm):
    mock_get_llm.return_value = MockLLM("# Strategy Card\n\nGreat strategy.")
    state = {
        "current_strategy_spec": {"pair": "EURUSD"},
        "current_backtest_results": {"sharpe_ratio": 1.5},
        "hypothesis": {"title": "H1"},
        "critique_history": [{"verdict": "PASS", "specific_issues": [], "reasoning": "ok", "attempt": 1}],
        "strategy_versions": [{"pair": "EURUSD"}],
        "human_decision_gate2": "approve",
        "attempt": 1,
        "backtest_code": "code",
        "backtest_error": "",
        "loop_exit_reason": "pass",
    }
    result = strategy_card_node(state)
    assert result["strategy_card"] == "# Strategy Card\n\nGreat strategy."
    assert len(result["pipeline_results"]) == 1
    assert result["pipeline_results"][0]["approved"] is True
    assert result["pipeline_results"][0]["strategy_card"] == "# Strategy Card\n\nGreat strategy."


@patch("agents.strategy_card.get_llm")
def test_strategy_card_empty_history(mock_get_llm):
    mock_get_llm.return_value = MockLLM("# Card")
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "hypothesis": {},
        "critique_history": [],
        "strategy_versions": [],
        "human_decision_gate2": "reject",
        "attempt": 0,
        "backtest_code": "",
        "backtest_error": "",
        "loop_exit_reason": "",
    }
    result = strategy_card_node(state)
    assert result["pipeline_results"][0]["approved"] is False


@patch("agents.strategy_card.get_llm")
def test_strategy_card_preserves_all_fields(mock_get_llm):
    mock_get_llm.return_value = MockLLM("# Card")
    state = {
        "current_strategy_spec": {"pair": "EURUSD"},
        "current_backtest_results": {"sharpe_ratio": 1.5},
        "hypothesis": {"title": "H1"},
        "critique_history": [{"verdict": "PASS", "specific_issues": [], "reasoning": "ok", "attempt": 1}],
        "strategy_versions": [{"pair": "EURUSD"}],
        "human_decision_gate2": "approve",
        "attempt": 1,
        "backtest_code": "code",
        "backtest_error": "err",
        "loop_exit_reason": "pass",
    }
    result = strategy_card_node(state)
    pr = result["pipeline_results"][0]
    assert pr["hypothesis"] == {"title": "H1"}
    assert pr["strategy_spec"] == {"pair": "EURUSD"}
    assert pr["backtest_results"] == {"sharpe_ratio": 1.5}
    assert pr["critique_history"] == [{"verdict": "PASS", "specific_issues": [], "reasoning": "ok", "attempt": 1}]
    assert pr["backtest_code"] == "code"
    assert pr["backtest_error"] == "err"
    assert pr["loop_exit_reason"] == "pass"
    assert pr["attempt"] == 1
    assert pr["strategy_versions"] == [{"pair": "EURUSD"}]


@patch("agents.strategy_card.invoke_with_retry")
def test_strategy_card_fallback_on_llm_error(mock_invoke):
    mock_invoke.side_effect = Exception("API down")
    state = {
        "current_strategy_spec": {"pair": "EURUSD", "signal_type": "momentum", "entry_condition": "x", "exit_condition": "y", "stop_loss": "20 pips", "trading_sessions": ["London"]},
        "current_backtest_results": {"sharpe_ratio": 1.5, "max_drawdown_pct": 5.0, "win_rate": 0.5, "total_trades": 10, "profit_factor": 1.2},
        "hypothesis": {"title": "H1", "rationale": "R1"},
        "critique_history": [{"verdict": "PASS", "reasoning": "ok"}],
        "strategy_versions": [{"pair": "EURUSD"}],
        "human_decision_gate2": "approve",
        "attempt": 1,
        "backtest_code": "",
        "backtest_error": "",
        "loop_exit_reason": "pass",
    }
    result = strategy_card_node(state)
    assert "Fallback" in result["strategy_card"]
    assert result["pipeline_results"][0]["approved"] is True
