"""Mocked unit tests for agents.risk_critic."""

import json
from unittest.mock import patch

import pytest

from agents.risk_critic import risk_critic_node


class MockResponse:
    def __init__(self, content: str):
        self.content = content


class MockLLM:
    def __init__(self, response_content: str):
        self._response = MockResponse(response_content)

    def invoke(self, messages):
        return self._response


@patch("agents.risk_critic.get_llm")
def test_risk_critic_success(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "PASS",
        "specific_issues": [],
        "reasoning": "Looks good.",
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {"pair": "EURUSD"},
        "current_backtest_results": {"sharpe_ratio": 1.5},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    assert len(result["critique_history"]) == 1
    assert result["critique_history"][0]["verdict"] == "PASS"


@patch("agents.risk_critic.get_llm")
def test_normalizes_issues_field(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "FAIL",
        "issues": [{"issue": "x", "description": "d", "suggested_fix": "f"}],
        "reasoning": "bad",
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    critique = result["critique_history"][0]
    assert "specific_issues" in critique
    assert critique["specific_issues"][0]["issue"] == "x"


@patch("agents.risk_critic.get_llm")
def test_normalizes_issue_singular(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "FAIL",
        "issue": {"issue": "singular", "description": "d", "suggested_fix": "f"},
        "reasoning": "bad",
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    critique = result["critique_history"][0]
    assert isinstance(critique["specific_issues"], list)
    assert critique["specific_issues"][0]["issue"] == "singular"


@patch("agents.risk_critic.get_llm")
def test_normalizes_recommendation(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "CONDITIONAL",
        "specific_issues": [],
        "recommendation": "Try harder.",
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    assert result["critique_history"][0]["reasoning"] == "Try harder."


@patch("agents.risk_critic.get_llm")
def test_normalizes_explanation(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "FAIL",
        "specific_issues": [],
        "explanation": "Because reasons.",
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    assert result["critique_history"][0]["reasoning"] == "Because reasons."


@patch("agents.risk_critic.get_llm")
def test_normalizes_detailed_analysis_dict(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "FAIL",
        "specific_issues": [],
        "detailed_analysis": {"risk": "high", "reward": "low"},
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    reasoning = result["critique_history"][0]["reasoning"]
    assert "risk: high" in reasoning
    assert "reward: low" in reasoning


@patch("agents.risk_critic.get_llm")
def test_normalizes_detailed_analysis_string(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "FAIL",
        "specific_issues": [],
        "detailed_analysis": "Plain text analysis.",
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    assert result["critique_history"][0]["reasoning"] == "Plain text analysis."


@patch("agents.risk_critic.get_llm")
def test_string_issues_converted_to_dict(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "FAIL",
        "specific_issues": ["overfitting", "high risk"],
        "reasoning": "Problems found.",
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    issues = result["critique_history"][0]["specific_issues"]
    assert issues[0]["issue"] == "overfitting"
    assert issues[0]["description"] == "Issue detected: overfitting"
    assert issues[1]["issue"] == "high risk"


@patch("agents.risk_critic.get_llm")
def test_dict_issues_missing_fields(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "FAIL",
        "specific_issues": [{"issue": "x"}],
        "reasoning": "bad",
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    issue = result["critique_history"][0]["specific_issues"][0]
    assert issue["issue"] == "x"
    assert issue["description"] == "No description provided."
    assert issue["suggested_fix"] == "No fix suggested."


@patch("agents.risk_critic.get_llm")
def test_synthesizes_reasoning_from_issues(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "FAIL",
        "specific_issues": [{"issue": "x", "description": "d", "suggested_fix": "f"}],
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    reasoning = result["critique_history"][0]["reasoning"]
    assert "x" in reasoning


@patch("agents.risk_critic.get_llm")
def test_synthesizes_reasoning_empty(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "PASS",
        "specific_issues": [],
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    assert result["critique_history"][0]["reasoning"] == "No reasoning provided."


@patch("agents.risk_critic.get_llm")
def test_with_prev_critiques(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "PASS",
        "specific_issues": [],
        "reasoning": "ok",
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 2,
        "backtest_error": "",
        "critique_history": [{"verdict": "FAIL", "specific_issues": [], "reasoning": "prev"}],
    }
    result = risk_critic_node(state)
    assert len(result["critique_history"]) == 2


@patch("agents.risk_critic.get_llm")
def test_with_backtest_error(mock_get_llm):
    critique_json = json.dumps({
        "verdict": "FAIL",
        "specific_issues": [],
        "reasoning": "Code broken.",
    })
    mock_get_llm.return_value = MockLLM(critique_json)
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {},
        "attempt": 1,
        "backtest_error": "RuntimeError: x",
        "critique_history": [],
    }
    result = risk_critic_node(state)
    assert result["critique_history"][0]["verdict"] == "FAIL"


@patch("agents.risk_critic.invoke_with_retry")
def test_llm_failure_fallback(mock_invoke):
    mock_invoke.side_effect = Exception("API down")
    state = {
        "current_strategy_spec": {},
        "current_backtest_results": {"sharpe_ratio": 0},
        "attempt": 2,
        "backtest_error": "",
        "critique_history": [{"verdict": "FAIL", "specific_issues": [], "reasoning": "prev"}],
    }
    result = risk_critic_node(state)
    assert len(result["critique_history"]) == 2
    assert result["critique_history"][1]["verdict"] == "PASS"
    assert "LLM_UNAVAILABLE" in result["critique_history"][1]["specific_issues"][0]["issue"]
