"""Mocked unit tests for agents.planner."""

import json
from unittest.mock import patch

import pytest

from agents.planner import planner_node
from core.state import ResearchPlan


class MockResponse:
    def __init__(self, content: str):
        self.content = content


class MockLLM:
    def __init__(self, response_content: str):
        self._response = MockResponse(response_content)

    def invoke(self, messages):
        return self._response


@patch("agents.planner.get_llm")
def test_planner_node_success(mock_get_llm):
    plan_json = json.dumps({
        "theme": "EURUSD momentum",
        "target_pairs": ["EURUSD"],
        "preferred_horizon": "intraday",
        "risk_constraints": {"max_drawdown_pct": 5.0},
        "session_preferences": {"primary": "London"},
        "strategy_type_hint": "momentum",
        "data_sources_needed": ["tavily", "fx_data"],
        "num_hypotheses_requested": 3,
    })
    mock_get_llm.return_value = MockLLM(plan_json)
    state = {"raw_query": "I want EURUSD momentum strategies"}
    result = planner_node(state)
    plan = result["research_plan"]
    assert plan["theme"] == "EURUSD momentum"
    assert plan["target_pairs"] == ["EURUSD"]
    assert plan["num_hypotheses_requested"] == 3
    # Validate against Pydantic model
    ResearchPlan(**plan)


@patch("agents.planner.get_llm")
def test_planner_node_with_markdown_fences(mock_get_llm):
    plan_json = json.dumps({
        "theme": "GBPUSD carry",
        "target_pairs": ["GBPUSD"],
        "preferred_horizon": "daily",
        "risk_constraints": {},
        "session_preferences": {},
        "strategy_type_hint": "carry",
        "data_sources_needed": ["tavily"],
        "num_hypotheses_requested": 2,
    })
    mock_get_llm.return_value = MockLLM(f"```json\n{plan_json}\n```")
    state = {"raw_query": "GBPUSD carry trade"}
    result = planner_node(state)
    plan = result["research_plan"]
    assert plan["theme"] == "GBPUSD carry"
    ResearchPlan(**plan)


# ── Validation paths ──────────────────────────────────────────────

@patch("agents.planner.get_llm")
def test_planner_node_unsupported_currency(mock_get_llm):
    plan_json = json.dumps({
        "theme": "AUDNZD momentum",
        "target_pairs": ["AUDNZD"],
        "preferred_horizon": "intraday",
        "risk_constraints": {},
        "session_preferences": {},
        "strategy_type_hint": "momentum",
        "data_sources_needed": ["tavily"],
        "num_hypotheses_requested": 3,
    })
    mock_get_llm.return_value = MockLLM(plan_json)
    state = {"raw_query": "AUDNZD strategy"}
    result = planner_node(state)
    assert "validation_error" in result
    assert "out of scope" in result["validation_error"]
    assert result["pipeline_stopped"] is True


@patch("agents.planner.get_llm")
def test_planner_node_vague_query(mock_get_llm):
    plan_json = json.dumps({
        "theme": "fx",
        "target_pairs": [],
        "preferred_horizon": "",
        "risk_constraints": {},
        "session_preferences": {},
        "strategy_type_hint": "",
        "data_sources_needed": [],
        "num_hypotheses_requested": 3,
    })
    mock_get_llm.return_value = MockLLM(plan_json)
    state = {"raw_query": "fx"}
    result = planner_node(state)
    assert "validation_error" in result
    assert "too vague" in result["validation_error"]
    assert result["pipeline_stopped"] is True


@patch("agents.planner.invoke_with_retry")
def test_planner_node_llm_failure(mock_invoke):
    mock_invoke.side_effect = Exception("API down")
    state = {"raw_query": "EURUSD momentum"}
    result = planner_node(state)
    assert "pipeline_stopped" in result
    assert "Planner LLM unavailable" in result["validation_error"]


def test_extract_currencies_from_pairs_nonstandard():
    from agents.planner import _extract_currencies_from_pairs
    # Non-6-char pair should fall back to keyword search
    result = _extract_currencies_from_pairs(["USDEURJPY"])
    assert "EUR" in result
    assert "JPY" in result
    assert "USD" in result
