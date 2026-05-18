"""Mocked unit tests for agents.research."""

import json
from unittest.mock import patch

import pytest

from agents.research import research_node


class MockResponse:
    def __init__(self, content: str):
        self.content = content


class MockLLM:
    def __init__(self, response_content: str):
        self._response = MockResponse(response_content)

    def invoke(self, messages):
        return self._response


@patch("agents.research.get_llm")
def test_research_node_success(mock_get_llm):
    response = json.dumps({
        "hypotheses": [
            {
                "title": "Momentum Breakout",
                "rationale": "Strong directional move",
                "supporting_evidence": ["Volume spike"],
                "currency_pairs": ["EURUSD"],
                "signal_horizon": "hours",
                "confidence": 0.8,
            }
        ]
    })
    mock_get_llm.return_value = MockLLM(response)
    state = {
        "research_plan": {
            "theme": "momentum",
            "target_pairs": ["EURUSD"],
            "preferred_horizon": "hours",
            "num_hypotheses_requested": 3,
        },
        "parsed_sources": [],
    }
    result = research_node(state)
    hyps = result["candidate_hypotheses"]
    assert len(hyps) == 1
    assert hyps[0]["title"] == "Momentum Breakout"


@patch("agents.research.get_llm")
def test_research_node_backfills_missing_fields(mock_get_llm):
    response = json.dumps({
        "hypotheses": [
            {
                "title": "Incomplete",
                # missing rationale, evidence, pairs, horizon, confidence
            }
        ]
    })
    mock_get_llm.return_value = MockLLM(response)
    state = {
        "research_plan": {
            "theme": "test",
            "target_pairs": ["GBPUSD"],
            "preferred_horizon": "daily",
            "num_hypotheses_requested": 3,
        },
        "parsed_sources": [],
    }
    result = research_node(state)
    hyp = result["candidate_hypotheses"][0]
    assert hyp["rationale"] == "No rationale provided by model."
    assert hyp["supporting_evidence"] == ["No evidence provided."]
    assert hyp["currency_pairs"] == ["GBPUSD"]
    assert hyp["signal_horizon"] == "daily"
    assert hyp["confidence"] == 0.5


@patch("agents.research.get_llm")
def test_research_node_skips_invalid_hypothesis(mock_get_llm):
    response = json.dumps({
        "hypotheses": [
            {"title": "Valid", "rationale": "ok", "supporting_evidence": ["e"],
             "currency_pairs": ["EURUSD"], "signal_horizon": "hours", "confidence": 0.5},
            {"rationale": "Missing title", "supporting_evidence": ["e"],
             "currency_pairs": ["EURUSD"], "signal_horizon": "hours", "confidence": 0.5},
        ]
    })
    mock_get_llm.return_value = MockLLM(response)
    state = {
        "research_plan": {
            "theme": "test",
            "target_pairs": ["EURUSD"],
            "preferred_horizon": "hours",
            "num_hypotheses_requested": 3,
        },
        "parsed_sources": [],
    }
    result = research_node(state)
    assert len(result["candidate_hypotheses"]) == 1
    assert result["candidate_hypotheses"][0]["title"] == "Valid"


@patch("agents.research.get_llm")
def test_research_node_fallback_empty(mock_get_llm):
    response = json.dumps({"hypotheses": []})
    mock_get_llm.return_value = MockLLM(response)
    state = {
        "research_plan": {
            "theme": "test",
            "target_pairs": ["EURUSD"],
            "preferred_horizon": "hours",
            "num_hypotheses_requested": 3,
        },
        "parsed_sources": [],
    }
    result = research_node(state)
    hyps = result["candidate_hypotheses"]
    assert len(hyps) == 1
    assert hyps[0]["title"] == "Fallback Momentum Strategy"


@patch("agents.research.invoke_with_retry")
def test_research_node_llm_failure(mock_invoke):
    mock_invoke.side_effect = Exception("API down")
    state = {
        "research_plan": {
            "theme": "test",
            "target_pairs": ["EURUSD"],
            "preferred_horizon": "hours",
            "num_hypotheses_requested": 3,
        },
        "parsed_sources": [],
    }
    result = research_node(state)
    assert len(result["candidate_hypotheses"]) == 1
    assert "Fallback Research Hypothesis" in result["candidate_hypotheses"][0]["title"]


@patch("agents.research.get_llm")
def test_research_node_with_parsed_sources(mock_get_llm):
    response = json.dumps({
        "hypotheses": [
            {
                "title": "Momentum",
                "rationale": "Strong move",
                "supporting_evidence": ["Vol"],
                "currency_pairs": ["EURUSD"],
                "signal_horizon": "hours",
                "confidence": 0.8,
            }
        ]
    })
    mock_get_llm.return_value = MockLLM(response)
    state = {
        "research_plan": {
            "theme": "momentum",
            "target_pairs": ["EURUSD"],
            "preferred_horizon": "hours",
            "num_hypotheses_requested": 3,
        },
        "parsed_sources": [
            {"source_type": "fx_data", "relevant_facts": ["EURUSD up 1%", "Volume high"]},
            {"source_type": "tavily", "relevant_facts": ["Fed hawkish"]},
        ],
    }
    result = research_node(state)
    assert len(result["candidate_hypotheses"]) == 1
