"""Mocked unit tests for agents.source_parser."""

import json
from unittest.mock import patch

import pytest

from agents.source_parser import source_parser_node, _parse_single


class MockResponse:
    def __init__(self, content: str):
        self.content = content


class MockLLM:
    def __init__(self, response_content: str):
        self._response = MockResponse(response_content)

    def invoke(self, messages):
        return self._response


# ── source_parser_node ────────────────────────────────────────────

@patch("agents.source_parser.get_llm")
@patch("agents.source_parser.get_recent_fx_summary")
@patch("agents.source_parser.get_vix_summary")
@patch("agents.source_parser.get_macro_summary_for_currencies")
@patch("agents.source_parser.get_cot_for_currencies")
@patch("agents.source_parser.search_macro_context")
@patch("agents.source_parser.search_fx_papers")
def test_all_sources(
    mock_arxiv, mock_tavily, mock_cot, mock_fred, mock_vix, mock_fx, mock_get_llm
):
    mock_fx.return_value = "FX summary"
    mock_vix.return_value = "VIX summary"
    mock_fred.return_value = "FRED summary"
    mock_cot.return_value = "COT summary"
    mock_tavily.return_value = "Tavily summary"
    mock_arxiv.return_value = "arXiv summary"
    mock_get_llm.return_value = MockLLM(json.dumps({"relevant_facts": ["fact1"]}))

    state = {
        "research_plan": {
            "theme": "EURUSD momentum",
            "data_sources_needed": ["fx_data", "fred_data", "cot_data", "tavily", "arxiv"],
        },
        "data_request": {
            "fx_tickers": ["EURUSD=X"],
            "cot_currencies": ["EUR", "USD"],
            "tavily_queries": ["EURUSD outlook"],
            "arxiv_queries": ["FX momentum"],
        },
    }
    result = source_parser_node(state)
    sources = result["parsed_sources"]
    assert len(sources) == 5
    source_types = {s["source_type"] for s in sources}
    assert source_types == {"fx_data", "fred_data", "cot_data", "tavily", "arxiv"}


@patch("agents.source_parser.get_recent_fx_summary")
@patch("agents.source_parser.get_vix_summary")
def test_fx_data_only(mock_vix, mock_fx):
    mock_fx.return_value = "FX"
    mock_vix.return_value = "VIX"
    state = {
        "research_plan": {
            "theme": "test",
            "data_sources_needed": ["fx_data"],
        },
        "data_request": {"fx_tickers": ["EURUSD=X"]},
    }
    result = source_parser_node(state)
    assert len(result["parsed_sources"]) == 1
    assert result["parsed_sources"][0]["source_type"] == "fx_data"


@patch("agents.source_parser.get_llm")
@patch("agents.source_parser.search_macro_context")
def test_tavily_llm_parse(mock_tavily, mock_get_llm):
    mock_tavily.return_value = "Web search results"
    mock_get_llm.return_value = MockLLM(json.dumps({"relevant_facts": ["f1", "f2"]}))
    state = {
        "research_plan": {"theme": "test", "data_sources_needed": ["tavily"]},
        "data_request": {"tavily_queries": ["q"]},
    }
    result = source_parser_node(state)
    assert result["parsed_sources"][0]["source_type"] == "tavily"
    assert len(result["parsed_sources"][0]["relevant_facts"]) == 2


@patch("agents.source_parser.get_recent_fx_summary")
@patch("agents.source_parser.get_vix_summary")
def test_structured_pass_through(mock_vix, mock_fx):
    mock_fx.return_value = "FX line1\nFX line2\n\n"
    mock_vix.return_value = ""
    state = {
        "research_plan": {"theme": "test", "data_sources_needed": ["fx_data"]},
        "data_request": {"fx_tickers": ["EURUSD=X"]},
    }
    result = source_parser_node(state)
    facts = result["parsed_sources"][0]["relevant_facts"]
    assert "FX line1" in facts
    assert "FX line2" in facts


@patch("agents.source_parser.get_recent_fx_summary")
@patch("agents.source_parser.get_vix_summary")
def test_tool_exception(mock_vix, mock_fx):
    mock_fx.side_effect = Exception("API down")
    mock_vix.return_value = ""
    state = {
        "research_plan": {"theme": "test", "data_sources_needed": ["fx_data"]},
        "data_request": {"fx_tickers": ["EURUSD=X"]},
    }
    result = source_parser_node(state)
    # Error lines are filtered out during structured parsing, so facts may be empty
    facts = result["parsed_sources"][0]["relevant_facts"]
    assert len(facts) == 0 or "Error fetching" in facts[0]


@patch("agents.source_parser.get_llm")
@patch("agents.source_parser.search_macro_context")
def test_parse_exception(mock_tavily, mock_get_llm):
    mock_tavily.return_value = "web text"
    mock_get_llm.return_value = MockLLM("not valid json")
    state = {
        "research_plan": {"theme": "test", "data_sources_needed": ["tavily"]},
        "data_request": {"tavily_queries": ["q"]},
    }
    result = source_parser_node(state)
    assert "Parsing failed" in result["parsed_sources"][0]["relevant_facts"][0]


@patch("agents.source_parser.get_recent_fx_summary")
@patch("agents.source_parser.get_vix_summary")
def test_facts_capped_at_50(mock_vix, mock_fx):
    mock_fx.return_value = "\n".join(f"line{i}" for i in range(100))
    mock_vix.return_value = ""
    state = {
        "research_plan": {"theme": "test", "data_sources_needed": ["fx_data"]},
        "data_request": {"fx_tickers": ["EURUSD=X"]},
    }
    result = source_parser_node(state)
    assert len(result["parsed_sources"][0]["relevant_facts"]) == 50


def test_empty_sources_needed():
    state = {
        "research_plan": {"theme": "test", "data_sources_needed": []},
        "data_request": {},
    }
    result = source_parser_node(state)
    assert result["parsed_sources"] == []


# ── _parse_single ─────────────────────────────────────────────────

@patch("agents.source_parser.get_llm")
def test_parse_single_returns_structured(mock_get_llm):
    mock_get_llm.return_value = MockLLM(json.dumps({"relevant_facts": ["f1"]}))
    result = _parse_single("theme", "tavily", "raw")
    assert result["source_type"] == "tavily"
    assert result["relevant_facts"] == ["f1"]


@patch("agents.source_parser._parse_single")
@patch("agents.source_parser.search_macro_context")
def test_parse_loop_exception(mock_tavily, mock_parse_single):
    mock_tavily.return_value = "web text"
    mock_parse_single.side_effect = Exception("parse boom")
    state = {
        "research_plan": {"theme": "test", "data_sources_needed": ["tavily"]},
        "data_request": {"tavily_queries": ["q"]},
    }
    result = source_parser_node(state)
    assert "Parsing failed" in result["parsed_sources"][0]["relevant_facts"][0]
