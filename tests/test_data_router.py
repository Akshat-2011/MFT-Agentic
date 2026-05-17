"""Tests for agents.data_router — deterministic routing with no LLM calls."""

import pytest
from pydantic import ValidationError

from agents.data_router import (
    _extract_currencies,
    _build_fx_tickers,
    _build_fred_series,
    _build_cot_currencies,
    _build_tavily_queries,
    _build_arxiv_queries,
    data_router_node,
    DEFAULT_PAIRS,
    FX_SUFFIX,
    FRED_SERIES_MAP,
    COT_CODES_MAP,
)
from core.state import DataRequest


# ============================================================================
# Internal helper tests
# ============================================================================

class TestExtractCurrencies:
    def test_standard_pair(self):
        assert _extract_currencies(["EURUSD"]) == ["EUR", "USD"]

    def test_multiple_pairs(self):
        result = _extract_currencies(["EURUSD", "GBPJPY"])
        assert result == ["EUR", "GBP", "JPY", "USD"]

    def test_usdjpy_only(self):
        assert _extract_currencies(["USDJPY"]) == ["JPY", "USD"]

    def test_mixed_case(self):
        assert _extract_currencies(["eurusd", "EurUsd", "GBPusd"]) == ["EUR", "GBP", "USD"]

    def test_removes_fx_suffix_and_slash(self):
        assert _extract_currencies(["EURUSD=X", "EUR/USD"]) == ["EUR", "USD"]

    def test_nonstandard_pair_fallback(self):
        """Non-6-char pairs fall back to keyword search in known currencies."""
        assert _extract_currencies(["USDEURJPY"]) == ["EUR", "JPY", "USD"]

    def test_empty_list(self):
        assert _extract_currencies([]) == []


class TestBuildFxTickers:
    def test_appends_suffix(self):
        assert _build_fx_tickers(["EURUSD"]) == ["EURUSD=X"]

    def test_multiple_pairs(self):
        result = _build_fx_tickers(["EURUSD", "GBPUSD", "USDJPY"])
        assert result == ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]

    def test_normalizes_case_and_removes_suffix(self):
        assert _build_fx_tickers(["eurusd", "EURUSD=X"]) == ["EURUSD=X", "EURUSD=X"]

    def test_empty_list(self):
        assert _build_fx_tickers([]) == []


class TestBuildFredSeries:
    def test_all_majors(self):
        currencies = ["EUR", "GBP", "JPY", "USD"]
        result = _build_fred_series(currencies)
        assert result == [
            FRED_SERIES_MAP["EUR"],
            FRED_SERIES_MAP["GBP"],
            FRED_SERIES_MAP["JPY"],
            FRED_SERIES_MAP["USD"],
        ]

    def test_unknown_currency_ignored(self):
        assert _build_fred_series(["XYZ"]) == []

    def test_mixed_known_and_unknown(self):
        result = _build_fred_series(["USD", "XYZ", "EUR"])
        assert result == [FRED_SERIES_MAP["USD"], FRED_SERIES_MAP["EUR"]]

    def test_case_insensitive(self):
        assert _build_fred_series(["usd", "Eur"]) == [
            FRED_SERIES_MAP["USD"],
            FRED_SERIES_MAP["EUR"],
        ]


class TestBuildCotCurrencies:
    def test_all_majors(self):
        currencies = ["EUR", "GBP", "JPY", "USD"]
        result = _build_cot_currencies(currencies)
        assert result == currencies

    def test_unknown_currency_filtered(self):
        assert _build_cot_currencies(["XYZ"]) == []

    def test_case_insensitive(self):
        assert _build_cot_currencies(["eur", "GBP"]) == ["eur", "GBP"]


class TestBuildTavilyQueries:
    def test_with_pairs(self):
        queries = _build_tavily_queries("carry trade", ["USDJPY"])
        assert queries == [
            "carry trade FX trading strategy",
            "USDJPY macro outlook central bank policy",
        ]

    def test_empty_pairs(self):
        queries = _build_tavily_queries("momentum", [])
        assert queries == ["momentum FX trading strategy"]


class TestBuildArxivQueries:
    def test_with_pairs(self):
        queries = _build_arxiv_queries("mean reversion", ["EURUSD"])
        assert queries == [
            "mean reversion",
            "foreign exchange EURUSD quantitative strategy",
        ]

    def test_empty_pairs(self):
        queries = _build_arxiv_queries("trend following", [])
        assert queries == ["trend following"]


# ============================================================================
# data_router_node integration tests
# ============================================================================

class TestDataRouterNodeCompletePlan:
    def test_complete_research_plan(self):
        state = {
            "research_plan": {
                "theme": "carry trade analysis",
                "target_pairs": ["EURUSD", "GBPUSD", "USDJPY"],
                "data_sources_needed": ["tavily", "arxiv", "fx_data", "fred_data", "cot_data"],
            }
        }
        result = data_router_node(state)

        assert "data_request" in result
        data_req = result["data_request"]

        # Validate against DataRequest model
        validated = DataRequest.model_validate(data_req)

        # FX tickers
        assert validated.fx_tickers == [
            "EURUSD=X",
            "GBPUSD=X",
            "USDJPY=X",
        ]

        # FRED series (sorted by currency)
        assert validated.fred_series == [
            FRED_SERIES_MAP["EUR"],
            FRED_SERIES_MAP["GBP"],
            FRED_SERIES_MAP["JPY"],
            FRED_SERIES_MAP["USD"],
        ]

        # COT currencies
        assert validated.cot_currencies == ["EUR", "GBP", "JPY", "USD"]

        # Queries
        assert validated.tavily_queries == [
            "carry trade analysis FX trading strategy",
            "EURUSD GBPUSD USDJPY macro outlook central bank policy",
        ]
        assert validated.arxiv_queries == [
            "carry trade analysis",
            "foreign exchange EURUSD GBPUSD USDJPY quantitative strategy",
        ]


class TestDataRouterNodePairCombinations:
    def test_usdjpy_only(self):
        state = {
            "research_plan": {
                "theme": "jpy analysis",
                "target_pairs": ["USDJPY"],
                "data_sources_needed": ["fx_data", "fred_data", "cot_data"],
            }
        }
        result = data_router_node(state)
        validated = DataRequest.model_validate(result["data_request"])

        assert validated.fx_tickers == ["USDJPY=X"]
        assert validated.fred_series == [
            FRED_SERIES_MAP["JPY"],
            FRED_SERIES_MAP["USD"],
        ]
        assert validated.cot_currencies == ["JPY", "USD"]

    def test_multiple_pairs(self):
        state = {
            "research_plan": {
                "theme": "multi-pair",
                "target_pairs": ["EURUSD", "GBPUSD", "USDJPY"],
                "data_sources_needed": ["fx_data", "fred_data", "cot_data"],
            }
        }
        result = data_router_node(state)
        validated = DataRequest.model_validate(result["data_request"])

        assert validated.fx_tickers == ["EURUSD=X", "GBPUSD=X", "USDJPY=X"]
        assert set(validated.fred_series) == {
            FRED_SERIES_MAP["EUR"],
            FRED_SERIES_MAP["GBP"],
            FRED_SERIES_MAP["JPY"],
            FRED_SERIES_MAP["USD"],
        }
        assert validated.cot_currencies == ["EUR", "GBP", "JPY", "USD"]


class TestDataRouterNodePartialSources:
    def test_fx_and_fred_only(self):
        state = {
            "research_plan": {
                "theme": "rates",
                "target_pairs": ["EURUSD"],
                "data_sources_needed": ["fx_data", "fred_data"],
            }
        }
        result = data_router_node(state)
        validated = DataRequest.model_validate(result["data_request"])

        assert validated.fx_tickers == ["EURUSD=X"]
        assert validated.fred_series == [
            FRED_SERIES_MAP["EUR"],
            FRED_SERIES_MAP["USD"],
        ]
        assert validated.cot_currencies == []
        assert validated.tavily_queries == []
        assert validated.arxiv_queries == []

    def test_tavily_only(self):
        state = {
            "research_plan": {
                "theme": "macro",
                "target_pairs": ["GBPUSD"],
                "data_sources_needed": ["tavily"],
            }
        }
        result = data_router_node(state)
        validated = DataRequest.model_validate(result["data_request"])

        assert validated.fx_tickers == []
        assert validated.fred_series == []
        assert validated.cot_currencies == []
        assert validated.tavily_queries != []
        assert validated.arxiv_queries == []


class TestDataRouterNodeEdgeCases:
    def test_empty_target_pairs_fallback_to_defaults(self):
        state = {
            "research_plan": {
                "theme": "default",
                "target_pairs": [],
                "data_sources_needed": ["fx_data", "fred_data", "cot_data"],
            }
        }
        result = data_router_node(state)
        validated = DataRequest.model_validate(result["data_request"])

        assert validated.fx_tickers == [f"{p}{FX_SUFFIX}" for p in DEFAULT_PAIRS]
        assert validated.fred_series == [
            FRED_SERIES_MAP["EUR"],
            FRED_SERIES_MAP["GBP"],
            FRED_SERIES_MAP["JPY"],
            FRED_SERIES_MAP["USD"],
        ]
        assert validated.cot_currencies == ["EUR", "GBP", "JPY", "USD"]

    def test_mixed_case_pairs(self):
        state = {
            "research_plan": {
                "theme": "case test",
                "target_pairs": ["eurusd", "EurUsd", "GBPusd"],
                "data_sources_needed": ["fx_data", "fred_data", "cot_data"],
            }
        }
        result = data_router_node(state)
        validated = DataRequest.model_validate(result["data_request"])

        assert validated.fx_tickers == ["EURUSD=X", "EURUSD=X", "GBPUSD=X"]
        assert set(validated.fred_series) == {
            FRED_SERIES_MAP["EUR"],
            FRED_SERIES_MAP["GBP"],
            FRED_SERIES_MAP["USD"],
        }
        assert validated.cot_currencies == ["EUR", "GBP", "USD"]

    def test_missing_research_plan_key(self):
        """State missing 'research_plan' should still return a valid (empty-ish) DataRequest."""
        result = data_router_node({})
        validated = DataRequest.model_validate(result["data_request"])

        assert validated.fx_tickers == [f"{p}{FX_SUFFIX}" for p in DEFAULT_PAIRS]
        assert validated.fred_series != []
        assert validated.cot_currencies != []
        assert validated.tavily_queries != []
        assert validated.arxiv_queries != []

if __name__ == "__main__":
    pytest.main([__file__, '-v', '-s'])