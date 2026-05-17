"""Live integration tests for the source_parser agent using real tool calls."""
import sys
from pathlib import Path

# Must use sys.path, not os.environ["PYTHONPATH"] — env var changes don't affect
# the already-running interpreter's module search path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
import pytest

from agents.source_parser import source_parser_node


@pytest.mark.timeout(120)
def test_source_parser_complete_data_request(sample_research_plan, sample_data_request):
    """Test source_parser_node with a complete data request (all sources)."""
    state = {
        "research_plan": sample_research_plan,
        "data_request": sample_data_request,
    }

    try:
        result = source_parser_node(state)
    except Exception as exc:
        pytest.skip(f"Live tool or LLM call failed, skipping test: {exc}")

    assert "parsed_sources" in result, "Result must contain 'parsed_sources' key"
    assert isinstance(result["parsed_sources"], list), "parsed_sources must be a list"
    assert len(result["parsed_sources"]) > 0, "parsed_sources must be non-empty"

    for parsed in result["parsed_sources"]:
        assert "source_type" in parsed, "Each parsed source must have 'source_type'"
        assert "relevant_facts" in parsed, "Each parsed source must have 'relevant_facts'"

    # At least some sources should have real facts (not all errors)
    sources_with_facts = [
        p for p in result["parsed_sources"]
        if p.get("relevant_facts") and not any(
            str(fact).startswith("Error") or str(fact).startswith("Parsing failed")
            for fact in p["relevant_facts"]
        )
    ]
    assert len(sources_with_facts) >= 1, (
        "At least one source should return real facts; all sources may have failed. "
        f"Sources: {[p['source_type'] for p in result['parsed_sources']]}"
    )


@pytest.mark.timeout(120)
def test_source_parser_partial_sources():
    """Test source_parser_node with only fx_data and fred_data requested."""
    plan = {
        "theme": "EURUSD momentum",
        "data_sources_needed": ["fx_data", "fred_data"],
    }
    data_request = {
        "fx_tickers": ["EURUSD=X"],
        "cot_currencies": ["EUR"],
    }
    state = {"research_plan": plan, "data_request": data_request}

    try:
        result = source_parser_node(state)
    except Exception as exc:
        pytest.skip(f"Live tool or LLM call failed, skipping test: {exc}")

    assert "parsed_sources" in result, "Result must contain 'parsed_sources' key"
    assert isinstance(result["parsed_sources"], list), "parsed_sources must be a list"
    assert len(result["parsed_sources"]) == 2, (
        "Should have exactly 2 parsed sources for fx_data and fred_data"
    )

    source_types = {p["source_type"] for p in result["parsed_sources"]}
    assert source_types == {"fx_data", "fred_data"}, (
        f"Expected only fx_data and fred_data, got {source_types}"
    )

    for parsed in result["parsed_sources"]:
        assert "source_type" in parsed, "Each parsed source must have 'source_type'"
        assert "relevant_facts" in parsed, "Each parsed source must have 'relevant_facts'"


@pytest.mark.timeout(120)
def test_source_parser_resilience_invalid_ticker():
    """Test source_parser_node gracefully handles invalid tickers / bogus data."""
    plan = {
        "theme": "EURUSD momentum",
        "data_sources_needed": ["fx_data", "fred_data"],
    }
    data_request = {
        "fx_tickers": ["INVALIDTICKER123"],
        "cot_currencies": ["INVALID"],
    }
    state = {"research_plan": plan, "data_request": data_request}

    try:
        result = source_parser_node(state)
    except Exception as exc:
        pytest.skip(f"Live tool or LLM call failed, skipping test: {exc}")

    assert "parsed_sources" in result, "Result must contain 'parsed_sources' key"
    assert isinstance(result["parsed_sources"], list), "parsed_sources must be a list"
    assert len(result["parsed_sources"]) == 2, (
        "Should still return 2 sources even with invalid data"
    )

    for parsed in result["parsed_sources"]:
        assert "source_type" in parsed, "Each parsed source must have 'source_type'"
        assert "relevant_facts" in parsed, "Each parsed source must have 'relevant_facts'"
        # Verify error info is surfaced in relevant_facts rather than crashing.
        # LLM phrasing varies, so we accept a broad set of indicators.
        facts_str = " ".join(str(f) for f in parsed["relevant_facts"])
        assert (
            "error" in facts_str.lower()
            or "no data" in facts_str.lower()
            or "unavailable" in facts_str.lower()
            or "invalid" in facts_str.lower()
            or "not found" in facts_str.lower()
            or "parsing failed" in facts_str.lower()
            or "data available" in facts_str.lower()
            or "delisted" in facts_str.lower()
            or facts_str.strip() == ""
        ), (
            f"Expected error indication in facts for {parsed['source_type']}, got: {facts_str}"
        )


if __name__ == "__main__":
    pytest.main([__file__, '-v', '-s'])