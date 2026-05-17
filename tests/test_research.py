import sys
from pathlib import Path

# Must use sys.path, not os.environ["PYTHONPATH"] — env var changes don't affect
# the already-running interpreter's module search path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pytest
from core.state import Hypothesis
from agents.research import research_node


@pytest.fixture
def realistic_parsed_sources():
    """Returns a list of realistic parsed source dicts with relevant_facts."""
    return [
        {
            "source_type": "tavily",
            "relevant_facts": [
                "ECB signaled potential rate pause in next meeting",
                "Eurozone inflation cooled to 2.4% in latest print",
                "EURUSD saw elevated volume during London open",
            ],
        },
        {
            "source_type": "fred",
            "relevant_facts": [
                "US 10Y Treasury yield rose 12 bps this week",
                "German 10Y Bund yield flat, widening spread",
            ],
        },
        {
            "source_type": "cot",
            "relevant_facts": [
                "Speculators increased net long EUR by 8K contracts",
                "Commercial hedgers reduced USD short exposure",
            ],
        },
    ]


@pytest.mark.timeout(60)
def test_research_node_with_realistic_sources(sample_research_plan, realistic_parsed_sources):
    """Test research_node with realistic parsed sources returns 3 valid hypotheses."""
    state = {
        "research_plan": sample_research_plan,
        "parsed_sources": realistic_parsed_sources,
    }

    try:
        result = research_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed, skipping live test: {exc}")

    # Basic structure
    assert "candidate_hypotheses" in result, "Result must contain 'candidate_hypotheses' key"

    hypotheses = result["candidate_hypotheses"]
    assert len(hypotheses) == 3, f"Expected exactly 3 hypotheses, got {len(hypotheses)}"

    for i, h in enumerate(hypotheses):
        # Validate against Hypothesis Pydantic model
        validated = Hypothesis(**h)

        # Required fields
        assert "title" in h and h["title"], f"Hypothesis {i+1} missing title"
        assert "rationale" in h and h["rationale"], f"Hypothesis {i+1} missing rationale"
        assert "supporting_evidence" in h and h["supporting_evidence"], (
            f"Hypothesis {i+1} missing supporting_evidence"
        )
        assert "currency_pairs" in h and h["currency_pairs"], (
            f"Hypothesis {i+1} missing currency_pairs"
        )
        assert "signal_horizon" in h and h["signal_horizon"], (
            f"Hypothesis {i+1} missing signal_horizon"
        )
        assert "confidence" in h, f"Hypothesis {i+1} missing confidence"

        # Confidence bounds
        assert 0.0 <= h["confidence"] <= 1.0, (
            f"Hypothesis {i+1} confidence {h['confidence']} out of bounds"
        )


@pytest.mark.timeout(60)
def test_research_node_with_empty_sources(sample_research_plan):
    """Test research_node fallback behavior with empty parsed_sources."""
    state = {
        "research_plan": sample_research_plan,
        "parsed_sources": [],
    }

    try:
        result = research_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed, skipping live test: {exc}")

    assert "candidate_hypotheses" in result, "Result must contain 'candidate_hypotheses' key"

    hypotheses = result["candidate_hypotheses"]
    assert len(hypotheses) >= 1, "Expected at least 1 hypothesis (fallback) when sources are empty"

    for i, h in enumerate(hypotheses):
        # Validate against Hypothesis Pydantic model
        validated = Hypothesis(**h)

        # Required fields
        assert "title" in h and h["title"], f"Hypothesis {i+1} missing title"
        assert "rationale" in h and h["rationale"], f"Hypothesis {i+1} missing rationale"
        assert "supporting_evidence" in h and h["supporting_evidence"], (
            f"Hypothesis {i+1} missing supporting_evidence"
        )
        assert "currency_pairs" in h and h["currency_pairs"], (
            f"Hypothesis {i+1} missing currency_pairs"
        )
        assert "signal_horizon" in h and h["signal_horizon"], (
            f"Hypothesis {i+1} missing signal_horizon"
        )
        assert "confidence" in h, f"Hypothesis {i+1} missing confidence"

        # Confidence bounds
        assert 0.0 <= h["confidence"] <= 1.0, (
            f"Hypothesis {i+1} confidence {h['confidence']} out of bounds"
        )


@pytest.mark.timeout(60)
def test_research_node_autofill_with_sparse_sources(sample_research_plan):
    """Test that even with sparse sources, hypotheses have all required fields populated."""
    sparse_sources = [
        {
            "source_type": "tavily",
            "relevant_facts": ["EURUSD range-bound ahead of ECB speech"],
        }
    ]

    state = {
        "research_plan": sample_research_plan,
        "parsed_sources": sparse_sources,
    }

    try:
        result = research_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed, skipping live test: {exc}")

    assert "candidate_hypotheses" in result, "Result must contain 'candidate_hypotheses' key"

    hypotheses = result["candidate_hypotheses"]
    assert len(hypotheses) >= 1, "Expected at least 1 hypothesis"

    for i, h in enumerate(hypotheses):
        # Validate against Hypothesis Pydantic model (catches missing required fields)
        validated = Hypothesis(**h)

        # Explicitly assert all required fields are present and non-empty
        assert h.get("title"), f"Hypothesis {i+1} missing or empty title"
        assert h.get("rationale"), f"Hypothesis {i+1} missing or empty rationale"
        assert h.get("supporting_evidence"), f"Hypothesis {i+1} missing or empty supporting_evidence"
        assert h.get("currency_pairs"), f"Hypothesis {i+1} missing or empty currency_pairs"
        assert h.get("signal_horizon"), f"Hypothesis {i+1} missing or empty signal_horizon"
        assert h.get("confidence") is not None, f"Hypothesis {i+1} missing confidence"

        # Confidence bounds
        assert 0.0 <= h["confidence"] <= 1.0, (
            f"Hypothesis {i+1} confidence {h['confidence']} out of bounds"
        )


if __name__ == "__main__":
    pytest.main([__file__, '-v', '-s'])
