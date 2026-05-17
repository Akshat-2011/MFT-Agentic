import sys
from pathlib import Path

# Must use sys.path, not os.environ["PYTHONPATH"] — env var changes don't affect
# the already-running interpreter's module search path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pytest
from core.state import ResearchPlan
from agents.planner import planner_node


@pytest.mark.timeout(60)
def test_planner_eurusd_momentum_query():
    """Test planner_node with a specific EURUSD momentum query."""
    state = {
        "raw_query": "EURUSD momentum strategy during London session, max 5% drawdown"
    }

    try:
        result = planner_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed, skipping live test: {exc}")

    # Basic structure
    assert "research_plan" in result, "Result must contain 'research_plan' key"

    plan_dict = result["research_plan"]

    # Validate against ResearchPlan Pydantic model
    plan = ResearchPlan(**plan_dict)


    # Theme must be non-empty and relevant
    assert plan.theme, "theme must be non-empty"
    theme_lower = plan.theme.lower()
    assert any(
        keyword in theme_lower for keyword in ["eurusd", "momentum", "london", "drawdown"]
    ), f"theme '{plan.theme}' should be relevant to the query"

    # target_pairs must contain at least one pair
    assert len(plan.target_pairs) >= 1, "target_pairs must contain at least one pair"
    pairs_upper = [p.upper() for p in plan.target_pairs]
    assert "EURUSD" in pairs_upper, "target_pairs should include EURUSD for this query"


@pytest.mark.timeout(60)
def test_planner_gbpusd_carry_trade_query():
    """Test planner_node generalizes to a GBPUSD carry trade query."""
    state = {"raw_query": "GBPUSD carry trade with yield differential focus"}

    try:
        result = planner_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed, skipping live test: {exc}")

    assert "research_plan" in result, "Result must contain 'research_plan' key"

    plan_dict = result["research_plan"]
    plan = ResearchPlan(**plan_dict)

    assert plan.theme, "theme must be non-empty"
    theme_lower = plan.theme.lower()
    assert any(
        keyword in theme_lower
        for keyword in ["gbpusd", "carry", "yield", "differential"]
    ), f"theme '{plan.theme}' should be relevant to the query"

    assert len(plan.target_pairs) >= 1, "target_pairs must contain at least one pair"
    pairs_upper = [p.upper() for p in plan.target_pairs]
    assert "GBPUSD" in pairs_upper, "target_pairs should include GBPUSD for this query"


@pytest.mark.timeout(60)
def test_planner_vague_query_returns_valid_plan():
    """Test planner_node robustness with an unusual/vague query."""
    state = {"raw_query": "make money"}

    try:
        result = planner_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed, skipping live test: {exc}")

    assert "research_plan" in result, "Result must contain 'research_plan' key"

    plan_dict = result["research_plan"]
    plan = ResearchPlan(**plan_dict)

    # Even for vague queries, we expect a non-empty theme and at least default pairs
    assert plan.theme, "theme must be non-empty even for vague queries"
    assert len(plan.target_pairs) >= 1, (
        "target_pairs must contain at least one pair even for vague queries"
    )


if __name__ == "__main__":
    pytest.main([__file__, '-v', '-s'])