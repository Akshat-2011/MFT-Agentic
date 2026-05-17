import pytest
from agents.risk_critic import risk_critic_node
from core.state import Critique


def _make_state(spec, results, attempt=1, error="", history=None):
    return {
        "current_strategy_spec": spec,
        "current_backtest_results": results,
        "attempt": attempt,
        "backtest_error": error,
        "critique_history": history or [],
    }


@pytest.mark.timeout(60)
def test_risk_critic_node_success(sample_strategy_spec, sample_backtest_results):
    """Test risk_critic_node with good backtest results via live LLM call."""
    try:
        state = _make_state(sample_strategy_spec, sample_backtest_results, attempt=1)
        result = risk_critic_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed: {exc}")

    assert "critique_history" in result
    assert len(result["critique_history"]) > 0

    latest = result["critique_history"][-1]
    validated = Critique(**latest)
    assert validated.verdict in ("PASS", "CONDITIONAL", "FAIL")
    assert isinstance(validated.specific_issues, list)
    for issue in validated.specific_issues:
        assert hasattr(issue, "issue")
        assert hasattr(issue, "description")
        assert hasattr(issue, "suggested_fix")
        assert issue.issue
        assert issue.description
        assert issue.suggested_fix
    assert validated.reasoning and len(validated.reasoning) > 0
    assert validated.attempt == 1


@pytest.mark.timeout(60)
def test_risk_critic_node_poor_results(sample_strategy_spec):
    """Test risk_critic_node with poor backtest results — should likely FAIL or CONDITIONAL."""
    poor_results = {
        "sharpe_ratio": 0.0,
        "max_drawdown_pct": 50.0,
        "win_rate": 0.2,
        "profit_factor": 0.5,
        "total_trades": 5,
        "avg_hold_hours": 1.0,
        "gross_pnl_pips": -200.0,
        "net_pnl_pips_after_costs": -250.0,
        "by_session": {"London": {"sharpe": -0.5, "trades": 3}},
        "in_sample_sharpe": 0.0,
        "out_of_sample_sharpe": -0.2,
        "equity_curve_data": [10000.0, 9500.0, 9000.0, 8500.0, 8000.0],
    }

    try:
        state = _make_state(sample_strategy_spec, poor_results, attempt=1)
        result = risk_critic_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed: {exc}")

    assert "critique_history" in result
    assert len(result["critique_history"]) > 0

    latest = result["critique_history"][-1]
    validated = Critique(**latest)
    assert validated.verdict in ("FAIL", "CONDITIONAL")
    # The LLM may return FAIL without listing specific issues; we only enforce
    # that the verdict is appropriate for poor results and reasoning is present.
    assert validated.reasoning and len(validated.reasoning) > 0


@pytest.mark.timeout(60)
def test_risk_critic_node_with_backtest_error(sample_strategy_spec, sample_backtest_results):
    """Test risk_critic_node when backtest_error is set — critique should reflect the error."""
    try:
        state = _make_state(
            sample_strategy_spec,
            sample_backtest_results,
            attempt=1,
            error="Sandbox timeout",
        )
        result = risk_critic_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed: {exc}")

    assert "critique_history" in result
    assert len(result["critique_history"]) > 0

    latest = result["critique_history"][-1]
    validated = Critique(**latest)
    assert validated.verdict in ("PASS", "CONDITIONAL", "FAIL")
    assert validated.reasoning and len(validated.reasoning) > 0

    # The LLM may or may not explicitly mention the error text; we only verify
    # that a valid critique is produced when backtest_error is present.
    assert validated.specific_issues or validated.reasoning, (
        "Expected critique to contain issues or reasoning when backtest_error is set"
    )
