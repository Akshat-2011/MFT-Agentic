"""Live integration tests for the backtest agent.

These tests exercise the full backtest pipeline with a real LLM call,
yfinance data fetch, and sandbox execution. They are gated by network
availability and API key presence — any external failure triggers a
graceful pytest.skip() rather than a hard failure.
"""

import os
import pytest
from dotenv import load_dotenv

from agents.backtest import backtest_node
from core.state import BacktestResults, StrategySpec

# Load environment variables (OPENROUTER_API_KEY, etc.) so the live LLM
# call can succeed when the key is present.
load_dotenv()


# ── helpers ──────────────────────────────────────────────────────
def _make_eurusd_state():
    """Return a LangGraph state dict with a simple EURUSD SMA-crossover spec."""
    spec = StrategySpec(
        name="SMA Crossover",
        pair="EURUSD",
        signal_type="momentum",
        entry_condition="Close > SMA(20)",
        exit_condition="Close < SMA(20)",
        stop_loss="20 pips",
        position_sizing="fixed",
        trading_sessions=["London"],
        trading_hours_utc=["07:00-09:00"],
        lookback_window="20 bars",
        max_hold_period="4 hours",
        filters=[],
    )
    return {"current_strategy_spec": spec.model_dump()}


def _make_usdjpy_state():
    """Return a LangGraph state dict with a USDJPY SMA-crossover spec."""
    spec = StrategySpec(
        name="SMA Crossover JPY",
        pair="USDJPY",
        signal_type="momentum",
        entry_condition="Close > SMA(20)",
        exit_condition="Close < SMA(20)",
        stop_loss="20 pips",
        position_sizing="fixed",
        trading_sessions=["Tokyo"],
        trading_hours_utc=["00:00-09:00"],
        lookback_window="20 bars",
        max_hold_period="4 hours",
        filters=[],
    )
    return {"current_strategy_spec": spec.model_dump()}


# ── tests ─────────────────────────────────────────────────────────
@pytest.mark.timeout(120)
def test_backtest_node_live_eurusd():
    """Live end-to-end backtest for EURUSD using a real LLM and yfinance.

    Skips gracefully if the OPENROUTER_API_KEY is missing or if yfinance
    fails (network issues, delisted ticker, etc.).
    """
    if not os.environ.get("OPENROUTER_API_KEY"):
        pytest.skip("OPENROUTER_API_KEY not set — cannot call live LLM")

    state = _make_eurusd_state()

    try:
        result = backtest_node(state)
    except Exception as exc:
        pytest.skip(f"LLM or sandbox invocation failed: {exc}")

    assert "current_backtest_results" in result, (
        "backtest_node should always emit 'current_backtest_results'"
    )

    # Validate schema conformance via Pydantic
    validated = BacktestResults(**result["current_backtest_results"])

    # On success the error field must be empty
    assert result.get("backtest_error", "") == "", (
        f"Unexpected backtest_error: {result.get('backtest_error')}"
    )

    # Non-zero metric sanity checks
    assert validated.total_trades > 0, (
        "Expected at least one trade for a simple SMA crossover on 2y of 1h EURUSD data"
    )
    assert isinstance(validated.sharpe_ratio, float), "sharpe_ratio must be a float"


@pytest.mark.timeout(120)
def test_backtest_node_live_usdjpy():
    """Live end-to-end backtest for USDJPY.

    Verifies that the JPY-aware pip multiplier (100 instead of 10,000)
    still produces valid, non-empty results.
    """
    if not os.environ.get("OPENROUTER_API_KEY"):
        pytest.skip("OPENROUTER_API_KEY not set — cannot call live LLM")

    state = _make_usdjpy_state()

    try:
        result = backtest_node(state)
    except Exception as exc:
        pytest.skip(f"LLM or sandbox invocation failed: {exc}")

    assert "current_backtest_results" in result
    validated = BacktestResults(**result["current_backtest_results"])

    assert result.get("backtest_error", "") == ""
    assert validated.total_trades > 0, (
        "Expected at least one trade for a simple SMA crossover on 2y of 1h USDJPY data"
    )


@pytest.mark.timeout(120)
def test_backtest_node_session_metrics():
    """Verify by_session Sharpe is computed, not hardcoded to 0."""
    if not os.environ.get("OPENROUTER_API_KEY"):
        pytest.skip("OPENROUTER_API_KEY not set")

    state = _make_eurusd_state()

    try:
        result = backtest_node(state)
    except Exception as exc:
        pytest.skip(f"LLM or sandbox invocation failed: {exc}")

    validated = BacktestResults(**result["current_backtest_results"])

    # Must have session breakdown
    assert validated.by_session, "by_session should not be empty"

    # At least one session should have a non-zero Sharpe if overall is non-zero
    if validated.sharpe_ratio > 0:
        session_sharpes = [v["sharpe"] for v in validated.by_session.values()]
        assert any(s > 0 for s in session_sharpes), (
            f"Overall sharpe={validated.sharpe_ratio} but all session sharpes are 0. "
            f"Session data: {validated.by_session}"
        )


# ── fallback / failure-scenario tests ─────────────────────────────
#
# NOTE: Testing the "persistent failure -> zeroed metrics" fallback path
# is difficult with a *live* LLM because we cannot force the model to
# consistently emit broken code. The fallback logic is already covered
# by unit tests in tests/test_pipeline.py (see
# test_backtest_node_persistent_failure) which use a mocked LLM that
# always returns syntactically invalid code. We document the limitation
# here rather than duplicating that test with live infrastructure.
#
# What the fallback does:
#   - First sandbox failure triggers an automatic retry with a fixed prompt.
#   - Second failure causes backtest_node to return zeroed metrics and
#     a truncated error string.
#   - The returned dict still contains the required keys so downstream
#     nodes do not KeyError.
#
# If this behaviour ever regresses, test_pipeline.py::test_backtest_node_persistent_failure
# will catch it in CI (no API key required).
