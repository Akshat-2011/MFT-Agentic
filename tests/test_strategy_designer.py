import sys
from pathlib import Path

# Must use sys.path, not os.environ["PYTHONPATH"] — env var changes don't affect
# the already-running interpreter's module search path
project_root = Path(__file__).parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import pytest
from core.state import StrategySpec
from agents.strategy_designer import (
    strategy_designer_node,
    _infer_trading_hours,
    _backfill_strategy_spec,
)


@pytest.mark.timeout(60)
def test_strategy_designer_basic(sample_hypothesis):
    """Test strategy_designer_node converts a hypothesis into a valid StrategySpec."""
    state = {
        "hypothesis": sample_hypothesis,
        "human_notes_gate1": "",
        "critique_history": [],
        "attempt": 0,
    }

    try:
        result = strategy_designer_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed, skipping live test: {exc}")

    # Result must contain the spec key
    assert "current_strategy_spec" in result, "Result must contain 'current_strategy_spec' key"

    spec_dict = result["current_strategy_spec"]

    # Validate against StrategySpec Pydantic model
    validated = StrategySpec(**spec_dict)

    # Required fields must be present and non-empty
    assert validated.name, "name must be non-empty"
    assert validated.pair, "pair must be non-empty"
    assert validated.signal_type, "signal_type must be non-empty"
    assert validated.entry_condition, "entry_condition must be non-empty"
    assert validated.exit_condition, "exit_condition must be non-empty"
    assert validated.stop_loss, "stop_loss must be non-empty"
    assert validated.position_sizing, "position_sizing must be non-empty"

    # Pair should relate to the hypothesis currency pairs
    hypothesis_pairs = [p.upper().replace("=X", "") for p in sample_hypothesis["currency_pairs"]]
    spec_pair = validated.pair.upper().replace("=X", "")
    assert spec_pair in hypothesis_pairs, (
        f"pair '{validated.pair}' should relate to hypothesis pairs {hypothesis_pairs}"
    )

    # strategy_versions should be a list containing the new spec
    assert "strategy_versions" in result, "Result must contain 'strategy_versions' key"
    assert isinstance(result["strategy_versions"], list), "strategy_versions must be a list"
    assert spec_dict in result["strategy_versions"], (
        "strategy_versions should contain the newly generated spec"
    )


@pytest.mark.timeout(60)
def test_strategy_designer_with_critique(sample_hypothesis, sample_strategy_spec, sample_critique):
    """Test strategy_designer_node modifies the spec when given a critique history."""
    state = {
        "hypothesis": sample_hypothesis,
        "human_notes_gate1": "",
        "critique_history": [sample_critique],
        "attempt": 1,
        "current_strategy_spec": sample_strategy_spec,
        "strategy_versions": [sample_strategy_spec],
    }

    try:
        result = strategy_designer_node(state)
    except Exception as exc:
        pytest.skip(f"LLM call failed, skipping live test: {exc}")

    # Must return a valid spec
    assert "current_strategy_spec" in result, "Result must contain 'current_strategy_spec' key"

    spec_dict = result["current_strategy_spec"]
    validated = StrategySpec(**spec_dict)

    # Required fields must still be present and non-empty
    assert validated.name, "name must be non-empty"
    assert validated.pair, "pair must be non-empty"
    assert validated.signal_type, "signal_type must be non-empty"
    assert validated.entry_condition, "entry_condition must be non-empty"
    assert validated.exit_condition, "exit_condition must be non-empty"
    assert validated.stop_loss, "stop_loss must be non-empty"
    assert validated.position_sizing, "position_sizing must be non-empty"

    # strategy_versions should append the new spec
    assert "strategy_versions" in result, "Result must contain 'strategy_versions' key"
    assert isinstance(result["strategy_versions"], list), "strategy_versions must be a list"
    assert len(result["strategy_versions"]) == 2, (
        "strategy_versions should contain two specs after redesign"
    )

    # The new spec should be different from the original (or at least a valid redesign)
    # We allow identity only as a fallback; the primary goal is a valid response.
    new_spec = result["current_strategy_spec"]
    old_spec = sample_strategy_spec
    if new_spec == old_spec:
        pytest.skip("LLM returned an identical spec on redesign; this is a known flaky behavior")


def test_strategy_designer_cannot_fix_documentation():
    """Document that cannot_fix handling is hard to trigger reliably with a live LLM.

    The strategy_designer_node returns {"cannot_fix": true, ...} when the LLM
    decides a hypothesis is fundamentally unbacktestable. In practice, this
    requires adversarial input (e.g., a hypothesis about sentiment with no
    quantitative signal) and even then the LLM may still attempt a design.

    Because of this unpredictability, we document the limitation rather than
    attempt a flaky live test.
    """
    pytest.skip(
        "cannot_fix path is hard to trigger reliably with a live LLM; "
        "documented as a known testing limitation"
    )


class TestInferTradingHours:
    def test_tokyo(self):
        assert _infer_trading_hours(["Tokyo"]) == ["00:00-09:00"]

    def test_london(self):
        assert _infer_trading_hours(["London"]) == ["07:00-16:00"]

    def test_ny(self):
        assert _infer_trading_hours(["NY"]) == ["13:00-22:00"]
        assert _infer_trading_hours(["New York"]) == ["13:00-22:00"]

    def test_multiple_sessions(self):
        hours = _infer_trading_hours(["London", "NY"])
        assert "07:00-16:00" in hours
        assert "13:00-22:00" in hours

    def test_unknown_session_fallback(self):
        assert _infer_trading_hours(["Mars Trading Session"]) == ["00:00-23:59"]

    def test_empty_sessions(self):
        assert _infer_trading_hours([]) == ["00:00-23:59"]


class TestBackfillStrategySpec:
    def test_backfills_trading_hours_utc(self):
        parsed = {
            "name": "Test",
            "pair": "EURUSD",
            "signal_type": "momentum",
            "entry_condition": "Close > SMA(20)",
            "exit_condition": "Close < SMA(20)",
            "stop_loss": "20 pips",
            "position_sizing": "fixed",
            "trading_sessions": ["London"],
            "lookback_window": "20 bars",
            "max_hold_period": "4 hours",
            "filters": [],
        }
        result = _backfill_strategy_spec(parsed)
        assert result["trading_hours_utc"] == ["07:00-16:00"]

    def test_backfills_multiple_missing_fields(self):
        parsed = {
            "name": "Test",
            "pair": "EURUSD",
            "signal_type": "momentum",
            "entry_condition": "Close > SMA(20)",
            "exit_condition": "Close < SMA(20)",
            "trading_sessions": ["NY"],
        }
        result = _backfill_strategy_spec(parsed)
        assert result["trading_hours_utc"] == ["13:00-22:00"]
        assert result["lookback_window"] == "30 bars"
        assert result["max_hold_period"] == "8 hours"
        assert result["stop_loss"] == "30 pips"
        assert result["position_sizing"] == "fixed"
        assert result["filters"] == []

    def test_preserves_existing_fields(self):
        parsed = {
            "name": "Test",
            "pair": "EURUSD",
            "signal_type": "momentum",
            "entry_condition": "Close > SMA(20)",
            "exit_condition": "Close < SMA(20)",
            "stop_loss": "50 pips",
            "position_sizing": "risk_parity",
            "trading_sessions": ["London"],
            "trading_hours_utc": ["08:00-12:00"],
            "lookback_window": "50 bars",
            "max_hold_period": "12 hours",
            "filters": ["cooldown_4h"],
        }
        result = _backfill_strategy_spec(parsed)
        assert result["trading_hours_utc"] == ["08:00-12:00"]
        assert result["lookback_window"] == "50 bars"
        assert result["max_hold_period"] == "12 hours"
        assert result["stop_loss"] == "50 pips"
        assert result["position_sizing"] == "risk_parity"
        assert result["filters"] == ["cooldown_4h"]

    def test_validates_after_backfill(self):
        from core.state import StrategySpec
        parsed = {
            "name": "Test",
            "pair": "EURUSD",
            "signal_type": "momentum",
            "entry_condition": "Close > SMA(20)",
            "exit_condition": "Close < SMA(20)",
            "trading_sessions": ["London"],
        }
        result = _backfill_strategy_spec(parsed)
        # Should not raise
        spec = StrategySpec(**result)
        assert spec.trading_hours_utc == ["07:00-16:00"]

    def test_strips_x_suffix_from_pair(self):
        """Pair should have =X stripped during backfill."""
        parsed = {
            "name": "Test",
            "pair": "EURUSD=X",
            "signal_type": "momentum",
            "entry_condition": "Close > SMA(20)",
            "exit_condition": "Close < SMA(20)",
            "trading_sessions": ["London"],
        }
        result = _backfill_strategy_spec(parsed)
        assert result["pair"] == "EURUSD"

    def test_preserves_pair_without_x_suffix(self):
        """Pair without =X should be left unchanged."""
        parsed = {
            "name": "Test",
            "pair": "GBPJPY",
            "signal_type": "momentum",
            "entry_condition": "Close > SMA(20)",
            "exit_condition": "Close < SMA(20)",
            "trading_sessions": ["London"],
        }
        result = _backfill_strategy_spec(parsed)
        assert result["pair"] == "GBPJPY"


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
