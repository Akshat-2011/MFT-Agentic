"""Unit tests for agents.backtest node execution paths."""

from unittest.mock import patch, MagicMock

import pytest

from agents.backtest import backtest_node, _make_failure_result
from core.state import StrategySpec


# ── reusable signal codes ─────────────────────────────────────────

VALID_SIGNAL_CODE = """
def compute_indicators(df):
    df['SMA_fast'] = df['Close'].rolling(10).mean()
    df['SMA_slow'] = df['Close'].rolling(30).mean()
    return df

def generate_signals(df):
    df['signal'] = 0
    df.loc[df['SMA_fast'] > df['SMA_slow'], 'signal'] = 1
    df.loc[df['SMA_fast'] < df['SMA_slow'], 'signal'] = -1
    return df
"""

BROKEN_SIGNAL_CODE = """
def compute_indicators(df)
    return df

def generate_signals(df):
    df['signal'] = 0
    return df
"""

LOOP_SIGNAL_CODE = """
def compute_indicators(df):
    df['sma'] = df['Close'].rolling(20).mean()
    return df

def generate_signals(df):
    while True:
        pass
    return df
"""


def _make_state(pair: str = "EURUSD", spec_dict: dict | None = None) -> dict:
    if spec_dict is None:
        spec = StrategySpec(
            name="SMA Crossover",
            pair=pair,
            signal_type="momentum",
            entry_condition="Close > SMA(20)",
            exit_condition="Close < SMA(20)",
            stop_loss="30 pips",
            position_sizing="fixed",
            trading_sessions=["London", "NY"],
            trading_hours_utc=["07:00-16:00"],
            lookback_window="30 bars",
            max_hold_period="8 hours",
        )
        spec_dict = spec.model_dump()
    return {"current_strategy_spec": spec_dict}


class MockResponse:
    def __init__(self, content: str):
        self.content = content


class MockLLM:
    def __init__(self, responses):
        self._responses = list(responses)
        self.call_count = 0

    def invoke(self, messages):
        if self.call_count >= len(self._responses):
            raise IndexError(f"No more mock responses (called {self.call_count} times)")
        resp = MockResponse(self._responses[self.call_count])
        self.call_count += 1
        return resp


# ── Loop check paths ──────────────────────────────────────────────

@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_loop_check_retry_success(mock_get_llm, mock_run_backtest):
    """First response has a while loop; retry fixes it."""
    mock_run_backtest.return_value = {
        "success": True,
        "results": {
            "sharpe_ratio": 1.0, "max_drawdown_pct": 5.0, "win_rate": 0.5,
            "profit_factor": 1.2, "total_trades": 10, "avg_hold_hours": 2.0,
            "gross_pnl_pips": 50.0, "net_pnl_pips_after_costs": 47.0,
            "by_session": {"London": {"sharpe": 1.0, "trades": 10}},
            "in_sample_sharpe": 1.1, "out_of_sample_sharpe": 0.9,
            "equity_curve_data": [],
        },
        "error": "",
    }
    mock_get_llm.return_value = MockLLM([LOOP_SIGNAL_CODE, VALID_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert result["backtest_error"] == ""
    assert result["current_backtest_results"]["total_trades"] > 0


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_stdout_logging_on_first_run(mock_get_llm, mock_run_backtest):
    """Sandbox returns stdout lines on first run — should log them."""
    mock_run_backtest.return_value = {
        "success": True,
        "results": {
            "sharpe_ratio": 1.0, "max_drawdown_pct": 5.0, "win_rate": 0.5,
            "profit_factor": 1.2, "total_trades": 10, "avg_hold_hours": 2.0,
            "gross_pnl_pips": 50.0, "net_pnl_pips_after_costs": 47.0,
            "by_session": {"London": {"sharpe": 1.0, "trades": 10}},
            "in_sample_sharpe": 1.1, "out_of_sample_sharpe": 0.9,
            "equity_curve_data": [],
        },
        "error": "",
        "stdout": "line1\nline2\n",
    }
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert result["backtest_error"] == ""


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_retry_syntax_check_fail(mock_get_llm, mock_run_backtest):
    """First run succeeds but zero trades; retry code has syntax error."""
    zero_result = {
        "success": True,
        "results": {
            "sharpe_ratio": 0, "max_drawdown_pct": 0, "win_rate": 0,
            "profit_factor": 0, "total_trades": 0, "avg_hold_hours": 0,
            "gross_pnl_pips": 0, "net_pnl_pips_after_costs": 0,
            "by_session": {}, "in_sample_sharpe": 0, "out_of_sample_sharpe": 0,
            "equity_curve_data": [],
        },
        "error": "",
    }
    mock_run_backtest.side_effect = [zero_result, zero_result]
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE, BROKEN_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert result["backtest_error"] != ""
    assert "SyntaxError" in result["backtest_error"]


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_retry_loop_check_fail(mock_get_llm, mock_run_backtest):
    """First run succeeds but zero trades; retry code has loop."""
    zero_result = {
        "success": True,
        "results": {
            "sharpe_ratio": 0, "max_drawdown_pct": 0, "win_rate": 0,
            "profit_factor": 0, "total_trades": 0, "avg_hold_hours": 0,
            "gross_pnl_pips": 0, "net_pnl_pips_after_costs": 0,
            "by_session": {}, "in_sample_sharpe": 0, "out_of_sample_sharpe": 0,
            "equity_curve_data": [],
        },
        "error": "",
    }
    mock_run_backtest.side_effect = [zero_result, zero_result]
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE, LOOP_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert result["backtest_error"] != ""
    assert "loop" in result["backtest_error"].lower()


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_stdout_logging_on_retry(mock_get_llm, mock_run_backtest):
    """Retry run returns stdout lines — should log them."""
    zero_result = {
        "success": True,
        "results": {
            "sharpe_ratio": 0, "max_drawdown_pct": 0, "win_rate": 0,
            "profit_factor": 0, "total_trades": 0, "avg_hold_hours": 0,
            "gross_pnl_pips": 0, "net_pnl_pips_after_costs": 0,
            "by_session": {}, "in_sample_sharpe": 0, "out_of_sample_sharpe": 0,
            "equity_curve_data": [],
        },
        "error": "",
    }
    success_result = {
        "success": True,
        "results": {
            "sharpe_ratio": 1.0, "max_drawdown_pct": 5.0, "win_rate": 0.5,
            "profit_factor": 1.2, "total_trades": 10, "avg_hold_hours": 2.0,
            "gross_pnl_pips": 50.0, "net_pnl_pips_after_costs": 47.0,
            "by_session": {"London": {"sharpe": 1.0, "trades": 10}},
            "in_sample_sharpe": 1.1, "out_of_sample_sharpe": 0.9,
            "equity_curve_data": [],
        },
        "error": "",
        "stdout": "retry_line1\nretry_line2\n",
    }
    mock_run_backtest.side_effect = [zero_result, success_result]
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE, VALID_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert result["backtest_error"] == ""


# ── Exception paths (invoke_with_retry failure) ───────────────────

@patch("agents.backtest.invoke_with_retry")
def test_initial_llm_call_failure(mock_invoke):
    mock_invoke.side_effect = Exception("API down")
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert "Backtest LLM unavailable" in result["backtest_error"]


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.invoke_with_retry")
def test_retry_llm_failure_after_zero_trades(mock_invoke, mock_run_backtest):
    mock_run_backtest.return_value = {
        "success": True,
        "results": {
            "sharpe_ratio": 0, "max_drawdown_pct": 0, "win_rate": 0,
            "profit_factor": 0, "total_trades": 0, "avg_hold_hours": 0,
            "gross_pnl_pips": 0, "net_pnl_pips_after_costs": 0,
            "by_session": {}, "in_sample_sharpe": 0, "out_of_sample_sharpe": 0,
            "equity_curve_data": [],
        },
        "error": "",
    }
    # First call succeeds, retry call fails
    mock_invoke.side_effect = [MockResponse(VALID_SIGNAL_CODE), Exception("API down")]
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert "Retry LLM unavailable" in result["backtest_error"]


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.invoke_with_retry")
def test_retry_llm_failure_after_loop_check(mock_invoke, mock_run_backtest):
    mock_run_backtest.return_value = {
        "success": True,
        "results": {
            "sharpe_ratio": 1.0, "max_drawdown_pct": 5.0, "win_rate": 0.5,
            "profit_factor": 1.2, "total_trades": 10, "avg_hold_hours": 2.0,
            "gross_pnl_pips": 50.0, "net_pnl_pips_after_costs": 47.0,
            "by_session": {"London": {"sharpe": 1.0, "trades": 10}},
            "in_sample_sharpe": 1.1, "out_of_sample_sharpe": 0.9,
            "equity_curve_data": [],
        },
        "error": "",
    }
    # First call returns loop code, retry call fails
    mock_invoke.side_effect = [MockResponse(LOOP_SIGNAL_CODE), Exception("API down")]
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert "Retry LLM unavailable" in result["backtest_error"]


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.invoke_with_retry")
def test_retry_llm_failure_after_sandbox_fail(mock_invoke, mock_run_backtest):
    fail_result = {"success": False, "error": "SyntaxError", "results": {}}
    mock_run_backtest.return_value = fail_result
    # First call succeeds, retry call fails
    mock_invoke.side_effect = [MockResponse(VALID_SIGNAL_CODE), Exception("API down")]
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert "Retry LLM unavailable" in result["backtest_error"]


@patch("agents.backtest.invoke_with_retry")
def test_retry_llm_failure_after_syntax_check(mock_invoke):
    # First call returns broken code (syntax error), retry call fails
    mock_invoke.side_effect = [MockResponse(BROKEN_SIGNAL_CODE), Exception("API down")]
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert "Retry LLM unavailable" in result["backtest_error"]


@patch("agents.backtest.get_llm")
def test_loop_check_retry_syntax_fail(mock_get_llm):
    """First response has loop; retry still has syntax error."""
    mock_get_llm.return_value = MockLLM([LOOP_SIGNAL_CODE, BROKEN_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert result["backtest_error"] != ""
    assert "SyntaxError" in result["backtest_error"]


@patch("agents.backtest.get_llm")
def test_loop_check_retry_loop_fail(mock_get_llm):
    """First response has loop; retry still has loop."""
    mock_get_llm.return_value = MockLLM([LOOP_SIGNAL_CODE, LOOP_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert result["backtest_error"] != ""
    assert "loop" in result["backtest_error"].lower()


# ── Sandbox failure paths ─────────────────────────────────────────

@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_sandbox_fail_retry_success(mock_get_llm, mock_run_backtest):
    """Sandbox fails first time; retry succeeds."""
    fail_result = {
        "success": False,
        "error": "RuntimeError: something broke",
        "stdout": "",
    }
    success_result = {
        "success": True,
        "results": {
            "sharpe_ratio": 1.0, "max_drawdown_pct": 5.0, "win_rate": 0.5,
            "profit_factor": 1.2, "total_trades": 10, "avg_hold_hours": 2.0,
            "gross_pnl_pips": 50.0, "net_pnl_pips_after_costs": 47.0,
            "by_session": {"London": {"sharpe": 1.0, "trades": 10}},
            "in_sample_sharpe": 1.1, "out_of_sample_sharpe": 0.9,
            "equity_curve_data": [],
        },
        "error": "",
    }
    mock_run_backtest.side_effect = [fail_result, success_result]
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE, VALID_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert result["backtest_error"] == ""
    assert result["current_backtest_results"]["total_trades"] > 0


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_sandbox_fail_retry_fail(mock_get_llm, mock_run_backtest):
    """Sandbox fails both times."""
    fail_result = {
        "success": False,
        "error": "RuntimeError: persistent",
        "stdout": "",
    }
    mock_run_backtest.side_effect = [fail_result, fail_result]
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE, VALID_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert result["backtest_error"] != ""
    assert "persistent" in result["backtest_error"]


# ── Zero-trade retry fail ─────────────────────────────────────────

@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_zero_trade_retry_still_zero(mock_get_llm, mock_run_backtest):
    """Both runs produce zero trades — node returns zeroed result without error."""
    zero_result = {
        "success": True,
        "results": {
            "sharpe_ratio": 0, "max_drawdown_pct": 0, "win_rate": 0,
            "profit_factor": 0, "total_trades": 0, "avg_hold_hours": 0,
            "gross_pnl_pips": 0, "net_pnl_pips_after_costs": 0,
            "by_session": {}, "in_sample_sharpe": 0, "out_of_sample_sharpe": 0,
            "equity_curve_data": [],
        },
        "error": "",
    }
    mock_run_backtest.side_effect = [zero_result, zero_result]
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE, VALID_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)
    assert result["backtest_error"] == ""
    assert result["current_backtest_results"]["total_trades"] == 0


# ── Spec type handling ────────────────────────────────────────────

@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_spec_is_pydantic_model(mock_get_llm, mock_run_backtest):
    """If state has a Pydantic model instead of dict, convert it."""
    mock_run_backtest.return_value = {
        "success": True,
        "results": {
            "sharpe_ratio": 1.0, "max_drawdown_pct": 5.0, "win_rate": 0.5,
            "profit_factor": 1.2, "total_trades": 10, "avg_hold_hours": 2.0,
            "gross_pnl_pips": 50.0, "net_pnl_pips_after_costs": 47.0,
            "by_session": {"London": {"sharpe": 1.0, "trades": 10}},
            "in_sample_sharpe": 1.1, "out_of_sample_sharpe": 0.9,
            "equity_curve_data": [],
        },
        "error": "",
    }
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE])
    spec = StrategySpec(
        name="Test",
        pair="GBPUSD",
        signal_type="momentum",
        entry_condition="x",
        exit_condition="y",
        stop_loss="20 pips",
        position_sizing="fixed",
        trading_sessions=["London"],
        trading_hours_utc=["07:00-16:00"],
        lookback_window="20 bars",
        max_hold_period="4 hours",
    )
    state = {"current_strategy_spec": spec}
    result = backtest_node(state)
    assert result["backtest_error"] == ""
    assert result["current_backtest_results"]["total_trades"] > 0


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_spec_is_pydantic_v1_model(mock_get_llm, mock_run_backtest):
    """If state has a Pydantic v1 model (dict() instead of model_dump)."""
    mock_run_backtest.return_value = {
        "success": True,
        "results": {
            "sharpe_ratio": 1.0, "max_drawdown_pct": 5.0, "win_rate": 0.5,
            "profit_factor": 1.2, "total_trades": 10, "avg_hold_hours": 2.0,
            "gross_pnl_pips": 50.0, "net_pnl_pips_after_costs": 47.0,
            "by_session": {"London": {"sharpe": 1.0, "trades": 10}},
            "in_sample_sharpe": 1.1, "out_of_sample_sharpe": 0.9,
            "equity_curve_data": [],
        },
        "error": "",
    }
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE])
    class FakeV1Model:
        pair = "EURUSD"
        stop_loss = "30 pips"
        max_hold_period = "8 hours"
        position_sizing = "fixed"
        filters = []
        trading_sessions = []
        trading_hours_utc = []

        def __iter__(self):
            yield "pair", self.pair
            yield "stop_loss", self.stop_loss
            yield "max_hold_period", self.max_hold_period
            yield "position_sizing", self.position_sizing
            yield "filters", self.filters
            yield "trading_sessions", self.trading_sessions
            yield "trading_hours_utc", self.trading_hours_utc

    state = {"current_strategy_spec": FakeV1Model()}
    result = backtest_node(state)
    assert "backtest_error" in result
    assert "current_backtest_results" in result
