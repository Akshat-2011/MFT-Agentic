import pytest
from unittest.mock import patch

from agents.backtest import backtest_node
from backtest_runner.sandbox import run_backtest
from core.state import StrategySpec, BacktestResults

# ── reusable signal code ──────────────────────────────────────────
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

# ── mock helpers ──────────────────────────────────────────────────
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


def _make_state(pair: str = "EURUSD") -> dict:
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
    return {"current_strategy_spec": spec.model_dump()}


# ── tests ─────────────────────────────────────────────────────────
_SUCCESS_RESULT = {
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


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_backtest_node_success(mock_get_llm, mock_run_backtest):
    """Mock LLM returns valid SMA code; backtest should produce trades."""
    mock_run_backtest.return_value = _SUCCESS_RESULT
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)

    assert result["backtest_error"] == ""
    assert result["current_backtest_results"]["total_trades"] > 0
    # Ensure the returned dict conforms to the BacktestResults schema
    BacktestResults(**result["current_backtest_results"])


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_backtest_node_failure_and_retry(mock_get_llm, mock_run_backtest):
    """First LLM response is broken; retry should succeed."""
    mock_run_backtest.return_value = _SUCCESS_RESULT
    mock_get_llm.return_value = MockLLM([BROKEN_SIGNAL_CODE, VALID_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)

    assert mock_get_llm.return_value.call_count == 2
    assert result["backtest_error"] == ""
    assert result["current_backtest_results"]["total_trades"] > 0


@patch("agents.backtest.get_llm")
def test_backtest_node_persistent_failure(mock_get_llm):
    """LLM always returns broken code; node should return zeroed metrics and an error."""
    mock_get_llm.return_value = MockLLM([BROKEN_SIGNAL_CODE, BROKEN_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)

    assert result["backtest_error"] != ""
    assert result["current_backtest_results"]["total_trades"] == 0
    assert result["current_backtest_results"]["max_drawdown_pct"] == 0
    assert result["current_backtest_results"]["sharpe_ratio"] == 0


def test_sandbox_execution():
    """run_backtest should execute arbitrary valid Python and capture results."""
    code = """
results = {
    "sharpe_ratio": 1.5,
    "max_drawdown_pct": 5.0,
    "win_rate": 0.55,
    "profit_factor": 1.8,
    "total_trades": 20,
    "avg_hold_hours": 3.5,
    "gross_pnl_pips": 150.0,
    "net_pnl_pips_after_costs": 140.0,
    "by_session": {"London": {"sharpe": 1.2, "trades": 12}},
    "in_sample_sharpe": 1.6,
    "out_of_sample_sharpe": 1.3,
    "equity_curve_data": [],
}
"""
    out = run_backtest(code)
    assert out["success"] is True
    assert out["results"]["sharpe_ratio"] == 1.5
    assert out["results"]["total_trades"] == 20
    assert out["error"] == ""


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_markdown_fence_stripping(mock_get_llm, mock_run_backtest):
    """LLM wraps code in markdown fences; backtest_node should strip them and run."""
    mock_run_backtest.return_value = _SUCCESS_RESULT
    fenced_code = f"```python\n{VALID_SIGNAL_CODE}\n```"
    mock_get_llm.return_value = MockLLM([fenced_code])
    state = _make_state("EURUSD")
    result = backtest_node(state)

    assert result["backtest_error"] == ""
    assert result["current_backtest_results"]["total_trades"] > 0


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_jpy_pip_calculation(mock_get_llm, mock_run_backtest):
    """USDJPY backtest uses pip_multiplier=100 and should still produce trades."""
    mock_run_backtest.return_value = _SUCCESS_RESULT
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE])
    state = _make_state("USDJPY")
    result = backtest_node(state)

    assert result["backtest_error"] == ""
    assert result["current_backtest_results"]["total_trades"] > 0
    assert "sharpe_ratio" in result["current_backtest_results"]
    assert "net_pnl_pips_after_costs" in result["current_backtest_results"]


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_backtest_node_zero_trade_retry(mock_get_llm, mock_run_backtest):
    """First run produces zero trades; retry should succeed."""
    zero_trade_result = {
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
    real_result = {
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
    mock_run_backtest.side_effect = [zero_trade_result, real_result]
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE, VALID_SIGNAL_CODE])
    state = _make_state("EURUSD")
    result = backtest_node(state)

    assert mock_get_llm.return_value.call_count == 2
    assert result["backtest_error"] == ""
    assert result["current_backtest_results"]["total_trades"] > 0


@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_backtest_node_preserves_session_metrics(mock_get_llm, mock_run_backtest):
    """Session-level metrics from sandbox are passed through correctly."""
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE])

    session_result = {
        "success": True,
        "results": {
            "sharpe_ratio": 1.5,
            "max_drawdown_pct": 5.0,
            "win_rate": 0.5,
            "profit_factor": 1.2,
            "total_trades": 10,
            "avg_hold_hours": 2.0,
            "gross_pnl_pips": 50.0,
            "net_pnl_pips_after_costs": 47.0,
            "by_session": {
                "London": {"sharpe": 1.2, "trades": 6},
                "NY": {"sharpe": 0.8, "trades": 4},
            },
            "in_sample_sharpe": 1.1,
            "out_of_sample_sharpe": 0.9,
            "equity_curve_data": [],
        },
        "error": "",
    }
    mock_run_backtest.return_value = session_result

    state = _make_state("EURUSD")
    result = backtest_node(state)

    assert result["backtest_error"] == ""
    bt = result["current_backtest_results"]
    assert bt["by_session"]["London"]["sharpe"] == 1.2
    assert bt["by_session"]["NY"]["sharpe"] == 0.8
    assert bt["by_session"]["London"]["trades"] == 6
