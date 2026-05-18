"""Unit tests for backtest_runner sandbox and template."""

import subprocess
from pathlib import Path
from unittest.mock import patch, MagicMock

import pytest

from backtest_runner.sandbox import run_backtest
from backtest_runner.template import build_backtest_script


# ── sandbox.py ────────────────────────────────────────────────────

class TestRunBacktest:
    @patch("backtest_runner.sandbox.subprocess.Popen")
    def test_nonzero_returncode(self, mock_popen):
        """Process exits with error code — stderr should be captured."""
        mock_proc = MagicMock()
        mock_proc.returncode = 1
        mock_proc.communicate.return_value = ("some stdout", "SyntaxError: invalid syntax")
        mock_popen.return_value = mock_proc

        out = run_backtest("bad code")
        assert out["success"] is False
        assert "SyntaxError" in out["error"]
        assert out["stdout"] == "some stdout"

    @patch("backtest_runner.sandbox.subprocess.Popen")
    def test_no_results_json(self, mock_popen):
        """Process returns 0 but never writes results.json."""
        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.communicate.return_value = ("ran but no output", "")
        mock_popen.return_value = mock_proc

        out = run_backtest("print('hello')")
        assert out["success"] is False
        assert "no results.json" in out["error"]
        assert out["stdout"] == "ran but no output"

    @patch("backtest_runner.sandbox.platform.system")
    @patch("backtest_runner.sandbox.subprocess.Popen")
    def test_timeout_expired(self, mock_popen, mock_platform):
        """Subprocess times out — should return timeout error dict."""
        mock_platform.return_value = "Linux"
        mock_proc = MagicMock()
        mock_proc.communicate.side_effect = subprocess.TimeoutExpired(cmd=["python"], timeout=60)
        mock_popen.return_value = mock_proc

        out = run_backtest("while True: pass")
        assert out["success"] is False
        assert "timed out" in out["error"]
        assert "60s" in out["error"]

    @patch("backtest_runner.sandbox.platform.system")
    @patch("backtest_runner.sandbox.subprocess.Popen")
    def test_timeout_expired_windows_kill(self, mock_popen, mock_platform):
        """On Windows, timeout should attempt proc.kill()."""
        mock_platform.return_value = "Windows"
        mock_proc = MagicMock()
        mock_proc.communicate.side_effect = subprocess.TimeoutExpired(cmd=["python"], timeout=60)
        mock_popen.return_value = mock_proc

        out = run_backtest("while True: pass")
        assert out["success"] is False
        assert "timed out" in out["error"]
        mock_proc.kill.assert_called_once()

    @patch("backtest_runner.sandbox.platform.system")
    @patch("backtest_runner.sandbox.subprocess.Popen")
    def test_timeout_expired_windows_kill_exception(self, mock_popen, mock_platform):
        """On Windows, if proc.kill() raises, it should be swallowed."""
        mock_platform.return_value = "Windows"
        mock_proc = MagicMock()
        mock_proc.kill.side_effect = PermissionError("Access denied")
        mock_proc.communicate.side_effect = subprocess.TimeoutExpired(cmd=["python"], timeout=60)
        mock_popen.return_value = mock_proc

        out = run_backtest("while True: pass")
        assert out["success"] is False
        assert "timed out" in out["error"]
        mock_proc.kill.assert_called_once()

    @patch("backtest_runner.sandbox.subprocess.Popen")
    def test_stderr_truncation(self, mock_popen):
        """Very long stderr should be truncated to last 2000 chars."""
        mock_proc = MagicMock()
        mock_proc.returncode = 1
        mock_proc.communicate.return_value = ("", "x" * 5000)
        mock_popen.return_value = mock_proc

        out = run_backtest("bad")
        assert len(out["error"]) == 2000
        assert out["error"] == "x" * 2000

    @patch("backtest_runner.sandbox.subprocess.Popen")
    def test_stdout_truncation(self, mock_popen):
        """Very long stdout should be truncated to last 1000 chars."""
        mock_proc = MagicMock()
        mock_proc.returncode = 1
        mock_proc.communicate.return_value = ("y" * 3000, "err")
        mock_popen.return_value = mock_proc

        out = run_backtest("bad")
        assert len(out["stdout"]) == 1000
        assert out["stdout"] == "y" * 1000

    @patch("backtest_runner.sandbox.platform.system")
    @patch("backtest_runner.sandbox.subprocess.Popen")
    def test_windows_creationflags(self, mock_popen, mock_platform):
        """On Windows, CREATE_NEW_PROCESS_GROUP should be passed."""
        mock_platform.return_value = "Windows"
        mock_proc = MagicMock()
        mock_proc.returncode = 0
        mock_proc.communicate.return_value = ("", "")
        mock_popen.return_value = mock_proc

        run_backtest("results = {}")
        call_kwargs = mock_popen.call_args.kwargs
        assert call_kwargs["creationflags"] == subprocess.CREATE_NEW_PROCESS_GROUP


# ── template.py ───────────────────────────────────────────────────

class TestBuildBacktestScript:
    def test_template_is_valid_python(self):
        """The generated template must be compilable Python."""
        script = build_backtest_script("pass", "EURUSD")
        compile(script, "<string>", "exec")

    def test_template_injects_signal_code(self):
        """User signal code should appear in the template."""
        user_code = "def compute_indicators(df): return df"
        script = build_backtest_script(user_code, "EURUSD")
        assert user_code in script

    def test_template_sets_pair_ticker(self):
        """The pair should be injected as a yfinance ticker string."""
        script = build_backtest_script("pass", "GBPUSD")
        assert 'pair_ticker = "GBPUSD=X"' in script

    def test_template_contains_required_globals(self):
        """Template should reference all strategy spec globals."""
        script = build_backtest_script("pass", "EURUSD")
        assert "MAX_HOLD_PERIOD" in script
        assert "STOP_LOSS" in script
        assert "POSITION_SIZING" in script
        assert "FILTERS" in script
        assert "TRADING_SESSIONS" in script

    def test_template_contains_metrics_calculation(self):
        """Template should calculate and write results."""
        script = build_backtest_script("pass", "EURUSD")
        assert "sharpe_ratio" in script
        assert "max_drawdown_pct" in script
        assert "win_rate" in script
        assert "profit_factor" in script
        assert "total_trades" in script
        assert "by_session" in script
        assert "results.json" in script

    def test_jpy_pip_multiplier(self):
        """JPY pairs should use pip_multiplier=100."""
        script = build_backtest_script("pass", "USDJPY")
        assert 'pip_multiplier = 100' in script

    def test_non_jpy_pip_multiplier(self):
        """Non-JPY pairs should use pip_multiplier=10000."""
        script = build_backtest_script("pass", "EURUSD")
        assert 'else 10000' in script
