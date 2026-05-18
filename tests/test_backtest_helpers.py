"""Unit tests for agents.backtest helper functions."""

import json

import pytest

from agents.backtest import (
    _strip_code_fences,
    _sanitize_code,
    _syntax_check,
    _loop_check,
    _build_retry_prompt,
    _build_zero_trade_retry_prompt,
    _make_failure_result,
)


# ── _strip_code_fences ────────────────────────────────────────────

class TestStripCodeFences:
    def test_python_fence(self):
        code = "```python\nx = 1\n```"
        assert _strip_code_fences(code) == "x = 1"

    def test_generic_fence(self):
        code = "```\nx = 1\n```"
        assert _strip_code_fences(code) == "x = 1"

    def test_no_fence(self):
        code = "x = 1"
        assert _strip_code_fences(code) == "x = 1"

    def test_trailing_fence_only(self):
        code = "x = 1\n```"
        assert _strip_code_fences(code) == "x = 1"

    def test_leading_fence_only(self):
        code = "```python\nx = 1"
        assert _strip_code_fences(code) == "x = 1"


# ── _sanitize_code ────────────────────────────────────────────────

class TestSanitizeCode:
    def test_em_dash(self):
        assert _sanitize_code("\u2014") == "--"

    def test_en_dash(self):
        assert _sanitize_code("\u2013") == "-"

    def test_smart_quotes(self):
        assert _sanitize_code("\u201chello\u201d") == '"hello"'
        assert _sanitize_code("\u2018hello\u2019") == "'hello'"

    def test_single_low9_quotation(self):
        assert _sanitize_code("\u201a") == ","

    def test_double_low9_quotation(self):
        assert _sanitize_code("\u201e") == '"'

    def test_horizontal_ellipsis(self):
        assert _sanitize_code("\u2026") == "..."

    def test_mixed_punctuation(self):
        raw = "\u2014 \u2013 \u201c \u201d \u2018 \u2019 \u201a \u201e \u2026"
        expected = "-- - \" \" ' ' , \" ..."
        assert _sanitize_code(raw) == expected

    def test_no_punctuation(self):
        assert _sanitize_code("plain ascii") == "plain ascii"


# ── _syntax_check ─────────────────────────────────────────────────

class TestSyntaxCheck:
    def test_valid_code(self):
        ok, msg = _syntax_check("x = 1\n")
        assert ok is True
        assert msg == ""

    def test_invalid_code(self):
        ok, msg = _syntax_check("def f():\n    x =\n")
        assert ok is False
        assert "SyntaxError" in msg
        assert "line" in msg

    def test_invalid_code_context(self):
        code = "line1\nline2\ndef bad():\n    x =\nline5"
        ok, msg = _syntax_check(code)
        assert ok is False
        # Should include surrounding lines for context
        assert "line1" in msg or "line2" in msg or "line5" in msg


# ── _loop_check ───────────────────────────────────────────────────

class TestLoopCheck:
    def test_while_loop(self):
        ok, msg = _loop_check("while True:\n    pass")
        assert ok is False
        assert "while" in msg

    def test_for_df_loop(self):
        ok, msg = _loop_check("for row in df.iterrows():\n    pass")
        assert ok is False
        assert "for" in msg

    def test_recursive_compute_indicators_assigned(self):
        ok, msg = _loop_check("result = compute_indicators(df)")
        assert ok is False  # any call outside def is forbidden

    def test_recursive_compute_indicators_call(self):
        ok, msg = _loop_check("compute_indicators(df)")
        assert ok is False
        assert "Recursive" in msg

    def test_recursive_generate_signals(self):
        ok, msg = _loop_check("generate_signals(df)")
        assert ok is False
        assert "Recursive" in msg

    def test_def_recursive_ok(self):
        ok, msg = _loop_check("def compute_indicators(df):\n    return df")
        assert ok is True

    def test_valid_code(self):
        ok, msg = _loop_check("df['sma'] = df['Close'].rolling(20).mean()")
        assert ok is True
        assert msg == ""


# ── _build_retry_prompt ───────────────────────────────────────────

class TestBuildRetryPrompt:
    def test_with_line_number(self):
        error = "SyntaxError at line 5"
        code = "line1\nline2\nline3\nline4\nline5\nline6"
        spec = {"pair": "EURUSD"}
        prompt = _build_retry_prompt(error, code, spec)
        assert "SyntaxError at line 5" in prompt
        assert "Problematic code around line 5" in prompt
        assert "line3" in prompt
        assert '"pair": "EURUSD"' in prompt

    def test_without_line_number(self):
        error = "Some generic error"
        code = "x = 1"
        spec = {"pair": "EURUSD"}
        prompt = _build_retry_prompt(error, code, spec)
        assert "Some generic error" in prompt
        assert "Problematic code around line" not in prompt
        assert '"pair": "EURUSD"' in prompt


# ── _build_zero_trade_retry_prompt ────────────────────────────────

class TestBuildZeroTradeRetryPrompt:
    def test_contains_code_and_spec(self):
        code = "def generate_signals(df): return df"
        spec = {"pair": "EURUSD"}
        prompt = _build_zero_trade_retry_prompt(code, spec)
        assert code in prompt
        assert '"pair": "EURUSD"' in prompt
        assert "ZERO trades" in prompt


# ── _make_failure_result ──────────────────────────────────────────

class TestMakeFailureResult:
    def test_structure(self):
        result = _make_failure_result("code", "error msg")
        assert result["backtest_error"] == "error msg"
        assert result["backtest_code"] == "code"
        bt = result["current_backtest_results"]
        assert bt["sharpe_ratio"] == 0
        assert bt["max_drawdown_pct"] == 0
        assert bt["win_rate"] == 0
        assert bt["profit_factor"] == 0
        assert bt["total_trades"] == 0
        assert bt["avg_hold_hours"] == 0
        assert bt["gross_pnl_pips"] == 0
        assert bt["net_pnl_pips_after_costs"] == 0
        assert bt["by_session"] == {}
        assert bt["in_sample_sharpe"] == 0
        assert bt["out_of_sample_sharpe"] == 0
        assert bt["equity_curve_data"] == []

    def test_error_truncation(self):
        long_error = "x" * 2000
        result = _make_failure_result("code", long_error)
        assert len(result["backtest_error"]) == 1000
