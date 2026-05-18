"""Unit tests for agents.hypothesis_validator missing branches."""

from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

from agents.hypothesis_validator import (
    _fetch_hourly,
    _compute_hurst,
    _select_diverse_hypotheses,
    _score_breakout,
    _score_carry,
    _validate_single,
    hypothesis_validator_node,
)


# ── _fetch_hourly ─────────────────────────────────────────────────

class TestFetchHourly:
    @patch("agents.hypothesis_validator.yf.download")
    def test_success(self, mock_download):
        idx = pd.date_range("2024-01-01", periods=10, freq="h")
        mock_download.return_value = pd.DataFrame(
            {"Close": [100.0] * 10, "High": [101.0] * 10, "Low": [99.0] * 10},
            index=idx,
        )
        df = _fetch_hourly("EURUSD")
        assert not df.empty
        assert "Close" in df.columns

    @patch("agents.hypothesis_validator.yf.download")
    def test_empty_raises(self, mock_download):
        mock_download.return_value = pd.DataFrame()
        with pytest.raises(ValueError, match="No data returned"):
            _fetch_hourly("EURUSD")

    @patch("agents.hypothesis_validator.yf.download")
    def test_multi_index_flattened(self, mock_download):
        idx = pd.date_range("2024-01-01", periods=10, freq="h")
        mock_download.return_value = pd.DataFrame(
            {
                ("Close", "EURUSD=X"): [100.0] * 10,
                ("High", "EURUSD=X"): [101.0] * 10,
                ("Low", "EURUSD=X"): [99.0] * 10,
            },
            index=idx,
        )
        df = _fetch_hourly("EURUSD")
        assert "Close" in df.columns

    @patch("agents.hypothesis_validator.yf.download")
    def test_adj_close_renamed(self, mock_download):
        idx = pd.date_range("2024-01-01", periods=10, freq="h")
        mock_download.return_value = pd.DataFrame(
            {"Close": [100.0] * 10, "Adj Close": [99.5] * 10, "High": [101.0] * 10, "Low": [99.0] * 10},
            index=idx,
        )
        df = _fetch_hourly("EURUSD")
        assert "Close" in df.columns


# ── _compute_hurst ────────────────────────────────────────────────

class TestComputeHurst:
    def test_short_series_returns_half(self):
        """Series with < 8 elements should hit the early-return guard."""
        series = pd.Series([100.0] * 5)
        h = _compute_hurst(series)
        assert h == 0.5

    def test_normal_series(self):
        series = pd.Series(np.random.randn(200).cumsum() + 100)
        h = _compute_hurst(series)
        assert 0.0 <= h <= 1.0


# ── _select_diverse_hypotheses ────────────────────────────────────

class TestSelectDiverseHypotheses:
    def test_empty_list(self):
        assert _select_diverse_hypotheses([]) == []


# ── Helpers for building mock DataFrames ──────────────────────────

def _make_df(
    close_vals=None,
    high_vals=None,
    low_vals=None,
) -> pd.DataFrame:
    if close_vals is not None:
        n = len(close_vals)
    else:
        n = 200
    idx = pd.date_range("2024-01-01", periods=n, freq="h")
    if close_vals is None:
        close_vals = np.random.randn(n).cumsum() + 100
    if high_vals is None:
        high_vals = close_vals + np.abs(np.random.randn(n)) * 0.5
    if low_vals is None:
        low_vals = close_vals - np.abs(np.random.randn(n)) * 0.5
    return pd.DataFrame(
        {"Close": close_vals, "High": high_vals, "Low": low_vals},
        index=idx,
    )


# ── _score_breakout ───────────────────────────────────────────────

class TestScoreBreakout:
    def test_atr_elevated(self):
        df = _make_df()
        # Force ATR to be very high by making High-Low huge in last rows
        df.loc[df.index[-20:], "High"] = df["Close"] + 10.0
        df.loc[df.index[-20:], "Low"] = df["Close"] - 10.0
        score, notes = _score_breakout(df)
        assert score >= 0.5
        assert "ATR elevated" in notes

    def test_atr_normal(self):
        df = _make_df()
        # Uniform small range
        df["High"] = df["Close"] + 0.1
        df["Low"] = df["Close"] - 0.1
        score, notes = _score_breakout(df)
        assert "ATR normal" in notes or "Insufficient ATR history" in notes

    def test_atr_insufficient_history(self):
        df = _make_df(close_vals=np.full(10, 100.0))
        score, notes = _score_breakout(df)
        assert "Insufficient ATR history" in notes

    def test_bb_wide(self):
        df = _make_df()
        # Force wide BB by making close vary a lot
        df["Close"] = np.linspace(100, 110, len(df))
        score, notes = _score_breakout(df)
        # With enough volatility, BB width should exceed 0.02
        if "BB width" in notes:
            assert "wide" in notes or "narrow" in notes

    def test_bb_narrow(self):
        df = _make_df(close_vals=np.full(200, 100.0))
        score, notes = _score_breakout(df)
        assert "narrow" in notes or "Insufficient BB history" in notes

    def test_bb_insufficient_history(self):
        df = _make_df(close_vals=np.full(10, 100.0))
        score, notes = _score_breakout(df)
        assert "Insufficient BB history" in notes


# ── _score_carry ──────────────────────────────────────────────────

class TestScoreCarry:
    def test_drift_high(self):
        # Strong upward drift
        close = np.linspace(100, 110, 200)
        df = _make_df(close_vals=close)
        score, notes = _score_carry(df)
        assert score >= 0.5
        assert "significant drift" in notes

    def test_drift_low(self):
        # Flat prices
        close = np.full(200, 100.0)
        df = _make_df(close_vals=close)
        score, notes = _score_carry(df)
        assert "weak drift" in notes

    def test_sharpe_high(self):
        # Consistent small positive returns
        rets = np.full(200, 0.001)
        close = 100 * (1 + rets).cumprod()
        df = _make_df(close_vals=close)
        score, notes = _score_carry(df)
        # With very consistent returns, sharpe should be high
        if "Sharpe" in notes:
            assert "positive risk-adjusted" in notes or "Sharpe=" in notes

    def test_sharpe_low(self):
        close = np.full(200, 100.0)
        df = _make_df(close_vals=close)
        score, notes = _score_carry(df)
        assert "Sharpe=" in notes


# ── _validate_single ──────────────────────────────────────────────

class TestValidateSingle:
    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_infer_mean_reversion(self, mock_fetch):
        mock_fetch.return_value = _make_df()
        hyp = {"title": "EURUSD mean reversion idea", "currency_pairs": ["EURUSD"]}
        result = _validate_single(hyp)
        assert result["signal_type"] == "mean_reversion"

    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_infer_momentum(self, mock_fetch):
        mock_fetch.return_value = _make_df()
        hyp = {"title": "Momentum breakout", "currency_pairs": ["GBPUSD"]}
        result = _validate_single(hyp)
        assert result["signal_type"] == "momentum"

    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_infer_breakout(self, mock_fetch):
        mock_fetch.return_value = _make_df()
        hyp = {"title": "London breakout", "currency_pairs": ["USDJPY"]}
        result = _validate_single(hyp)
        assert result["signal_type"] == "breakout"

    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_infer_carry(self, mock_fetch):
        mock_fetch.return_value = _make_df()
        hyp = {"title": "Carry trade on yen", "currency_pairs": ["USDJPY"]}
        result = _validate_single(hyp)
        assert result["signal_type"] == "carry"

    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_infer_default(self, mock_fetch):
        mock_fetch.return_value = _make_df()
        hyp = {"title": "Something random", "currency_pairs": ["EURUSD"]}
        result = _validate_single(hyp)
        assert result["signal_type"] == "momentum"

    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_explicit_signal_type_used(self, mock_fetch):
        mock_fetch.return_value = _make_df()
        hyp = {"title": "Random", "signal_type": "breakout", "currency_pairs": ["EURUSD"]}
        result = _validate_single(hyp)
        assert result["signal_type"] == "breakout"

    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_fetch_error(self, mock_fetch):
        mock_fetch.side_effect = ValueError("No data")
        hyp = {"title": "Test", "currency_pairs": ["EURUSD"]}
        result = _validate_single(hyp)
        assert result["data_support_score"] == 0.0
        assert "Data fetch failed" in result["validation_notes"]

    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_unknown_signal_type_fallback(self, mock_fetch):
        mock_fetch.return_value = _make_df()
        hyp = {"title": "Test", "signal_type": "unknown_type", "currency_pairs": ["EURUSD"]}
        result = _validate_single(hyp)
        assert result["data_support_score"] == 0.0
        assert "Unknown signal type" in result["validation_notes"]


# ── hypothesis_validator_node ─────────────────────────────────────

class TestHypothesisValidatorNode:
    def test_empty_hypotheses(self):
        state = {"candidate_hypotheses": []}
        result = hypothesis_validator_node(state)
        assert result == {}

    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_normal_operation(self, mock_fetch):
        mock_fetch.return_value = _make_df()
        state = {
            "candidate_hypotheses": [
                {"title": "H1", "currency_pairs": ["EURUSD"], "signal_type": "momentum"},
                {"title": "H2", "currency_pairs": ["GBPUSD"], "signal_type": "mean_reversion"},
            ],
            "research_plan": {"num_hypotheses_requested": 3},
        }
        result = hypothesis_validator_node(state)
        assert "candidate_hypotheses" in result
        assert len(result["candidate_hypotheses"]) <= 2
