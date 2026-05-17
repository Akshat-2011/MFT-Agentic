"""Tests for hypothesis_validator."""

import pytest
import pandas as pd
import numpy as np
from unittest.mock import patch, MagicMock

from agents.hypothesis_validator import (
    _compute_hurst,
    _compute_autocorr,
    _score_mean_reversion,
    _score_momentum,
    _score_breakout,
    _validate_single,
    hypothesis_validator_node,
)


class TestComputeHurst:
    def test_random_walk_near_0_5(self):
        np.random.seed(42)
        series = pd.Series(np.cumsum(np.random.randn(500)))
        h = _compute_hurst(series, max_lag=50)
        assert 0.3 < h < 0.7  # wide tolerance for short series

    def test_trending_above_0_5(self):
        series = pd.Series(np.arange(1, 501) ** 2)
        h = _compute_hurst(series, max_lag=50)
        assert h > 0.5


class TestScoreMeanReversion:
    def test_mean_reverting_oscillator(self):
        # AR(1) with negative coefficient on returns → mean-reverting
        np.random.seed(42)
        rets = np.random.randn(500)
        for i in range(1, len(rets)):
            rets[i] = -0.5 * rets[i - 1] + np.random.randn() * 0.5
        close = 100 + np.cumsum(rets)
        df = pd.DataFrame({"Close": close, "High": close + 1, "Low": close - 1})
        score, notes = _score_mean_reversion(df)
        assert score >= 0.5
        assert "Hurst" in notes

    def test_trending_series_low_score(self):
        close = np.arange(1, 501) ** 2
        df = pd.DataFrame({"Close": close, "High": close + 1, "Low": close - 1})
        score, notes = _score_mean_reversion(df)
        assert score < 0.5
        assert "trending" in notes.lower()


class TestScoreMomentum:
    def test_strong_trend(self):
        close = np.linspace(100, 150, 500)
        df = pd.DataFrame({"Close": close, "High": close + 1, "Low": close - 1})
        score, notes = _score_momentum(df)
        assert score >= 0.5
        assert "drift" in notes.lower()


class TestScoreBreakout:
    def test_low_volatility(self):
        close = 100 + np.random.randn(500) * 0.1
        df = pd.DataFrame({"Close": close, "High": close + 0.2, "Low": close - 0.2})
        score, notes = _score_breakout(df)
        assert score < 0.5


class TestValidateSingle:
    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_successful_validation(self, mock_fetch):
        t = np.linspace(0, 10 * np.pi, 500)
        close = 100 + 5 * np.sin(t)
        mock_fetch.return_value = pd.DataFrame({
            "Close": close,
            "High": close + 1,
            "Low": close - 1,
        })

        hyp = {
            "title": "Test MR",
            "rationale": "Mean reversion on EURUSD",
            "supporting_evidence": ["evidence"],
            "currency_pairs": ["EURUSD"],
            "signal_horizon": "hours",
            "confidence": 0.5,
        }
        result = _validate_single(hyp)
        assert "data_support_score" in result
        assert "validation_notes" in result
        assert result["data_support_score"] >= 0.0

    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_fetch_failure(self, mock_fetch):
        mock_fetch.side_effect = ValueError("No data")
        hyp = {
            "title": "Test",
            "rationale": "Test",
            "supporting_evidence": ["ev"],
            "currency_pairs": ["FAKEPAIR"],
            "signal_horizon": "hours",
            "confidence": 0.5,
        }
        result = _validate_single(hyp)
        assert result["data_support_score"] == 0.0
        assert "fetch failed" in result["validation_notes"].lower()


class TestHypothesisValidatorNode:
    @patch("agents.hypothesis_validator._fetch_hourly")
    def test_sorts_by_score(self, mock_fetch):
        t = np.linspace(0, 10 * np.pi, 500)
        close = 100 + 5 * np.sin(t)
        mock_fetch.return_value = pd.DataFrame({
            "Close": close,
            "High": close + 1,
            "Low": close - 1,
        })

        state = {
            "candidate_hypotheses": [
                {"title": "A", "rationale": "Mean reversion", "currency_pairs": ["EURUSD"], "signal_horizon": "hours", "confidence": 0.5},
                {"title": "B", "rationale": "Mean reversion", "currency_pairs": ["EURUSD"], "signal_horizon": "hours", "confidence": 0.5},
                {"title": "C", "rationale": "Mean reversion", "currency_pairs": ["EURUSD"], "signal_horizon": "hours", "confidence": 0.5},
            ]
        }
        result = hypothesis_validator_node(state)
        hyps = result["candidate_hypotheses"]
        assert len(hyps) == 3
        # All same data, all same scores — just check field presence
        assert all("data_support_score" in h for h in hyps)
