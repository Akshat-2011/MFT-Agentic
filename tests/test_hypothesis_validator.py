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
    _extract_session,
    _select_diverse_hypotheses,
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
    @patch("agents.hypothesis_validator._validate_single")
    def test_sorts_by_score(self, mock_validate):
        def side_effect(h):
            h = dict(h)
            h["data_support_score"] = h.get("confidence", 0.5)
            h["signal_type"] = "mean_reversion"
            h["session"] = "london"
            h["validation_notes"] = "mock"
            return h

        mock_validate.side_effect = side_effect

        state = {
            "candidate_hypotheses": [
                {"title": "A", "rationale": "Mean reversion", "currency_pairs": ["EURUSD"], "signal_horizon": "hours", "confidence": 0.9},
                {"title": "B", "rationale": "Mean reversion", "currency_pairs": ["USDJPY"], "signal_horizon": "hours", "confidence": 0.8},
                {"title": "C", "rationale": "Mean reversion", "currency_pairs": ["GBPUSD"], "signal_horizon": "hours", "confidence": 0.7},
            ]
        }
        result = hypothesis_validator_node(state)
        hyps = result["candidate_hypotheses"]
        assert len(hyps) == 3
        # Should be sorted by score descending
        scores = [h["data_support_score"] for h in hyps]
        assert scores == sorted(scores, reverse=True)


class TestExtractSession:
    def test_tokyo(self):
        assert _extract_session("USDJPY Momentum (Tokyo Session)") == "tokyo"
        assert _extract_session("Asian Range Breakout") == "tokyo"

    def test_london(self):
        assert _extract_session("EURUSD Mean Reversion (London Session)") == "london"
        assert _extract_session("European Open Momentum") == "london"

    def test_new_york(self):
        assert _extract_session("GBPUSD Breakout (New York Session)") == "new_york"
        assert _extract_session("USDJPY Carry (US Session)") == "new_york"
        assert _extract_session("EURUSD Momentum (NY Open)") == "new_york"

    def test_unspecified(self):
        assert _extract_session("Generic Mean Reversion") == "unspecified"


class TestSelectDiverseHypotheses:
    def test_prefers_diversity_over_clones(self):
        hypotheses = [
            {"title": "A", "currency_pairs": ["EURUSD"], "session": "london", "signal_type": "mean_reversion", "data_support_score": 0.9},
            {"title": "B", "currency_pairs": ["EURUSD"], "session": "london", "signal_type": "mean_reversion", "data_support_score": 0.85},
            {"title": "C", "currency_pairs": ["USDJPY"], "session": "tokyo", "signal_type": "momentum", "data_support_score": 0.8},
            {"title": "D", "currency_pairs": ["GBPUSD"], "session": "new_york", "signal_type": "breakout", "data_support_score": 0.75},
        ]
        selected = _select_diverse_hypotheses(hypotheses, max_count=3)
        assert len(selected) == 3
        # A is picked first (highest score)
        assert selected[0]["title"] == "A"
        # B is a clone of A, so C and D should be picked next despite lower scores
        titles = {h["title"] for h in selected}
        assert "C" in titles
        assert "D" in titles
        assert "B" not in titles

    def test_drops_exact_clones_even_if_under_quota(self):
        hypotheses = [
            {"title": "A", "currency_pairs": ["EURUSD"], "session": "london", "signal_type": "mean_reversion", "data_support_score": 0.9},
            {"title": "B", "currency_pairs": ["EURUSD"], "session": "london", "signal_type": "mean_reversion", "data_support_score": 0.85},
        ]
        selected = _select_diverse_hypotheses(hypotheses, max_count=3)
        # Exact clone is dropped even though we asked for 3
        assert len(selected) == 1
        assert selected[0]["title"] == "A"

    def test_respects_max_count(self):
        hypotheses = [
            {"title": "A", "currency_pairs": ["EURUSD"], "session": "london", "signal_type": "mean_reversion", "data_support_score": 0.9},
            {"title": "B", "currency_pairs": ["USDJPY"], "session": "tokyo", "signal_type": "momentum", "data_support_score": 0.8},
            {"title": "C", "currency_pairs": ["GBPUSD"], "session": "new_york", "signal_type": "breakout", "data_support_score": 0.7},
            {"title": "D", "currency_pairs": ["AUDUSD"], "session": "london", "signal_type": "carry", "data_support_score": 0.6},
        ]
        selected = _select_diverse_hypotheses(hypotheses, max_count=2)
        assert len(selected) == 2
        assert selected[0]["title"] == "A"
        assert selected[1]["title"] == "B"


class TestHypothesisValidatorNodeDiversity:
    @patch("agents.hypothesis_validator._validate_single")
    def test_filters_to_diverse_set(self, mock_validate):
        def side_effect(h):
            h = dict(h)
            h["data_support_score"] = 0.75
            h["signal_type"] = h.get("rationale", "").lower().split()[0] if h.get("rationale") else "unknown"
            h["session"] = _extract_session(h.get("title", ""))
            h["validation_notes"] = "mock"
            return h

        mock_validate.side_effect = side_effect

        state = {
            "research_plan": {"num_hypotheses_requested": 3},
            "candidate_hypotheses": [
                {"title": "EURUSD Mean Reversion (London)", "rationale": "Mean reversion", "currency_pairs": ["EURUSD"], "signal_horizon": "hours", "confidence": 0.5},
                {"title": "EURUSD Mean Reversion (London)", "rationale": "Mean reversion", "currency_pairs": ["EURUSD"], "signal_horizon": "hours", "confidence": 0.5},
                {"title": "USDJPY Breakout (Tokyo)", "rationale": "Breakout", "currency_pairs": ["USDJPY"], "signal_horizon": "hours", "confidence": 0.5},
                {"title": "GBPUSD Carry (New York)", "rationale": "Carry", "currency_pairs": ["GBPUSD"], "signal_horizon": "hours", "confidence": 0.5},
            ]
        }
        result = hypothesis_validator_node(state)
        hyps = result["candidate_hypotheses"]
        assert len(hyps) == 3
        # Clone is dropped, so we should see 3 different pairs
        pairs = [h["currency_pairs"][0] for h in hyps]
        assert len(set(pairs)) == 3
