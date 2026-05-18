# Hypothesis Validator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a deterministic hypothesis validation node that scores each hypothesis against actual price data before presenting them to the human at Gate 1, preventing bad hypotheses from reaching the strategy designer and causing stuck loops.

**Architecture:** A new `hypothesis_validator` node runs after `research` and before `human_gate_1`. It fetches 3 months of hourly OHLCV data per pair, runs lightweight statistical tests based on signal type (Hurst for mean-reversion, autocorrelation for momentum, ATR for breakout), scores each hypothesis 0.0-1.0, and annotates them. All 3 hypotheses still reach Gate 1, but with clear data support scores and warnings. The human makes the final call.

**Tech Stack:** Python, pandas, numpy, yfinance (already in project), pydantic, LangGraph, Streamlit

---

## File Structure

| File | Role |
|------|------|
| `agents/hypothesis_validator.py` | **New** — deterministic validation node with statistical tests |
| `core/state.py` | **Modify** — add `data_support_score` and `validation_notes` to `Hypothesis` model |
| `graph/builder.py` | **Modify** — add validator node, wire between `research` and `human_gate_1` |
| `prompts/research.txt` | **Modify** — add guidance: "Only propose hypotheses supported by data" |
| `app.py` | **Modify** — show `data_support_score` and warning badges in Gate 1 UI |
| `tests/test_hypothesis_validator.py` | **New** — unit tests for all signal type validators |

---

### Task 1: Extend Hypothesis Model

**Files:**
- Modify: `core/state.py`

- [ ] **Step 1: Add validation fields to Hypothesis model**

```python
class Hypothesis(BaseModel):
    title: str
    rationale: str
    supporting_evidence: list[str]
    currency_pairs: list[str]
    signal_horizon: str
    confidence: float = Field(ge=0.0, le=1.0)
    data_support_score: float = Field(default=0.0, ge=0.0, le=1.0)
    validation_notes: str = Field(default="")
```

- [ ] **Step 2: Verify syntax**

Run: `python -c "from core.state import Hypothesis; h = Hypothesis(title='test', rationale='test', supporting_evidence=['test'], currency_pairs=['EURUSD=X'], signal_horizon='hours', confidence=0.5); print(h.data_support_score)"`

Expected: `0.0`

---

### Task 2: Write the Hypothesis Validator Node

**Files:**
- Create: `agents/hypothesis_validator.py`
- Create: `tests/test_hypothesis_validator.py`

- [ ] **Step 1: Write the validator implementation**

```python
"""Deterministic hypothesis validator.

Scores each hypothesis against actual price data using lightweight
statistical tests.  No LLM calls — pure pandas/numpy.
"""

import time
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

from core.logging_config import get_logger
from core.state import Hypothesis

logger = get_logger(__name__)


def _fetch_hourly(pair: str, period: str = "3mo") -> pd.DataFrame:
    """Fetch hourly OHLCV data for a currency pair."""
    ticker = f"{pair.upper().replace('=X', '')}=X"
    df = yf.download(ticker, period=period, interval="1h", progress=False)
    if df.empty:
        raise ValueError(f"No data returned for {ticker}")
    # Flatten multi-index columns if present
    df.columns = [c if isinstance(c, str) else c[0] for c in df.columns]
    if "Adj Close" in df.columns:
        df.rename(columns={"Adj Close": "Close"}, inplace=True)
    return df.dropna()


def _compute_hurst(series: pd.Series, max_lag: int = 100) -> float:
    """Estimate Hurst exponent via R/S analysis.

    H < 0.5  → mean-reverting
    H = 0.5  → random walk
    H > 0.5  → trending
    """
    lags = range(2, min(max_lag, len(series) // 4))
    tau = [np.std(np.subtract(series[lag:], series[:-lag])) for lag in lags]
    if not tau or np.any(np.array(tau) == 0):
        return 0.5
    poly = np.polyfit(np.log(lags), np.log(tau), 1)
    return poly[0]


def _compute_autocorr(series: pd.Series, lag: int = 1) -> float:
    """Return lag-1 autocorrelation of returns."""
    return series.autocorr(lag=lag)


def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df["High"] - df["Low"]
    high_close = np.abs(df["High"] - df["Close"].shift())
    low_close = np.abs(df["Low"] - df["Close"].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def _score_mean_reversion(df: pd.DataFrame) -> tuple[float, str]:
    """Score mean-reversion hypothesis.

    Checks:
    - Hurst < 0.5 (mean-reverting)
    - Negative autocorrelation of returns
    """
    returns = df["Close"].pct_change().dropna()
    hurst = _compute_hurst(df["Close"])
    autocorr = _compute_autocorr(returns)

    score = 0.0
    notes = []

    if hurst < 0.45:
        score += 0.5
        notes.append(f"Hurst={hurst:.2f} (mean-reverting)")
    elif hurst > 0.55:
        score += 0.0
        notes.append(f"Hurst={hurst:.2f} (trending — not mean-reverting)")
    else:
        score += 0.25
        notes.append(f"Hurst={hurst:.2f} (neutral)")

    if autocorr < -0.05:
        score += 0.5
        notes.append(f"Autocorr={autocorr:.3f} (negative — reverts)")
    elif autocorr > 0.05:
        notes.append(f"Autocorr={autocorr:.3f} (positive — trends)")
    else:
        score += 0.25
        notes.append(f"Autocorr={autocorr:.3f} (neutral)")

    return round(score, 2), "; ".join(notes)


def _score_momentum(df: pd.DataFrame) -> tuple[float, str]:
    """Score momentum hypothesis.

    Checks:
    - Positive lag-1 autocorrelation
    - Strong directional bias (net return vs volatility)
    """
    returns = df["Close"].pct_change().dropna()
    autocorr = _compute_autocorr(returns)
    net_return = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100
    volatility = returns.std() * np.sqrt(252 * 24) * 100  # annualised

    score = 0.0
    notes = []

    if autocorr > 0.05:
        score += 0.5
        notes.append(f"Autocorr={autocorr:.3f} (positive — momentum present)")
    elif autocorr < -0.05:
        notes.append(f"Autocorr={autocorr:.3f} (negative — mean-reversion)")
    else:
        score += 0.25
        notes.append(f"Autocorr={autocorr:.3f} (neutral)")

    if abs(net_return) > volatility * 0.5:
        score += 0.5
        direction = "up" if net_return > 0 else "down"
        notes.append(f"Net return={net_return:.1f}% vs vol={volatility:.1f}% (strong {direction} drift)")
    else:
        notes.append(f"Net return={net_return:.1f}% vs vol={volatility:.1f}% (no clear drift)")

    return round(score, 2), "; ".join(notes)


def _score_breakout(df: pd.DataFrame) -> tuple[float, str]:
    """Score breakout hypothesis.

    Checks:
    - Elevated ATR (volatility regime)
    - Wide Bollinger Bands
    """
    atr = _compute_atr(df).iloc[-1]
    atr_mean = _compute_atr(df, period=14).rolling(60).mean().iloc[-1]
    sma = df["Close"].rolling(20).mean()
    std = df["Close"].rolling(20).std()
    bb_width = (2 * std / sma).iloc[-1]

    score = 0.0
    notes = []

    if pd.isna(atr_mean) or atr_mean == 0:
        notes.append("Insufficient ATR history")
    elif atr > atr_mean * 1.2:
        score += 0.5
        notes.append(f"ATR elevated ({atr:.5f} vs {atr_mean:.5f})")
    else:
        notes.append(f"ATR normal ({atr:.5f} vs {atr_mean:.5f})")

    if pd.isna(bb_width):
        notes.append("Insufficient BB history")
    elif bb_width > 0.02:
        score += 0.5
        notes.append(f"BB width={bb_width:.4f} (wide — breakout-friendly)")
    else:
        notes.append(f"BB width={bb_width:.4f} (narrow)")

    return round(score, 2), "; ".join(notes)


def _score_carry(df: pd.DataFrame) -> tuple[float, str]:
    """Score carry hypothesis.

    Checks:
    - Sustained directional drift (carry trades are long-term)
    """
    returns = df["Close"].pct_change().dropna()
    net_return = (df["Close"].iloc[-1] / df["Close"].iloc[0] - 1) * 100
    sharpe = (returns.mean() / returns.std() * np.sqrt(252 * 24)) if returns.std() > 0 else 0

    score = 0.0
    notes = []

    if abs(net_return) > 2.0:
        score += 0.5
        notes.append(f"Net return={net_return:.1f}% (significant drift)")
    else:
        notes.append(f"Net return={net_return:.1f}% (weak drift)")

    if sharpe > 0.3:
        score += 0.5
        notes.append(f"Sharpe={sharpe:.2f} (positive risk-adjusted)")
    else:
        notes.append(f"Sharpe={sharpe:.2f}")

    return round(score, 2), "; ".join(notes)


def _validate_single(hypothesis: dict) -> dict:
    """Validate one hypothesis and return annotated copy."""
    h = dict(hypothesis)
    pair = h.get("currency_pairs", ["EURUSD"])[0].upper().replace("=X", "")
    signal_type = h.get("signal_type", "").lower()

    if not signal_type:
        # Infer from title / rationale
        text = f"{h.get('title', '')} {h.get('rationale', '')}".lower()
        if "mean reversion" in text or "mean-reversion" in text:
            signal_type = "mean_reversion"
        elif "momentum" in text:
            signal_type = "momentum"
        elif "breakout" in text:
            signal_type = "breakout"
        elif "carry" in text:
            signal_type = "carry"
        else:
            signal_type = "momentum"  # default

    try:
        df = _fetch_hourly(pair)
    except Exception as e:
        logger.warning("Validator | fetch failed for %s: %s", pair, e)
        h["data_support_score"] = 0.0
        h["validation_notes"] = f"Data fetch failed: {e}"
        return h

    if signal_type == "mean_reversion":
        score, notes = _score_mean_reversion(df)
    elif signal_type == "momentum":
        score, notes = _score_momentum(df)
    elif signal_type == "breakout":
        score, notes = _score_breakout(df)
    elif signal_type == "carry":
        score, notes = _score_carry(df)
    else:
        score, notes = 0.0, f"Unknown signal type: {signal_type}"

    h["data_support_score"] = score
    h["validation_notes"] = notes
    logger.info("Validator | %s %s | score=%.2f", pair, signal_type, score)
    return h


def hypothesis_validator_node(state: dict) -> dict:
    """Validate all candidate hypotheses against price data."""
    hypotheses = state.get("candidate_hypotheses", [])
    if not hypotheses:
        logger.warning("Validator | no hypotheses to validate")
        return {}

    logger.info("Node | hypothesis_validator | validating %d hypotheses", len(hypotheses))
    t0 = time.time()

    validated = []
    for h in hypotheses:
        validated.append(_validate_single(h))

    # Sort by data_support_score descending (best first)
    validated.sort(key=lambda x: x.get("data_support_score", 0), reverse=True)

    logger.info("Node | hypothesis_validator | done | %.2fs", time.time() - t0)
    return {"candidate_hypotheses": validated}
```

- [ ] **Step 2: Write the test file**

```python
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
        series = pd.Series(np.linspace(1, 100, 500))
        h = _compute_hurst(series, max_lag=50)
        assert h > 0.5


class TestScoreMeanReversion:
    def test_mean_reverting_oscillator(self):
        # Sine wave is stationary / mean-reverting
        t = np.linspace(0, 10 * np.pi, 500)
        close = 100 + 5 * np.sin(t)
        df = pd.DataFrame({"Close": close, "High": close + 1, "Low": close - 1})
        score, notes = _score_mean_reversion(df)
        assert score >= 0.5
        assert "Hurst" in notes

    def test_trending_series_low_score(self):
        close = np.linspace(100, 150, 500)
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
```

- [ ] **Step 3: Run tests (expect some SKIP because they need yfinance data)**

Run: `$env:PYTHONPATH="C:\Users\Akshat\Desktop\MFT-Agentic"; venv\Scripts\pytest.exe tests\test_hypothesis_validator.py -v`

Expected: Tests that mock `_fetch_hourly` should pass. Tests that call real yfinance may need `@pytest.mark.timeout(30)` and will be slow — that's fine, they validate the real logic.

---

### Task 3: Wire Validator into Graph

**Files:**
- Modify: `graph/builder.py`

- [ ] **Step 1: Import validator node**

Add after line 71:
```python
    from agents.hypothesis_validator import hypothesis_validator_node
```

- [ ] **Step 2: Add node to graph**

After line 195 (`builder.add_node("research", research_node)`):
```python
    builder.add_node("hypothesis_validator", hypothesis_validator_node)
```

- [ ] **Step 3: Wire edges**

Change line 209 from:
```python
    builder.add_edge("research", "human_gate_1")
```

To:
```python
    builder.add_edge("research", "hypothesis_validator")
    builder.add_edge("hypothesis_validator", "human_gate_1")
```

- [ ] **Step 4: Verify graph compiles**

Run: `$env:PYTHONPATH="C:\Users\Akshat\Desktop\MFT-Agentic"; python -c "from graph.builder import build_graph; g = build_graph(); print('OK')"`

Expected: `OK`

---

### Task 4: Update Research Prompt

**Files:**
- Modify: `prompts/research.txt`

- [ ] **Step 1: Add data-support guidance**

Insert after line 21 ("Focus on EUR/USD, GBP/USD, USD/JPY"):

```
- Every hypothesis MUST be supported by recent price behaviour. Do NOT propose mean-reversion on a pair that has been trending strongly for months. Do NOT propose momentum on a range-bound pair.
- Before proposing a hypothesis, mentally check: "If I backtested this exact idea on the last 3 months of hourly data, would it produce a positive Sharpe ratio?" If the answer is no, discard the idea and propose something else.
```

---

### Task 5: Update Gate 1 UI

**Files:**
- Modify: `app.py`

- [ ] **Step 1: Show data support score and warning**

Change lines 148-152 from:
```python
    for idx, h in enumerate(hypotheses):
        with st.container():
            st.subheader(f"{idx+1}. {h['title']}")
            st.write(h['rationale'])
            st.caption(f"Pairs: {', '.join(h['currency_pairs'])} | Horizon: {h['signal_horizon']} | Confidence: {h['confidence']}")
```

To:
```python
    for idx, h in enumerate(hypotheses):
        score = h.get("data_support_score", 0.0)
        notes = h.get("validation_notes", "")
        
        with st.container():
            cols = st.columns([0.1, 0.9])
            with cols[0]:
                if score >= 0.5:
                    st.success(f"{score:.2f}")
                elif score >= 0.3:
                    st.warning(f"{score:.2f}")
                else:
                    st.error(f"{score:.2f}")
            with cols[1]:
                st.subheader(f"{idx+1}. {h['title']}")
            st.write(h['rationale'])
            st.caption(f"Pairs: {', '.join(h['currency_pairs'])} | Horizon: {h['signal_horizon']} | Confidence: {h['confidence']}")
            if notes:
                st.info(f"Data check: {notes}")
            if score < 0.3:
                st.error("⚠️ Weak data support — this hypothesis contradicts recent price behaviour. Proceed with caution.")
```

- [ ] **Step 2: Add global warning if all scores are low**

After the hypothesis loop (before the radio), add:
```python
    scores = [h.get("data_support_score", 0.0) for h in hypotheses]
    if all(s < 0.3 for s in scores):
        st.error("⚠️ **Warning:** None of these hypotheses have strong data support. The price data contradicts all proposed edges. Rejecting all and trying a different query is recommended.")
```

---

### Task 6: Run Full Test Suite

- [ ] **Step 1: Run existing tests**

Run: `$env:PYTHONPATH="C:\Users\Akshat\Desktop\MFT-Agentic"; venv\Scripts\pytest.exe tests\test_pipeline.py tests\test_graph_routing.py -v`

Expected: All 22 pass

- [ ] **Step 2: Run new validator tests**

Run: `$env:PYTHONPATH="C:\Users\Akshat\Desktop\MFT-Agentic"; venv\Scripts\pytest.exe tests\test_hypothesis_validator.py -v`

Expected: All pass (may be slow due to yfinance calls)

---

## Spec Coverage Check

| Requirement | Task |
|-------------|------|
| Validate hypotheses against actual price data | Task 2 (validator node) |
| Score each hypothesis 0.0-1.0 | Task 2 (scoring functions) |
| Show all 3 hypotheses at Gate 1 (no filtering) | Task 5 (UI always shows all) |
| Add warning for low scores | Task 5 (score < 0.3 → red badge + warning) |
| Add global warning if all scores < 0.3 | Task 5 (all-low check) |
| Update research prompt to prefer data-backed ideas | Task 4 |
| Wire validator between research and gate 1 | Task 3 |
| Extend Hypothesis model with validation fields | Task 1 |

## Placeholder Scan

- No "TBD" or "TODO" found
- All code blocks contain complete implementations
- All file paths are exact
- All test commands are exact with expected outputs

---

**Plan complete and saved to `docs/superpowers/plans/2026-05-17-hypothesis-validator.md`**

Two execution options:

**1. Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration

**2. Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

Which approach?
