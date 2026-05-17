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
    arr = series.to_numpy()
    tau = [np.std(arr[lag:] - arr[:-lag]) for lag in lags]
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


def _extract_session(title: str) -> str:
    """Infer trading session from hypothesis title."""
    text = title.lower()
    if any(word in text for word in ["tokyo", "asian"]):
        return "tokyo"
    if any(word in text for word in ["london", "european"]):
        return "london"
    if any(word in text for word in ["new york", "ny ", "us session", "american"]):
        return "new_york"
    return "unspecified"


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

    h["signal_type"] = signal_type
    h["session"] = _extract_session(h.get("title", ""))
    h["data_support_score"] = score
    h["validation_notes"] = notes
    logger.info("Validator | %s %s | score=%.2f", pair, signal_type, score)
    return h


def _select_diverse_hypotheses(hypotheses: list[dict], max_count: int = 3) -> list[dict]:
    """Greedy selection that deduplicates exact clones and prefers diversity.

    Each selected hypothesis must have a unique (pair, session, signal_type)
    combination.  This prevents the user from being shown three identical
    mean-reversion ideas on the same pair.
    """
    if not hypotheses:
        return []

    selected = []
    seen_combos: set[tuple[str, str, str]] = set()

    for h in hypotheses:
        pair = (
            h.get("currency_pairs", [""])[0].upper().replace("=X", "")
            if h.get("currency_pairs")
            else ""
        )
        session = h.get("session", "unspecified")
        signal = h.get("signal_type", "unknown")
        combo = (pair, session, signal)

        if combo not in seen_combos:
            selected.append(h)
            seen_combos.add(combo)
            if len(selected) >= max_count:
                break

    return selected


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

    # Apply diversity filter so the user sees varied ideas, not clones
    max_count = state.get("research_plan", {}).get("num_hypotheses_requested", 3)
    diverse = _select_diverse_hypotheses(validated, max_count=max_count)

    logger.info(
        "Node | hypothesis_validator | done | diverse=%d/validated=%d | %.2fs",
        len(diverse),
        len(validated),
        time.time() - t0,
    )
    return {"candidate_hypotheses": diverse}
