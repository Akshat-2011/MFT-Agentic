import yfinance as yf
import pandas as pd

def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high_low = df['High'] - df['Low']
    high_close = abs(df['High'] - df['Close'].shift())
    low_close = abs(df['Low'] - df['Close'].shift())
    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
    return tr.rolling(period).mean()

def get_recent_fx_summary(pairs: list[str], period: str = "1mo") -> str:
    summaries = []
    for pair in pairs:
        ticker = yf.Ticker(pair)
        hist = ticker.history(period=period)
        if not hist.empty:
            latest = hist.iloc[-1]
            change = (latest["Close"] - hist.iloc[0]["Close"]) / hist.iloc[0]["Close"] * 100
            atr = compute_atr(hist).iloc[-1]
            atr_3mo_avg = compute_atr(hist, period=14).rolling(90).mean().iloc[-1] if len(hist) > 90 else atr
            regime = "elevated" if atr > atr_3mo_avg * 1.2 else "normal" if atr > atr_3mo_avg * 0.8 else "compressed"
            summaries.append(
                f"{pair}: Close={latest['Close']:.5f}, 1mo change={change:.2f}%, ATR14={atr:.5f} ({regime})"
            )
        else:
            summaries.append(f"{pair}: No data")
    return "\n".join(summaries)

def get_vix_summary() -> str:
    vix = yf.Ticker("^VIX").history(period="5d")
    if not vix.empty:
        latest = vix.iloc[-1]['Close']
        level = "high" if latest > 25 else "elevated" if latest > 20 else "low"
        return f"VIX: {latest:.2f} ({level})"
    return "VIX: No data"
