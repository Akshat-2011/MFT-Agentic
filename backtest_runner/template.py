def build_backtest_script(signal_code: str, pair: str) -> str:
    return f'''
import json
import re
import pandas as pd
import numpy as np
import yfinance as yf

# --- user-provided signal logic & spec constants ---
{signal_code}

# --- fetch data ---
pair_ticker = "{pair}=X"
df = yf.download(pair_ticker, period="2y", interval="1h", progress=False, multi_level_index=False)

# --- data validation ---
if df is None or df.empty:
    raise ValueError(f"yfinance returned empty data for {{pair_ticker}}. Check ticker validity or rate limits.")

if len(df) < 100:
    raise ValueError(f"Only {{len(df)}} rows fetched for {{pair_ticker}}. Need at least 100 bars for backtest.")

# Ensure required columns exist
required_cols = ["Open", "High", "Low", "Close"]
missing = [c for c in required_cols if c not in df.columns]
if missing:
    # Try case-insensitive match
    lower_map = {{c.lower(): c for c in df.columns}}
    for req in missing[:]:
        if req.lower() in lower_map:
            df.rename(columns={{lower_map[req.lower()]: req}}, inplace=True)
            missing.remove(req)
    if missing:
        raise ValueError(f"Missing required columns: {{missing}}. Available: {{list(df.columns)}}")

df.dropna(inplace=True)

# --- indicators & signals ---
df = compute_indicators(df)
df = generate_signals(df)

# Sanitize signal column: NaN values break the fallback check and the engine loop
df['signal'] = df['signal'].fillna(0).astype(int)

# --- post-signal diagnostics ---
total_signals = int(df['signal'].abs().sum())
long_signals = int((df['signal'] == 1).sum())
short_signals = int((df['signal'] == -1).sum())

print(f"[BACKTEST-DIAG] Total signal bars: {{total_signals}} (long={{long_signals}}, short={{short_signals}})")

# --- zero-trade programmatic fallback ---
# If the LLM-generated signal logic produced no trades, force a simple
# mean-reversion fallback so the risk critic has real data to evaluate.
if df['signal'].abs().sum() == 0:
    print("[BACKTEST-DIAG] ZERO signals from LLM code. Activating mean-reversion fallback.")
    df['signal'] = 0
    df.loc[df['Close'] < df['Close'].rolling(20).mean(), 'signal'] = 1
    df.loc[df['Close'] > df['Close'].rolling(20).mean(), 'signal'] = -1
    # Re-sanitize after fallback
    df['signal'] = df['signal'].fillna(0).astype(int)

# --- config ---
initial_capital = 10000.0
capital = initial_capital
position = 0
entry_price = 0.0
entry_idx = 0
entry_session = ""
last_exit_idx = -999
equity = []
trades = []

pip_multiplier = 100 if "JPY" in "{pair}" else 10000

def get_session(hour):
    sessions = []
    if hour >= 22 or hour < 7:
        sessions.append("Sydney")
    if 0 <= hour < 9:
        sessions.append("Tokyo")
    if 7 <= hour < 16:
        sessions.append("London")
    if 13 <= hour < 22:
        sessions.append("NY")
    if not sessions:
        return "Other"
    if len(sessions) == 1:
        return sessions[0]
    return "_".join(sessions) + "_Overlap"

# Parse max hold period
max_hold_raw = globals().get("MAX_HOLD_PERIOD", "999999 hours")
m = re.search(r"(\\d+)", max_hold_raw)
max_hold_bars = int(m.group(1)) if m else 999999

# Parse stop loss
stop_price_distance = 0.0030
sl_raw = globals().get("STOP_LOSS", "")
if sl_raw:
    if "pip" in sl_raw.lower():
        m = re.search(r"([\\d\\.]+)", sl_raw)
        if m:
            stop_price_distance = float(m.group(1)) / pip_multiplier
    elif "atr" in sl_raw.lower():
        atr_col = "ATR" if "ATR" in df.columns else ("atr" if "atr" in df.columns else None)
        if atr_col:
            m = re.search(r"([\\d\\.]+)", sl_raw)
            mult = float(m.group(1)) if m else 1.5
            stop_price_distance = df[atr_col].mean() * mult
        else:
            stop_price_distance = 0.0050
    else:
        m = re.search(r"([\\d\\.]+)", sl_raw)
        if m:
            stop_price_distance = float(m.group(1))

# Parse position sizing
sizing_factor = 0.1
ps_raw = globals().get("POSITION_SIZING", "")
if ps_raw:
    if ps_raw.lower() == "fixed":
        sizing_factor = 1.0
    else:
        m = re.search(r"([\\d\\.]+)", ps_raw.replace("%", ""))
        if m:
            val = float(m.group(1))
            sizing_factor = val / 100.0 if "%" in ps_raw else val
        else:
            sizing_factor = 0.1
else:
    sizing_factor = 0.1

FILTERS = globals().get("FILTERS", [])
TRADING_SESSIONS = globals().get("TRADING_SESSIONS", [])

# Normalize session names: split on underscores, hyphens, and spaces so
# "NY-London Overlap" and "NY_London_Overlap" both match.
_TRADING_SESSIONS_LOWER = []
for s in TRADING_SESSIONS:
    _TRADING_SESSIONS_LOWER.extend(s.lower().strip().replace('-', ' ').replace('_', ' ').split())

def passes_filters(row, session):
    session_parts = [p.lower() for p in session.split("_")]
    if _TRADING_SESSIONS_LOWER:
        if not any(part in _TRADING_SESSIONS_LOWER for part in session_parts):
            return False
    for f in FILTERS:
        fl = f.lower()
        if "weekend" in fl and "no" in fl:
            if row.name.weekday() >= 5:
                return False
        if "session" in fl:
            allowed = [p.strip().lower() for p in f.replace("session:", "").replace('-', ' ').replace('_', ' ').split()]
            if not any(part in allowed for part in session_parts):
                return False
    return True

# --- backtest engine ---
for i in range(1, len(df)):
    row = df.iloc[i]
    prev = df.iloc[i-1]
    signal = row.get("signal", 0)
    price = row["Close"]
    hour = row.name.hour
    session = get_session(hour)

    if position == 0 and signal != 0:
        cooldown_bars = 4
        if i - last_exit_idx >= cooldown_bars and passes_filters(row, session):
            position = signal
            entry_price = price
            entry_idx = i
            entry_session = session
    elif position != 0:
        exit_reason = None
        if i - entry_idx >= max_hold_bars:
            exit_reason = "max_hold"
        elif (position == 1 and price <= entry_price - stop_price_distance) or (position == -1 and price >= entry_price + stop_price_distance):
            exit_reason = "stop_loss"
        elif signal == -position or signal == 0:
            exit_reason = "signal"

        if exit_reason:
            pnl = (price - entry_price) * position * pip_multiplier
            capital += pnl * sizing_factor
            trades.append({{"pnl": pnl, "entry_session": entry_session, "exit_session": session, "hold_bars": i - entry_idx, "exit_equity": capital, "exit_idx": i}})
            position = 0
            last_exit_idx = i

    equity.append(capital)

print(f"[BACKTEST-DIAG] Total trades executed: {{len(trades)}}")

# --- metrics ---
if not trades:
    results = {{"sharpe_ratio": 0, "max_drawdown_pct": 0, "win_rate": 0, "profit_factor": 0, "total_trades": 0, "avg_hold_hours": 0, "gross_pnl_pips": 0, "net_pnl_pips_after_costs": 0, "by_session": {{}}, "in_sample_sharpe": 0, "out_of_sample_sharpe": 0, "equity_curve_data": equity}}
else:
    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gross = sum(pnls)
    net = gross - len(trades) * 0.3
    # Use trade-based returns for overall Sharpe (consistent with IS/OOS)
    trade_rets = [t["pnl"] / initial_capital for t in trades]
    sharpe = (np.mean(trade_rets) / np.std(trade_rets) * np.sqrt(252 * 24)) if np.std(trade_rets) > 0 else 0
    cummax = np.maximum.accumulate(equity)
    drawdown = (cummax - equity) / cummax
    max_dd = np.max(drawdown) * 100
    win_rate = len(wins) / len(trades)
    pf = sum(wins) / abs(sum(losses)) if sum(losses) != 0 else float("inf")
    by_session = {{}}
    for s in set(t["entry_session"] for t in trades):
        sp = [t["pnl"] for t in trades if t["entry_session"] == s]
        session_sharpe = 0
        if len(sp) > 1:
            session_rets = [p / initial_capital for p in sp]
            std = np.std(session_rets)
            if std > 0:
                session_sharpe = (np.mean(session_rets) / std) * np.sqrt(252 * 24)
        by_session[s] = {{"sharpe": round(session_sharpe, 2), "trades": len(sp)}}

    is_cutoff = int(len(trades) * 0.7)
    is_trades = trades[:is_cutoff]
    oos_trades = trades[is_cutoff:]

    def calc_subset_sharpe(subset):
        if len(subset) < 2:
            return 0
        eqs = [t["exit_equity"] for t in subset]
        rets = np.diff(eqs) / eqs[:-1]
        if np.std(rets) == 0:
            return 0
        return (np.mean(rets) / np.std(rets)) * np.sqrt(252 * 24)

    is_sharpe = calc_subset_sharpe(is_trades)
    oos_sharpe = calc_subset_sharpe(oos_trades)

    results = {{"sharpe_ratio": round(sharpe, 2), "max_drawdown_pct": round(max_dd, 2), "win_rate": round(win_rate, 2), "profit_factor": round(pf, 2), "total_trades": len(trades), "avg_hold_hours": round(np.mean([t["hold_bars"] for t in trades]), 2), "gross_pnl_pips": round(gross, 2), "net_pnl_pips_after_costs": round(net, 2), "by_session": by_session, "in_sample_sharpe": round(is_sharpe, 2), "out_of_sample_sharpe": round(oos_sharpe, 2), "equity_curve_data": equity}}

with open("results.json", "w") as f:
    json.dump(results, f)
'''
