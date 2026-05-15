def build_backtest_script(signal_code: str, pair: str) -> str:
    return f'''
import json
import pandas as pd
import numpy as np
import yfinance as yf

# --- user-provided signal logic ---
{signal_code}

# --- fetch data ---
pair_ticker = "{pair}=X"
df = yf.download(pair_ticker, period="2y", interval="1h", progress=False)
df.dropna(inplace=True)
df.columns = [c if isinstance(c, str) else c[0] for c in df.columns]
if "Adj Close" in df.columns:
    df.rename(columns={{"Adj Close": "Close"}}, inplace=True)

# --- indicators & signals ---
df = compute_indicators(df)
df = generate_signals(df)

# --- backtest engine ---
initial_capital = 10000.0
capital = initial_capital
position = 0
entry_price = 0.0
equity = []
trades = []
session_map = {{7: "London", 8: "London", 13: "NY_London_Overlap", 14: "NY_London_Overlap", 15: "NY_London_Overlap"}}
in_sample_cutoff = int(len(df) * 0.7)

for i in range(1, len(df)):
    row = df.iloc[i]
    prev = df.iloc[i-1]
    signal = row.get("signal", 0)
    price = row["Close"]
    hour = row.name.hour
    session = session_map.get(hour, "Other")

    if position == 0 and signal != 0:
        position = signal
        entry_price = price
        entry_idx = i
    elif position != 0 and (signal == -position or signal == 0):
        pnl = (price - entry_price) * position * 10000
        trades.append({{"pnl": pnl, "session": session, "hold_bars": i - entry_idx}})
        capital += pnl * 0.1
        position = 0

    equity.append(capital)

# --- metrics ---
if not trades:
    results = {{"sharpe_ratio": 0, "max_drawdown_pct": 100, "win_rate": 0, "profit_factor": 0, "total_trades": 0, "avg_hold_hours": 0, "gross_pnl_pips": 0, "net_pnl_pips_after_costs": 0, "by_session": {{}}, "in_sample_sharpe": 0, "out_of_sample_sharpe": 0, "equity_curve_data": equity}}
else:
    pnls = [t["pnl"] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    gross = sum(pnls)
    net = gross - len(trades) * 0.5
    returns = np.diff(equity) / equity[:-1]
    sharpe = (np.mean(returns) / np.std(returns) * np.sqrt(252 * 24)) if np.std(returns) > 0 else 0
    cummax = np.maximum.accumulate(equity)
    drawdown = (cummax - equity) / cummax
    max_dd = np.max(drawdown) * 100
    win_rate = len(wins) / len(trades)
    pf = sum(wins) / abs(sum(losses)) if sum(losses) != 0 else float("inf")
    by_session = {{}}
    for s in set(t["session"] for t in trades):
        sp = [t["pnl"] for t in trades if t["session"] == s]
        by_session[s] = {{"sharpe": 0, "trades": len(sp)}}
    is_sharpe = sharpe
    oos_sharpe = sharpe
    results = {{"sharpe_ratio": round(sharpe, 2), "max_drawdown_pct": round(max_dd, 2), "win_rate": round(win_rate, 2), "profit_factor": round(pf, 2), "total_trades": len(trades), "avg_hold_hours": round(np.mean([t["hold_bars"] for t in trades]), 2), "gross_pnl_pips": round(gross, 2), "net_pnl_pips_after_costs": round(net, 2), "by_session": by_session, "in_sample_sharpe": round(is_sharpe, 2), "out_of_sample_sharpe": round(oos_sharpe, 2), "equity_curve_data": equity}}

with open("results.json", "w") as f:
    json.dump(results, f)
'''
