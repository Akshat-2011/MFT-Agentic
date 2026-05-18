# Backtest Runner — Detailed Documentation

The `backtest_runner/` module provides the sandboxed execution environment for strategy backtests. It consists of a fixed template scaffold and a subprocess executor.

---

## 1. `backtest_runner/template.py` — Fixed Backtest Scaffold

**Primary export:** `build_backtest_script(signal_code: str, pair: str) -> str`

### Purpose
The template provides a complete, runnable Python script. The LLM only writes the `compute_indicators()` and `generate_signals()` functions; the template handles all backtest mechanics, data fetching, metrics calculation, and result serialization.

### Architecture

```
User-provided signal_code (compute_indicators + generate_signals)
    │
    ▼
[Template] Data fetching (yfinance, 2y hourly)
    │
    ▼
[Template] Execute compute_indicators(df)
[Template] Execute generate_signals(df)
    │
    ▼
[Template] Zero-trade fallback (if signal sum == 0)
    │
    ▼
[Template] Backtest engine (bar-by-bar simulation)
    │
    ▼
[Template] Metrics calculation
    │
    ▼
[Template] Write results.json
```

### Template Sections

#### 1. User Signal Code Injection
The `signal_code` string (containing `compute_indicators` and `generate_signals` functions plus injected spec variables) is inserted directly into the template.

#### 2. Data Fetching
```python
pair_ticker = "{pair}=X"
df = yf.download(pair_ticker, period="2y", interval="1h", progress=False)
```
- **Period:** 2 years of hourly data
- **Progress:** Disabled (`progress=False`) to keep stdout clean
- **Column flattening:** Handles yfinance multi-index columns
- **Adj Close handling:** Renames `Adj Close` to `Close` if present

#### 3. Signal Execution
```python
df = compute_indicators(df)
df = generate_signals(df)
```

#### 4. Zero-Trade Fallback
```python
if df['signal'].abs().sum() == 0:
    df['signal'] = 0
    df.loc[df['Close'] < df['Close'].rolling(20).mean(), 'signal'] = 1
    df.loc[df['Close'] > df['Close'].rolling(20).mean(), 'signal'] = -1
```
- **Trigger:** If the LLM-generated signal logic produces no trades
- **Fallback:** Simple mean-reversion (price < 20-SMA → long, price > 20-SMA → short)
- **Purpose:** Ensures the Risk Critic always has real metrics to evaluate, even if the LLM signal logic is flawed

#### 5. Configuration Parsing

**Max Hold Period:**
```python
max_hold_raw = globals().get("MAX_HOLD_PERIOD", "999999 hours")
m = re.search(r"(\d+)", max_hold_raw)
max_hold_bars = int(m.group(1)) if m else 999999
```
- Extracts numeric value from spec string (e.g., "8 hours" → 8 bars)

**Stop Loss:**
```python
if "pip" in sl_raw.lower():
    stop_price_distance = float(pips) / pip_multiplier
elif "atr" in sl_raw.lower():
    stop_price_distance = df[atr_col].mean() * multiplier
else:
    stop_price_distance = float(raw_value)
```
- Supports: "30 pips", "1.5x ATR", or raw price distance
- JPY pairs use `pip_multiplier = 100`, others use `10000`

**Position Sizing:**
```python
if ps_raw.lower() == "fixed":
    sizing_factor = 1.0
else:
    sizing_factor = float(percentage) / 100.0
```
- Supports: "fixed" → 1.0, "1%" → 0.01

#### 6. Session Detection
```python
def get_session(hour):
    if hour >= 22 or hour < 7:  sessions.append("Sydney")
    if 0 <= hour < 9:           sessions.append("Tokyo")
    if 7 <= hour < 16:          sessions.append("London")
    if 13 <= hour < 22:         sessions.append("NY")
```
- Returns single session or overlap name (e.g., "London_NY_Overlap")

#### 7. Filter Engine
```python
def passes_filters(row, session):
    if TRADING_SESSIONS:
        if not any(part in TRADING_SESSIONS for part in session_parts):
            return False
    for f in FILTERS:
        if "weekend" in f and "no" in f:
            if row.name.weekday() >= 5:  return False
        if "session" in f:
            allowed = [p.strip() for p in f.replace("session:", "").split(",")]
            if not any(part in allowed for part in session_parts):  return False
    return True
```

#### 8. Backtest Engine (Bar-by-Bar)
```python
for i in range(1, len(df)):
    row = df.iloc[i]
    prev = df.iloc[i-1]
    signal = row.get("signal", 0)
    
    # Entry
    if position == 0 and signal != 0:
        if i - last_exit_idx >= 4 and passes_filters(row, session):
            position = signal
            entry_price = price
            entry_idx = i
    
    # Exit
    elif position != 0:
        if i - entry_idx >= max_hold_bars:          exit_reason = "max_hold"
        elif stop_loss_triggered:                    exit_reason = "stop_loss"
        elif signal == -position or signal == 0:     exit_reason = "signal"
        
        if exit_reason:
            pnl = (price - entry_price) * position * pip_multiplier
            capital += pnl * sizing_factor
            trades.append({...})
```

**Features:**
- **4-bar cooldown:** Prevents immediate re-entry after exit
- **Stop-loss:** Price-based, not pip-based at execution level
- **Exit reasons:** max_hold, stop_loss, signal
- **PnL in pips:** Multiplied by `pip_multiplier` (JPY-aware)

#### 9. Metrics Calculation

**If no trades:**
Returns zeroed metrics dict.

**If trades exist:**
- **PnL:** Gross sum, net after 0.3 pip spread cost per trade
- **Sharpe ratio:** Based on trade returns (not equity curve), annualized with `sqrt(252 * 24)`
- **Max drawdown:** From equity curve `(cummax - equity) / cummax`
- **Win rate:** `wins / total_trades`
- **Profit factor:** `sum(wins) / abs(sum(losses))`
- **Avg hold:** Mean hold bars
- **Per-session breakdown:** Sharpe and trade count by entry session
- **IS/OOS Sharpe:** 70/30 trade split, calculated from equity differences

#### 10. Result Serialization
```python
with open("results.json", "w") as f:
    json.dump(results, f)
```

### Template Design Decisions

**Why bar-by-bar instead of vectorized?**
Bar-by-bar execution correctly models:
- Intra-bar stop-loss triggers
- Session-based entry filtering
- Cooldown periods between trades
- Dynamic position sizing

Vectorized backtests cannot model these features accurately.

**Why 2 years of data?**
- Sufficient for statistical significance (>50 trades)
- Covers multiple market regimes (trending, ranging, high/low volatility)
- Balance between data richness and execution speed

**Why hourly data?**
- Matches the strategy horizon (2–6 hour holds)
- Faster download and execution than minute data
- Sufficient granularity for stop-loss and session filtering

---

## 2. `backtest_runner/sandbox.py` — Subprocess Executor

**Primary export:** `run_backtest(code: str, timeout: int = 60) -> dict`

### Purpose
Executes the generated backtest script in an isolated subprocess with resource limits.

### Behavior
1. Creates a temporary directory (`tempfile.TemporaryDirectory`)
2. Writes the full script to `backtest.py`
3. Appends result-serialization code
4. Executes via `subprocess.run(["python", "backtest.py"], timeout=timeout, ...)`
5. Reads `results.json` if successful
6. Returns structured result dict
7. Cleans up temp directory on exit

### Windows-Specific Handling
```python
if platform.system() == "Windows":
    kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
```

And on timeout:
```python
if platform.system() == "Windows" and proc is not None:
    try:
        proc.kill()
    except Exception:
        pass
```

**Why:** On Windows, `subprocess.run()` with `timeout` sends `SIGTERM` to the parent process but child processes may survive. `CREATE_NEW_PROCESS_GROUP` allows `proc.kill()` to terminate the entire process tree, preventing orphaned Python processes from consuming CPU after timeout.

### Return Format
```python
# Success
{"success": True, "results": {...}, "error": ""}

# Failure
{"success": False, "error": "stderr output", "stdout": "stdout output"}

# Timeout
{"success": False, "error": "Backtest timed out after 60s", "stdout": ""}
```

### Error Handling
- `returncode != 0` → Returns stderr (last 2000 chars) and stdout (last 1000 chars)
- `results.json` missing → Returns specific error message
- `TimeoutExpired` → Kills process tree (Windows) and returns timeout message

### Security Considerations
- **Temp directory isolation:** Script runs in a unique temp dir that is deleted on exit
- **No network restrictions:** The script can still access the internet (yfinance downloads)
- **No resource limits beyond timeout:** CPU/memory are not capped
- **Single-user deployment:** Not designed for untrusted multi-tenant execution

### Performance
- Typical execution time: 5–15 seconds (dominated by yfinance data download)
- Timeout: 60 seconds (30s for backtest + 30s buffer for slow networks)
- Sandbox overhead: <1 second (temp dir creation + subprocess spawn)
