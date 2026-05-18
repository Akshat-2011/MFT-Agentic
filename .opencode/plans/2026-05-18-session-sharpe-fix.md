# Session Sharpe Fix Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Fix the bug where `by_session` Sharpe ratios are hardcoded to 0.0 while the overall Sharpe ratio is correctly calculated.

**Architecture:** Update the session-level metrics loop in `backtest_runner/template.py` to compute session-specific Sharpe ratios using the same trade-return methodology as the overall Sharpe. Add unit tests via sandbox execution to verify session-level metrics are computed correctly.

**Tech Stack:** Python, yfinance, numpy, pandas, pytest

---

## File Map

| File | Responsibility | Action |
|------|---------------|--------|
| `backtest_runner/template.py` | Generates the backtest script string that runs in the sandbox. Contains the hardcoded `sharpe: 0` bug on line 176. | Modify session metrics loop (lines 173–176) |
| `tests/test_backtest.py` | Live integration tests for the backtest agent. Currently only checks overall metrics. | Add assertions for `by_session` Sharpe values |
| `tests/test_pipeline.py` | Unit tests for pipeline nodes using mocked LLM. Has backtest-related tests with mocked `run_backtest`. | Add test with mocked backtest results containing session data |

---

## Task 1: Fix Hardcoded Session Sharpe in Template

**Files:**
- Modify: `backtest_runner/template.py:173-176`

- [ ] **Step 1: Read current session loop**

Current buggy code (lines 173–176):
```python
    by_session = {{}}
    for s in set(t["entry_session"] for t in trades):
        sp = [t["pnl"] for t in trades if t["entry_session"] == s]
        by_session[s] = {{"sharpe": 0, "trades": len(sp)}}
```

- [ ] **Step 2: Replace with computed session Sharpe**

Replace lines 173–176 with:
```python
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
```

**Rationale:** Uses the same formula as overall Sharpe (line 166–167) but on session-specific trades. Guards against `len(sp) <= 1` (need at least 2 trades for std) and `std == 0` (all same PnL).

- [ ] **Step 3: Verify template still compiles**

The template uses `{{` and `}}` for f-string escaping. Ensure the replacement preserves this pattern.

---

## Task 2: Add Unit Test for Session Metrics via Sandbox

**Files:**
- Modify: `tests/test_backtest.py`
- Create: (no new file)

- [ ] **Step 1: Add test that runs a simple strategy and checks session Sharpe > 0**

Append to `tests/test_backtest.py` before the final comment block:

```python
@pytest.mark.timeout(120)
def test_backtest_node_session_metrics():
    """Verify by_session Sharpe is computed, not hardcoded to 0."""
    if not os.environ.get("OPENROUTER_API_KEY"):
        pytest.skip("OPENROUTER_API_KEY not set")

    state = _make_eurusd_state()

    try:
        result = backtest_node(state)
    except Exception as exc:
        pytest.skip(f"LLM or sandbox invocation failed: {exc}")

    validated = BacktestResults(**result["current_backtest_results"])

    # Must have session breakdown
    assert validated.by_session, "by_session should not be empty"

    # At least one session should have a non-zero Sharpe if overall is non-zero
    if validated.sharpe_ratio > 0:
        session_sharpes = [v["sharpe"] for v in validated.by_session.values()]
        assert any(s > 0 for s in session_sharpes), (
            f"Overall sharpe={validated.sharpe_ratio} but all session sharpes are 0. "
            f"Session data: {validated.by_session}"
        )
```

- [ ] **Step 2: Run the new test (expect it to fail before fix, pass after)**

```bash
$env:PYTHONPATH="$env:PYTHONPATH;C:\Users\Akshat\Desktop\MFT-Agentic"; pytest tests/test_backtest.py::test_backtest_node_session_metrics -v --timeout=120
```

---

## Task 3: Add Fast Unit Test with Mocked Backtest Results

**Files:**
- Modify: `tests/test_pipeline.py`

- [ ] **Step 1: Add test verifying by_session parsing in backtest_node**

Append to `tests/test_pipeline.py`:

```python
@patch("agents.backtest.run_backtest")
@patch("agents.backtest.get_llm")
def test_backtest_node_preserves_session_metrics(mock_get_llm, mock_run_backtest):
    """Session-level metrics from sandbox are passed through correctly."""
    mock_get_llm.return_value = MockLLM([VALID_SIGNAL_CODE])

    session_result = {
        "success": True,
        "results": {
            "sharpe_ratio": 1.5,
            "max_drawdown_pct": 5.0,
            "win_rate": 0.5,
            "profit_factor": 1.2,
            "total_trades": 10,
            "avg_hold_hours": 2.0,
            "gross_pnl_pips": 50.0,
            "net_pnl_pips_after_costs": 47.0,
            "by_session": {
                "London": {"sharpe": 1.2, "trades": 6},
                "NY": {"sharpe": 0.8, "trades": 4},
            },
            "in_sample_sharpe": 1.1,
            "out_of_sample_sharpe": 0.9,
            "equity_curve_data": [],
        },
        "error": "",
    }
    mock_run_backtest.return_value = session_result

    state = _make_state("EURUSD")
    result = backtest_node(state)

    assert result["backtest_error"] == ""
    bt = result["current_backtest_results"]
    assert bt["by_session"]["London"]["sharpe"] == 1.2
    assert bt["by_session"]["NY"]["sharpe"] == 0.8
    assert bt["by_session"]["London"]["trades"] == 6
```

- [ ] **Step 2: Run fast unit test**

```bash
$env:PYTHONPATH="$env:PYTHONPATH;C:\Users\Akshat\Desktop\MFT-Agentic"; pytest tests/test_pipeline.py::test_backtest_node_preserves_session_metrics -v
```

---

## Task 4: Commit

- [ ] **Step 1: Stage and commit**

```bash
git add backtest_runner/template.py tests/test_backtest.py tests/test_pipeline.py
git commit -m "fix: compute session-specific Sharpe ratios instead of hardcoding 0

- Replace hardcoded sharpe: 0 in by_session loop with actual calculation
  using trade returns / initial_capital, matching overall Sharpe formula
- Guard against len < 2 and zero std to avoid division errors
- Add live integration test verifying session Sharpe > 0 when overall > 0
- Add mocked unit test verifying by_session data is passed through

Fixes session breakdown showing 0.0 Sharpe despite positive overall."
```

---

## Self-Review Checklist

- [x] **Spec coverage:** The bug is hardcoded `sharpe: 0` in template.py line 176. Task 1 fixes it. Tasks 2 and 3 add tests.
- [x] **No placeholders:** Every step contains exact code and exact commands.
- [x] **Type consistency:** `by_session` dict structure stays `{"sharpe": float, "trades": int}`. No type changes.
- [x] **Backwards compatibility:** The fix only changes the value of `sharpe` from `0` to a computed float. The dict structure is unchanged. Downstream code (app.py, strategy_card.py) that reads `by_session[s]["sharpe"]` will work unchanged.

---

## Execution Handoff

**Plan complete and saved to `.opencode/plans/2026-05-18-session-sharpe-fix.md`.**

**Two execution options:**

1. **Subagent-Driven (recommended)** — I dispatch a fresh subagent per task, review between tasks, fast iteration
2. **Inline Execution** — Execute tasks in this session using executing-plans, batch execution with checkpoints

**Which approach?**
