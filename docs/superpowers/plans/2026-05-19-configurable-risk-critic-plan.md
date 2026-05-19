# Configurable Risk Critic Thresholds — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Make numeric thresholds in the risk critic prompt configurable via preset profiles selected by `RISK_CRITIC_MODE` env var.

**Architecture:** Add a YAML config file with `strict` and `demo` threshold profiles. Convert `prompts/risk_critic.txt` into a template with `{placeholder}` syntax. Load the active profile at module import time and `.format()` the prompt at runtime in `agents/risk_critic.py`.

**Tech Stack:** Python 3.11, PyYAML (or stdlib `yaml` via `ruamel.yaml` if available), `os.environ`

---

### File Structure

| File | Responsibility |
|------|---------------|
| `config/risk_critic.yaml` | Defines `strict` and `demo` threshold profiles |
| `prompts/risk_critic.txt` | Template prompt with `{placeholder}` values for 6 numeric thresholds |
| `agents/risk_critic.py` | Loads config, selects profile, formats prompt, sends to LLM |

---

### Task 1: Create `config/risk_critic.yaml`

**Files:**
- Create: `config/risk_critic.yaml`

- [ ] **Step 1: Write config file**

```yaml
profiles:
  strict:
    spread_cost_pct: 30
    overfit_ratio: 2.0
    min_trades: 20
    max_drawdown_pct: 20
    min_sharpe: 0.3
    min_profit_factor: 0.9

  demo:
    spread_cost_pct: 10
    overfit_ratio: 3.0
    min_trades: 5
    max_drawdown_pct: 35
    min_sharpe: 0.0
    min_profit_factor: 0.7
```

---

### Task 2: Update `prompts/risk_critic.txt` with placeholders

**Files:**
- Modify: `prompts/risk_critic.txt`

- [ ] **Step 1: Replace hardcoded numbers with placeholders**

Change lines 9, 11-15 from:
```text
3. SPREAD_COST_SENSITIVITY: Net PnL after costs should be > 30% of gross PnL.
...
5. OVERFITTING: If in_sample_sharpe / out_of_sample_sharpe > 2.0, flag overfit.
6. TRADE_FREQUENCY: total_trades should be > 20.
7. DRAWDOWN: max_drawdown_pct should be < 20%.
8. SHARPE_THRESHOLD: out_of_sample_sharpe should be > 0.3.
9. PROFIT_FACTOR: profit_factor should be > 0.9.
```

To:
```text
3. SPREAD_COST_SENSITIVITY: Net PnL after costs should be > {spread_cost_pct}% of gross PnL.
...
5. OVERFITTING: If in_sample_sharpe / out_of_sample_sharpe > {overfit_ratio}, flag overfit.
6. TRADE_FREQUENCY: total_trades should be > {min_trades}.
7. DRAWDOWN: max_drawdown_pct should be < {max_drawdown_pct}%.
8. SHARPE_THRESHOLD: out_of_sample_sharpe should be > {min_sharpe}.
9. PROFIT_FACTOR: profit_factor should be > {min_profit_factor}.
```

---

### Task 3: Update `agents/risk_critic.py` to load config and format prompt

**Files:**
- Modify: `agents/risk_critic.py`

- [ ] **Step 1: Add config loading at module level**

After the logger initialization (line 8), add:

```python
import os

def _load_risk_critic_config():
    """Load risk critic threshold profile from config/risk_critic.yaml."""
    mode = os.environ.get("RISK_CRITIC_MODE", "strict").lower()
    config_path = "config/risk_critic.yaml"
    
    # Inline strict defaults as fallback
    strict_defaults = {
        "spread_cost_pct": 30,
        "overfit_ratio": 2.0,
        "min_trades": 20,
        "max_drawdown_pct": 20,
        "min_sharpe": 0.3,
        "min_profit_factor": 0.9,
    }
    
    try:
        import yaml
        with open(config_path, encoding="utf-8") as f:
            config = yaml.safe_load(f)
        profiles = config.get("profiles", {})
        profile = profiles.get(mode, profiles.get("strict", {}))
        if not profile:
            logger.warning("Risk critic profile '%s' not found, falling back to strict defaults", mode)
            profile = strict_defaults
        else:
            logger.info("Risk critic mode=%s loaded from %s", mode, config_path)
    except Exception as exc:
        logger.warning("Failed to load risk critic config: %s. Using strict defaults.", str(exc)[:200])
        profile = strict_defaults
    
    return profile

RISK_CRITIC_PROFILE = _load_risk_critic_config()
```

- [ ] **Step 2: Format the prompt with profile values**

Inside `risk_critic_node`, after reading the prompt file (line 28-29), change:

```python
    with open("prompts/risk_critic.txt", encoding="utf-8") as f:
        system_prompt = f.read()
```

To:

```python
    with open("prompts/risk_critic.txt", encoding="utf-8") as f:
        system_prompt = f.read().format(**RISK_CRITIC_PROFILE)
```

---

### Task 4: Run tests to verify

**Files:**
- Test: `tests/test_risk_critic_mocked.py`

- [ ] **Step 1: Run mocked risk critic tests**

Run: `pytest tests/test_risk_critic_mocked.py -v`

Expected: All tests pass (the mocked tests don't hit the LLM, they verify parsing and routing logic).

- [ ] **Step 2: Run full risk critic test suite**

Run: `pytest tests/test_risk_critic.py -v`

Expected: Tests pass (these call the live LLM; may skip if no API key).

- [ ] **Step 3: Quick smoke test — verify prompt formatting**

Run a quick Python one-liner to verify the prompt formats correctly:

```python
import os
os.environ["RISK_CRITIC_MODE"] = "demo"
# Import triggers config load
from agents.risk_critic import RISK_CRITIC_PROFILE
print("Demo profile:", RISK_CRITIC_PROFILE)

with open("prompts/risk_critic.txt") as f:
    prompt = f.read().format(**RISK_CRITIC_PROFILE)
assert "10%" in prompt
assert "0.0" in prompt
print("OK: prompt formatted correctly")
```

---

### Spec Coverage Check

| Spec Requirement | Task |
|-----------------|------|
| Create `config/risk_critic.yaml` with strict/demo profiles | Task 1 |
| Replace hardcoded numbers with `{placeholder}` syntax in `prompts/risk_critic.txt` | Task 2 |
| Load profile via `RISK_CRITIC_MODE` env var in `agents/risk_critic.py` | Task 3, Step 1 |
| Format prompt with `.format(**profile)` at runtime | Task 3, Step 2 |
| Backward-compatible default to `strict` | Task 3, Step 1 |
| Fallback to inline defaults if config missing/unreadable | Task 3, Step 1 |
| No changes to graph routing or Critique schema | (no tasks needed) |

---

### Placeholder Scan

- No "TBD", "TODO", "implement later" found.
- All code blocks contain complete, runnable code.
- Exact file paths specified.
- No vague references like "add error handling" without showing how.

---

### Type Consistency

- Config keys: `spread_cost_pct`, `overfit_ratio`, `min_trades`, `max_drawdown_pct`, `min_sharpe`, `min_profit_factor`
- Prompt placeholders match exactly.
- `RISK_CRITIC_PROFILE` is a flat `dict[str, int | float]`.

---

## Execution Handoff

**Plan complete and saved to `docs/superpowers/plans/2026-05-19-configurable-risk-critic-plan.md`.**

**Execution options:**
1. **Subagent-Driven (recommended)** — dispatch a fresh subagent per task
2. **Inline Execution** — execute tasks in this session

**Recommended: Inline Execution** — this is a small 3-file change with no cross-task dependencies.
