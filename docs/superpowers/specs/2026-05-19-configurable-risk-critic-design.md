# Configurable Risk Critic Thresholds — Design

**Date:** 2026-05-19  
**Status:** Approved  
**Scope:** Make numeric thresholds in `agents/risk_critic.py` configurable via preset profiles.

---

## 1. Problem Statement

The risk critic prompt (`prompts/risk_critic.txt`) hardcodes numeric pass/fail thresholds (e.g., Sharpe > 0.3, drawdown < 20%). For demos, these thresholds are too strict and cause strategies to loop unnecessarily or fail. We need a way to relax thresholds without editing the prompt file directly.

---

## 2. Goals

- Allow switching between **strict** (production) and **demo** (relaxed) threshold profiles.
- Keep the existing prompt structure and check logic intact.
- Make the change reversible and backward-compatible.
- Do **not** modify graph routing logic or the `Critique` schema.

---

## 3. Non-Goals

- No ability to toggle individual checks on/off (all 9 checks still run).
- No dynamic threshold computation based on strategy type.
- No changes to CoT or few-shot prompt variants (out of scope).

---

## 4. Proposed Solution

### 4.1 Config File

Create `config/risk_critic.yaml` with two preset profiles:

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

The active profile is selected via the environment variable `RISK_CRITIC_MODE` (defaults to `strict`).

### 4.2 Prompt Template

Replace hardcoded numbers in `prompts/risk_critic.txt` with named placeholders:

```text
3. SPREAD_COST_SENSITIVITY: Net PnL after costs should be > {spread_cost_pct}% of gross PnL.
5. OVERFITTING: If in_sample_sharpe / out_of_sample_sharpe > {overfit_ratio}, flag overfit.
6. TRADE_FREQUENCY: total_trades should be > {min_trades}.
7. DRAWDOWN: max_drawdown_pct should be < {max_drawdown_pct}%.
8. SHARPE_THRESHOLD: out_of_sample_sharpe should be > {min_sharpe}.
9. PROFIT_FACTOR: profit_factor should be > {min_profit_factor}.
```

### 4.3 Agent Code Changes

In `agents/risk_critic.py`:

1. **On module load:**
   - Read `RISK_CRITIC_MODE` env var (default `strict`).
   - Load `config/risk_critic.yaml` and extract the matching profile.
   - Cache the profile dict in a module-level constant.

2. **At runtime (inside `risk_critic_node`):**
   - Read `prompts/risk_critic.txt` as before.
   - Call `.format(**profile_values)` on the system prompt string.
   - Send the resolved prompt to the LLM.

### 4.4 Backward Compatibility

- Default mode is `strict` → existing behavior is unchanged unless `RISK_CRITIC_MODE=demo` is explicitly set.
- No changes to graph routing (`should_continue_after_critic`).
- No changes to `Critique` or `CritiqueIssue` pydantic models.

---

## 5. Files Modified

| File | Change |
|------|--------|
| `prompts/risk_critic.txt` | Replace 6 hardcoded numbers with `{placeholder}` syntax |
| `agents/risk_critic.py` | Add config loading + `.format()` call on system prompt |
| `config/risk_critic.yaml` | **New** — profile definitions for `strict` and `demo` |

---

## 6. Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| YAML parse error on startup | Wrap load in try/except; fall back to inline `strict` defaults |
| Missing placeholder in prompt | `.format()` will raise `KeyError`; catch and log clearly |
| User sets unknown profile name | Log warning, fall back to `strict` |

---

## 7. Future Extensions (Out of Scope)

- Add a `lenient` profile between `strict` and `demo`.
- Allow per-check overrides via additional env vars (e.g., `RISK_CRITIC_MIN_SHARPE=0.1`).
- Apply the same templating to CoT/few-shot variants.
