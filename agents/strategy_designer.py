import json
import time
from core.state import StrategySpec
from core.llm import get_llm, strip_markdown_fences, extract_json_object, invoke_with_retry
from langsmith import traceable
from core.logging_config import get_logger

logger = get_logger(__name__)

# --- Fallback defaults for missing required fields ---

_SESSION_HOURS: dict[str, str] = {
    "tokyo": "00:00-09:00",
    "london": "07:00-16:00",
    "ny": "13:00-22:00",
    "new york": "13:00-22:00",
    "ny-london overlap": "13:00-16:00",
    "asian": "00:00-09:00",
    "european": "07:00-16:00",
    "american": "13:00-22:00",
}

_DEFAULT_LOOKBACK = "30 bars"
_DEFAULT_MAX_HOLD = "8 hours"
_DEFAULT_STOP_LOSS = "30 pips"
_DEFAULT_POSITION_SIZING = "fixed"


def _infer_trading_hours(trading_sessions: list[str]) -> list[str]:
    """Map session names to UTC hour ranges."""
    if not trading_sessions:
        return ["00:00-23:59"]  # 24h fallback

    hours = []
    seen = set()
    for session in trading_sessions:
        key = session.lower().strip()
        if key in _SESSION_HOURS and key not in seen:
            hours.append(_SESSION_HOURS[key])
            seen.add(key)

    return hours if hours else ["00:00-23:59"]


def _backfill_strategy_spec(parsed: dict) -> dict:
    """Inject sensible defaults for any missing required fields before validation."""
    spec = dict(parsed)

    # Sanitize pair: strip =X suffix if present
    if spec.get("pair"):
        spec["pair"] = spec["pair"].upper().replace("=X", "")

    # trading_hours_utc is the most common omission under LLM pressure
    if not spec.get("trading_hours_utc"):
        sessions = spec.get("trading_sessions", [])
        spec["trading_hours_utc"] = _infer_trading_hours(sessions)
        logger.info("Backfilled trading_hours_utc=%s from sessions=%s", spec["trading_hours_utc"], sessions)

    if not spec.get("lookback_window"):
        spec["lookback_window"] = _DEFAULT_LOOKBACK

    if not spec.get("max_hold_period"):
        spec["max_hold_period"] = _DEFAULT_MAX_HOLD

    if not spec.get("stop_loss"):
        spec["stop_loss"] = _DEFAULT_STOP_LOSS

    if not spec.get("position_sizing"):
        spec["position_sizing"] = _DEFAULT_POSITION_SIZING

    if "filters" not in spec:
        spec["filters"] = []

    return spec

def build_critique_context(critique_history: list[dict]) -> str:
    if not critique_history:
        return "No prior critiques. This is the first attempt."
    lines = []
    for i, c in enumerate(critique_history[:-1], 1):
        issues = ", ".join(iss["issue"] for iss in c.get("specific_issues", []))
        lines.append(f"Attempt {i}: {c['verdict']} — issues: {issues}")
    last = critique_history[-1]
    lines.append(f"\n--- CURRENT CRITIQUE (Attempt {last['attempt']}) ---")
    lines.append(f"Verdict: {last['verdict']}")
    for iss in last.get("specific_issues", []):
        lines.append(f"- {iss['issue']}: {iss['description']}")
        lines.append(f"  Suggested fix: {iss['suggested_fix']}")
    return "\n".join(lines)

def build_detailed_retry_context(critique_history: list[dict]) -> str:
    """Build explicit retry instructions from the most recent critique."""
    if not critique_history:
        return ""
    last = critique_history[-1]
    lines = ["\n=== PREVIOUS ATTEMPT FAILED ==="]
    lines.append(f"Verdict: {last.get('verdict', 'UNKNOWN')}")
    lines.append(f"Reasoning: {last.get('reasoning', 'No reasoning provided.')}")
    lines.append("\nSpecific failures you MUST address:")
    for i, issue in enumerate(last.get("specific_issues", []), 1):
        lines.append(f"\n{i}. ISSUE: {issue.get('issue', 'unknown')}")
        lines.append(f"   PROBLEM: {issue.get('description', 'No description')}")
        lines.append(f"   FIX: {issue.get('suggested_fix', 'No fix suggested')}")
    lines.append("\n=== END OF FAILURE REPORT ===")
    return "\n".join(lines)

@traceable(run_type="llm", name="strategy_designer")
def strategy_designer_node(state: dict) -> dict:
    attempt = state.get("attempt", 0) + 1
    logger.info("Node | strategy_designer | attempt=%d/3", attempt)
    t0 = time.time()

    llm = get_llm(temperature=0.1)
    hypothesis = state["hypothesis"]
    notes = state.get("human_notes_gate1", "")
    gate2_notes = state.get("human_notes_gate2", "")
    critique_history = state.get("critique_history", [])
    critique_ctx = build_critique_context(critique_history)
    retry_ctx = build_detailed_retry_context(critique_history)

    prev_spec = ""
    if state.get("current_strategy_spec"):
        prev_spec = f"\n\nPrevious strategy spec (modify, don't rewrite):\n{json.dumps(state['current_strategy_spec'], indent=2)}"

    backtest_ctx = ""
    if state.get("backtest_error"):
        backtest_ctx = f"""
\n=== BACKTEST EXECUTION FAILURE ===
Error: {state['backtest_error'][:500]}
\nFailed backtest code preview:
{state.get('backtest_code', '')[:800]}
=== END BACKTEST CONTEXT ===
"""

    hyp_signal_type = hypothesis.get("signal_type", "") if isinstance(hypothesis, dict) else getattr(hypothesis, "signal_type", "")

    prompt = f"""Hypothesis:
{json.dumps(hypothesis, indent=2)}

CRITICAL CONSTRAINT: The signal_type in your output MUST be '{hyp_signal_type}' to match the approved hypothesis. Do NOT change it.

Portfolio Manager Notes (Gate 1): {notes or 'None'}

HUMAN MODIFICATION REQUEST (Gate 2 — PRIORITY): {gate2_notes or 'None'}

Attempt: {attempt} of 3

Critique History:
{critique_ctx}
{retry_ctx}{prev_spec}{backtest_ctx}

Generate the strategy specification JSON."""

    with open("prompts/strategy_designer.txt", encoding="utf-8") as f:
        system_prompt = f.read()

    try:
        response = invoke_with_retry(llm, [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ])
    except Exception as exc:
        logger.error("Node | strategy_designer | LLM call failed after retries | error=%s", str(exc)[:200])
        return {
            "loop_exit_reason": "llm_unavailable",
            "attempt": attempt,
            "backtest_error": f"Strategy designer LLM unavailable: {str(exc)[:300]}",
        }

    raw_content = response.content
    cleaned = strip_markdown_fences(raw_content)

    # Try direct JSON parse first
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.warning("Node | strategy_designer | JSON parse failed, attempting fallback extraction | error=%s | raw_preview=%s", str(exc)[:200], raw_content[:500])
        # Fallback: extract first JSON object using brace counting
        extracted = extract_json_object(cleaned)
        try:
            parsed = json.loads(extracted)
        except json.JSONDecodeError as exc2:
            logger.error("Node | strategy_designer | JSON fallback extraction also failed | error=%s | cleaned_preview=%s | extracted_preview=%s", str(exc2)[:200], cleaned[:500], extracted[:500])
            return {
                "loop_exit_reason": "llm_json_error",
                "attempt": attempt,
                "backtest_error": f"LLM returned invalid JSON: {str(exc2)[:300]}",
            }

    if parsed.get("cannot_fix"):
        logger.warning("Node | strategy_designer | cannot_fix flag set")
        return {
            "loop_exit_reason": "cannot_fix",
            "attempt": attempt,
        }

    parsed = _backfill_strategy_spec(parsed)
    validated = StrategySpec(**parsed)
    spec_dict = validated.model_dump()

    # Warn if signal_type drifts from the hypothesis
    hyp_signal_type = hypothesis.get("signal_type", "") if isinstance(hypothesis, dict) else getattr(hypothesis, "signal_type", "")
    if hyp_signal_type and spec_dict.get("signal_type", "").lower() != hyp_signal_type.lower():
        logger.warning("Node | strategy_designer | signal_type mismatch | hypothesis=%s output=%s",
                       hyp_signal_type, spec_dict.get("signal_type", "N/A"))

    versions = list(state.get("strategy_versions", []))
    versions.append(spec_dict)

    logger.info("Node | strategy_designer | done | pair=%s signal=%s | %.2fs",
                spec_dict.get("pair", "N/A"),
                spec_dict.get("signal_type", "N/A"),
                time.time() - t0)

    return {
        "current_strategy_spec": spec_dict,
        "strategy_versions": versions,
        "attempt": attempt,
    }
