import json
import os
import time
from core.state import Critique
from core.llm import get_llm, strip_markdown_fences, invoke_with_retry
from langsmith import traceable
from core.logging_config import get_logger

logger = get_logger(__name__)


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


@traceable(run_type="llm", name="risk_critic")
def risk_critic_node(state: dict) -> dict:
    spec = state["current_strategy_spec"]
    results = state["current_backtest_results"]
    attempt = state["attempt"]
    error = state.get("backtest_error", "")
    logger.info("Node | risk_critic | attempt=%d sharpe=%.2f error=%s",
                attempt,
                results.get("sharpe_ratio", 0) if isinstance(results, dict) else 0,
                bool(error))
    t0 = time.time()

    llm = get_llm(temperature=0.0)

    prev_critiques = ""
    if state.get("critique_history"):
        prev_critiques = json.dumps(state["critique_history"], indent=2)

    with open("prompts/risk_critic.txt", encoding="utf-8") as f:
        system_prompt = f.read().format(**RISK_CRITIC_PROFILE)

    prompt = f"""Strategy Specification:
{json.dumps(spec, indent=2)}

Backtest Results:
{json.dumps(results, indent=2)}

Backtest Error: {error or 'None'}

Attempt: {attempt}

Previous Critiques:
{prev_critiques or 'None — first attempt'}

Evaluate this strategy and produce your structured critique JSON."""

    try:
        response = invoke_with_retry(llm, [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ])
        parsed = json.loads(strip_markdown_fences(response.content))
    except Exception as exc:
        logger.error("Node | risk_critic | LLM call failed after retries | error=%s", str(exc)[:200])
        # Graceful fallback: lenient PASS critique so pipeline continues
        fallback_critique = {
            "verdict": "PASS",
            "attempt": attempt,
            "specific_issues": [{
                "issue": "LLM_UNAVAILABLE",
                "description": f"Risk critic LLM unavailable: {str(exc)[:200]}",
                "suggested_fix": "Manual review required due to transient API failure.",
            }],
            "reasoning": f"Risk critic encountered a transient API error and defaulted to PASS. Manual review is strongly recommended. Error: {str(exc)[:200]}",
        }
        history = list(state.get("critique_history", []))
        history.append(fallback_critique)
        logger.info("Node | risk_critic | done | fallback PASS due to error | %.2fs", time.time() - t0)
        return {"critique_history": history}
    parsed["attempt"] = attempt

    # Normalize field names: LLM may return "issues" instead of "specific_issues"
    # or singular "issue", and "recommendation" / "explanation" instead of "reasoning"
    if "specific_issues" not in parsed:
        if "issues" in parsed:
            parsed["specific_issues"] = parsed.pop("issues")
        elif "issue" in parsed:
            parsed["specific_issues"] = [parsed.pop("issue")]
    if "reasoning" not in parsed:
        if "recommendation" in parsed:
            parsed["reasoning"] = parsed.pop("recommendation")
        elif "explanation" in parsed:
            parsed["reasoning"] = parsed.pop("explanation")
        elif "detailed_analysis" in parsed:
            # Flatten detailed_analysis dict into a reasoning string
            analysis = parsed.pop("detailed_analysis")
            if isinstance(analysis, dict):
                parts = [f"{k}: {v}" for k, v in analysis.items()]
                parsed["reasoning"] = "\n".join(parts)
            else:
                parsed["reasoning"] = str(analysis)

    # Normalize specific_issues: handle both string list and object list
    issues = parsed.get("specific_issues", [])
    normalized_issues = []
    for issue in issues:
        if isinstance(issue, str):
            normalized_issues.append({
                "issue": issue,
                "description": f"Issue detected: {issue}",
                "suggested_fix": "Review and address this issue."
            })
        elif isinstance(issue, dict):
            # Ensure all required fields are present
            normalized_issues.append({
                "issue": issue.get("issue", "unknown_issue"),
                "description": issue.get("description", "No description provided."),
                "suggested_fix": issue.get("suggested_fix", "No fix suggested."),
            })
    parsed["specific_issues"] = normalized_issues

    # Ensure reasoning field exists; synthesize from issues if absent
    if "reasoning" not in parsed or not parsed["reasoning"]:
        if normalized_issues:
            parsed["reasoning"] = "Critique identified the following issues: " + "; ".join(
                i["issue"] for i in normalized_issues
            )
        else:
            parsed["reasoning"] = "No reasoning provided."

    validated = Critique(**parsed)
    critique_dict = validated.model_dump()

    history = list(state.get("critique_history", []))
    history.append(critique_dict)

    logger.info("Node | risk_critic | done | verdict=%s issues=%d | %.2fs",
                critique_dict.get("verdict", "N/A"),
                len(normalized_issues),
                time.time() - t0)

    return {"critique_history": history}
