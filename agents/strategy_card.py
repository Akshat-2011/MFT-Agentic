from core.llm import get_llm, invoke_with_retry
import json
import time
from core.logging_config import get_logger

logger = get_logger(__name__)


def _generate_fallback_card(state: dict, exc: Exception) -> str:
    """Generate a basic markdown strategy card when LLM is unavailable."""
    spec = state.get("current_strategy_spec", {})
    results = state.get("current_backtest_results", {})
    hypothesis = state.get("hypothesis", {})
    critiques = state.get("critique_history", [])

    lines = ["# Strategy Card (Fallback — LLM Unavailable)", ""]
    lines.append("## Hypothesis")
    lines.append(hypothesis.get("title", "N/A"))
    lines.append(hypothesis.get("rationale", "No rationale available."))
    lines.append("")

    lines.append("## Strategy Specification")
    lines.append(f"- **Pair:** {spec.get('pair', 'N/A')}")
    lines.append(f"- **Signal Type:** {spec.get('signal_type', 'N/A')}")
    lines.append(f"- **Entry:** {spec.get('entry_condition', 'N/A')}")
    lines.append(f"- **Exit:** {spec.get('exit_condition', 'N/A')}")
    lines.append(f"- **Stop Loss:** {spec.get('stop_loss', 'N/A')}")
    lines.append(f"- **Sessions:** {', '.join(spec.get('trading_sessions', []))}")
    lines.append("")

    lines.append("## Backtest Results")
    lines.append(f"- **Sharpe Ratio:** {results.get('sharpe_ratio', 0):.2f}")
    lines.append(f"- **Max Drawdown:** {results.get('max_drawdown_pct', 0):.1f}%")
    lines.append(f"- **Win Rate:** {results.get('win_rate', 0):.1%}")
    lines.append(f"- **Total Trades:** {results.get('total_trades', 0)}")
    lines.append(f"- **Profit Factor:** {results.get('profit_factor', 0):.2f}")
    lines.append("")

    if critiques:
        last = critiques[-1]
        lines.append(f"## Risk Critic Verdict: {last.get('verdict', 'N/A')}")
        lines.append(last.get('reasoning', 'No reasoning provided.'))
    lines.append("")

    lines.append(f"## Warning")
    lines.append(f"This card was generated automatically because the LLM service encountered an error: `{str(exc)[:200]}`.")
    lines.append("Please review the strategy carefully before paper trading.")

    return "\n".join(lines)


def strategy_card_node(state: dict) -> dict:
    spec = state["current_strategy_spec"]
    results = state["current_backtest_results"]
    hypothesis = state["hypothesis"]
    critiques = state.get("critique_history", [])
    versions = state.get("strategy_versions", [])
    logger.info("Node | strategy_card | attempts=%d critiques=%d",
                len(versions), len(critiques))
    t0 = time.time()

    llm = get_llm(temperature=0.2)

    iteration_history = ""
    for i, (v, c) in enumerate(zip(versions, critiques), 1):
        issues = ", ".join(iss["issue"] for iss in c.get("specific_issues", []))
        iteration_history += f"Attempt {i}: {c['verdict']} — {issues or 'No issues'}\n"

    with open("prompts/strategy_card.txt", encoding="utf-8") as f:
        system_prompt = f.read()

    prompt = f"""Hypothesis:
{json.dumps(hypothesis, indent=2)}

Final Strategy Spec:
{json.dumps(spec, indent=2)}

Backtest Results:
{json.dumps(results, indent=2)}

Final Critique:
{json.dumps(critiques[-1] if critiques else {}, indent=2)}

Iteration History:
{iteration_history}

Write the Strategy Card."""

    try:
        response = invoke_with_retry(llm, [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ])
        card = response.content
    except Exception as exc:
        logger.error("Node | strategy_card | LLM call failed after retries | error=%s", str(exc)[:200])
        # Graceful fallback: generate a basic markdown card from available data
        card = _generate_fallback_card(state, exc)
    result = {
        "hypothesis": hypothesis,
        "approved": state.get("human_decision_gate2") == "approve",
        "strategy_spec": spec,
        "backtest_results": results,
        "critique_history": critiques,
        "strategy_card": card,
        "backtest_code": state.get("backtest_code", ""),
        "backtest_error": state.get("backtest_error", ""),
        "loop_exit_reason": state.get("loop_exit_reason", ""),
        "attempt": state.get("attempt", 0),
        "strategy_versions": versions,
    }

    logger.info("Node | strategy_card | done | card_len=%d | %.2fs",
                len(card), time.time() - t0)
    return {"strategy_card": card, "pipeline_results": [result]}
