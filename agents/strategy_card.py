from core.llm import get_llm
import json
import time
from core.logging_config import get_logger

logger = get_logger(__name__)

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

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])

    card = response.content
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
