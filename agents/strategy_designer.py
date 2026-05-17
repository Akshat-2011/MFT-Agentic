import json
import time
from core.state import StrategySpec
from core.llm import get_llm, strip_markdown_fences
from langsmith import traceable
from core.logging_config import get_logger

logger = get_logger(__name__)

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
    critique_history = state.get("critique_history", [])
    critique_ctx = build_critique_context(critique_history)
    retry_ctx = build_detailed_retry_context(critique_history)

    prev_spec = ""
    if state.get("current_strategy_spec"):
        prev_spec = f"\n\nPrevious strategy spec (modify, don't rewrite):\n{json.dumps(state['current_strategy_spec'], indent=2)}"

    prompt = f"""Hypothesis:
{json.dumps(hypothesis, indent=2)}

Portfolio Manager Notes: {notes or 'None'}

Attempt: {attempt} of 3

Critique History:
{critique_ctx}
{retry_ctx}{prev_spec}

Generate the strategy specification JSON."""

    with open("prompts/strategy_designer.txt") as f:
        system_prompt = f.read()

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])

    parsed = json.loads(strip_markdown_fences(response.content))

    if parsed.get("cannot_fix"):
        logger.warning("Node | strategy_designer | cannot_fix flag set")
        return {
            "loop_exit_reason": "cannot_fix",
            "attempt": attempt,
        }

    validated = StrategySpec(**parsed)
    spec_dict = validated.model_dump()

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
