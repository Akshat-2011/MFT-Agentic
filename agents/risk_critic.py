import json
from core.state import Critique
from core.llm import get_llm, strip_markdown_fences
from langsmith import traceable

@traceable(run_type="llm", name="risk_critic")
def risk_critic_node(state: dict) -> dict:
    llm = get_llm(temperature=0.0)
    spec = state["current_strategy_spec"]
    results = state["current_backtest_results"]
    attempt = state["attempt"]
    error = state.get("backtest_error", "")
    
    prev_critiques = ""
    if state.get("critique_history"):
        prev_critiques = json.dumps(state["critique_history"], indent=2)
    
    with open("prompts/risk_critic.txt") as f:
        system_prompt = f.read()
    
    prompt = f"""Strategy Specification:
{json.dumps(spec, indent=2)}

Backtest Results:
{json.dumps(results, indent=2)}

Backtest Error: {error or 'None'}

Attempt: {attempt}

Previous Critiques:
{prev_critiques or 'None — first attempt'}

Evaluate this strategy and produce your structured critique JSON."""
    
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])
    
    parsed = json.loads(strip_markdown_fences(response.content))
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
    
    return {"critique_history": history}
