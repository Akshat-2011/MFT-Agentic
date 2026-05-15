import json
from core.state import Critique
from core.llm import get_llm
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
    
    parsed = json.loads(response.content)
    parsed["attempt"] = attempt
    validated = Critique(**parsed)
    critique_dict = validated.model_dump()
    
    history = list(state.get("critique_history", []))
    history.append(critique_dict)
    
    return {"critique_history": history}
