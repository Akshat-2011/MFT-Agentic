import json
from core.state import Hypothesis
from core.llm import get_llm, strip_markdown_fences

def research_node(state: dict) -> dict:
    """Generates ranked candidate hypotheses from parsed sources."""
    plan = state["research_plan"]
    parsed_sources = state.get("parsed_sources", [])
    
    llm = get_llm(temperature=0.3)
    
    # Build compressed context from parsed sources
    source_context = []
    for ps in parsed_sources:
        facts = "\n".join(f"- {f}" for f in ps.get("relevant_facts", []))
        source_context.append(f"--- {ps['source_type']} ---\n{facts}")
    
    prompt = f"""Research plan:
{json.dumps(plan, indent=2)}

Parsed data sources:
{"\n\n".join(source_context)}

Generate {plan.get('num_hypotheses_requested', 3)} ranked candidate hypotheses as JSON."""
    
    with open("prompts/research.txt") as f:
        system_prompt = f.read()
    
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])
    
    parsed = json.loads(strip_markdown_fences(response.content))
    hypotheses = []
    for i, h in enumerate(parsed.get("hypotheses", [])):
        # Fill in missing fields with defaults to handle imperfect LLM output
        if "rationale" not in h:
            h["rationale"] = "No rationale provided by model."
        if "supporting_evidence" not in h or not h["supporting_evidence"]:
            h["supporting_evidence"] = ["No evidence provided."]
        if "currency_pairs" not in h or not h["currency_pairs"]:
            h["currency_pairs"] = plan.get("target_pairs", ["EURUSD=X"])
        if "signal_horizon" not in h:
            h["signal_horizon"] = plan.get("preferred_horizon", "hours") or "hours"
        if "confidence" not in h:
            h["confidence"] = 0.5
        
        try:
            validated = Hypothesis(**h)
            hypotheses.append(validated.model_dump())
        except Exception as e:
            print(f"Warning: Skipping invalid hypothesis #{i+1}: {e}")
    
    # Ensure we always return at least 1 hypothesis
    if not hypotheses:
        hypotheses.append({
            "title": "Fallback Momentum Strategy",
            "rationale": "Default hypothesis due to generation failure.",
            "supporting_evidence": ["Generated as fallback."],
            "currency_pairs": plan.get("target_pairs", ["EURUSD=X"]),
            "signal_horizon": plan.get("preferred_horizon", "hours") or "hours",
            "confidence": 0.5,
        })
    
    return {"candidate_hypotheses": hypotheses}
