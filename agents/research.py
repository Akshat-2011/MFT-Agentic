import json
from core.state import Hypothesis
from core.llm import get_llm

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
    
    parsed = json.loads(response.content)
    hypotheses = []
    for h in parsed.get("hypotheses", []):
        validated = Hypothesis(**h)
        hypotheses.append(validated.model_dump())
    
    return {"candidate_hypotheses": hypotheses}
