import json
from core.state import ResearchPlan
from core.llm import get_llm, strip_markdown_fences

def planner_node(state: dict) -> dict:
    """Parses natural language query into structured ResearchPlan."""
    raw_query = state["raw_query"]
    llm = get_llm(temperature=0.0)
    
    with open("prompts/planner.txt") as f:
        system_prompt = f.read()
    
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"User query: {raw_query}"},
    ])
    
    parsed = json.loads(strip_markdown_fences(response.content))
    plan = ResearchPlan(**parsed)
    
    return {"research_plan": plan.model_dump()}
