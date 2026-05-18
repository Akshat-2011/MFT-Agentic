import json
import time
from core.state import ResearchPlan
from core.llm import get_llm, strip_markdown_fences
from core.logging_config import get_logger

logger = get_logger(__name__)

def planner_node(state: dict) -> dict:
    """Parses natural language query into structured ResearchPlan."""
    raw_query = state["raw_query"]
    logger.info("Node | planner | query=%s", raw_query[:80])
    t0 = time.time()
    llm = get_llm(temperature=0.0)

    with open("prompts/planner.txt", encoding="utf-8") as f:
        system_prompt = f.read()

    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"User query: {raw_query}"},
    ])

    parsed = json.loads(strip_markdown_fences(response.content))
    plan = ResearchPlan(**parsed)
    logger.info("Node | planner | done | theme=%s pairs=%s sources=%s | %.2fs",
                plan.theme, plan.target_pairs, plan.data_sources_needed, time.time() - t0)

    return {"research_plan": plan.model_dump()}
