import json
from concurrent.futures import ThreadPoolExecutor
from core.llm import get_llm
from tools.tavily_search import search_macro_context
from tools.arxiv_search import search_fx_papers
from tools.fx_data import get_recent_fx_summary, get_vix_summary
from tools.fred_data import get_macro_summary
from tools.cot_data import get_cot_positioning

SOURCE_TOOLS = {
    "tavily": lambda plan: search_macro_context(plan["theme"]),
    "arxiv": lambda plan: search_fx_papers(plan["theme"]),
    "fx_data": lambda plan: get_recent_fx_summary(plan.get("target_pairs", ["EURUSD=X", "GBPUSD=X", "USDJPY=X"])) + "\n" + get_vix_summary(),
    "fred_data": lambda plan: get_macro_summary(),
    "cot_data": lambda plan: get_cot_positioning(),
}

def _parse_single(theme: str, source_type: str, raw_data: str) -> dict:
    """Parse a single source using a lightweight LLM call."""
    llm = get_llm(temperature=0.0)
    
    with open("prompts/source_parser.txt") as f:
        system_prompt = f.read()
    
    prompt = f"""Research theme: {theme}

Source type: {source_type}

Raw data:
{raw_data[:2000]}

Extract relevant facts as JSON."""
    
    response = llm.invoke([
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": prompt},
    ])
    
    parsed = json.loads(response.content)
    parsed["source_type"] = source_type
    return parsed

def source_parser_node(state: dict) -> dict:
    """Calls all needed tools in parallel, then parses each with a lightweight LLM."""
    plan = state["research_plan"]
    theme = plan["theme"]
    sources_needed = plan.get("data_sources_needed", list(SOURCE_TOOLS.keys()))
    
    # Step 1: Fetch raw data in parallel
    raw_results = {}
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {
            source: executor.submit(SOURCE_TOOLS[source], plan)
            for source in sources_needed if source in SOURCE_TOOLS
        }
        for source, future in futures.items():
            try:
                raw_results[source] = future.result()
            except Exception as e:
                raw_results[source] = f"Error fetching {source}: {e}"
    
    # Step 2: Parse each source in parallel
    parsed_sources = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {
            source: executor.submit(_parse_single, theme, source, raw_data)
            for source, raw_data in raw_results.items()
        }
        for source, future in futures.items():
            try:
                parsed = future.result()
                parsed_sources.append(parsed)
            except Exception as e:
                parsed_sources.append({
                    "source_type": source,
                    "relevant_facts": [f"Parsing failed: {e}"],
                    "irrelevant": False,
                })
    
    return {"parsed_sources": parsed_sources}
