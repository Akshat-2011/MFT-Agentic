import json
import time
from concurrent.futures import ThreadPoolExecutor
from core.llm import get_llm, strip_markdown_fences, invoke_with_retry
from core.logging_config import get_logger
from tools.tavily_search import search_macro_context
from tools.arxiv_search import search_fx_papers
from tools.fx_data import get_recent_fx_summary, get_vix_summary
from tools.fred_data import get_macro_summary_for_currencies
from tools.cot_data import get_cot_for_currencies

logger = get_logger(__name__)


def _parse_single(theme: str, source_type: str, raw_data: str) -> dict:
    """Parse a single source using a lightweight LLM call."""
    llm = get_llm(temperature=0.0)

    with open("prompts/source_parser.txt", encoding="utf-8") as f:
        system_prompt = f.read()

    prompt = f"""Research theme: {theme}

Source type: {source_type}

Raw data:
{raw_data[:2000]}

Extract relevant facts as JSON."""

    try:
        response = invoke_with_retry(llm, [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ])
        parsed = json.loads(strip_markdown_fences(response.content))
    except Exception as exc:
        logger.error("_parse_single | LLM call failed after retries | error=%s", str(exc)[:200])
        # Graceful fallback: return raw text split into lines
        parsed = {
            "source_type": source_type,
            "relevant_facts": [f"Parsing failed due to LLM error: {str(exc)[:200]}"] + [
                line.strip()
                for line in raw_data.split("\n")
                if line.strip() and not line.strip().startswith("Error fetching")
            ][:20],
        }
    parsed["source_type"] = source_type
    return parsed


def source_parser_node(state: dict) -> dict:
    """Calls all needed tools in parallel using parameters from data_request."""
    plan = state.get("research_plan", {})
    data_request = state.get("data_request", {})
    theme = plan.get("theme", "")
    sources_needed = plan.get("data_sources_needed", ["tavily", "arxiv", "fx_data", "fred_data", "cot_data"])

    logger.info("Node | source_parser | sources=%s", sources_needed)
    t0 = time.time()

    # Build dynamic tool calls based on data_request
    tool_calls = {}

    if "fx_data" in sources_needed:
        tickers = data_request.get("fx_tickers", ["EURUSD=X", "GBPUSD=X", "USDJPY=X"])
        tool_calls["fx_data"] = lambda t=tickers: get_recent_fx_summary(t) + "\n" + get_vix_summary()

    if "fred_data" in sources_needed:
        currencies = data_request.get("cot_currencies", ["USD", "EUR", "GBP", "JPY"])
        tool_calls["fred_data"] = lambda c=currencies: get_macro_summary_for_currencies(c)

    if "cot_data" in sources_needed:
        currencies = data_request.get("cot_currencies", ["EUR", "GBP", "JPY", "USD"])
        tool_calls["cot_data"] = lambda c=currencies: get_cot_for_currencies(c)

    if "tavily" in sources_needed:
        queries = data_request.get("tavily_queries", [theme])
        query = queries[0] if queries else theme
        tool_calls["tavily"] = lambda q=query: search_macro_context(q)

    if "arxiv" in sources_needed:
        queries = data_request.get("arxiv_queries", [theme])
        query = queries[0] if queries else theme
        tool_calls["arxiv"] = lambda q=query: search_fx_papers(q)

    # Step 1: Fetch raw data in parallel
    raw_results = {}
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = {
            source: executor.submit(fn)
            for source, fn in tool_calls.items()
        }
        for source, future in futures.items():
            try:
                raw_results[source] = future.result()
                logger.info("  -> fetched %s | len=%d", source, len(raw_results[source]))
            except Exception as e:
                logger.warning("  -> fetch %s FAILED: %s", source, e)
                raw_results[source] = f"Error fetching {source}: {e}"

    # Step 2: Parse sources
    # Only Tavily (unstructured web text) gets LLM parsing.
    # All structured sources (fx_data, fred_data, cot_data, arxiv) pass through raw.
    parsed_sources = []
    for source, raw_data in raw_results.items():
        try:
            if source == "tavily":
                parsed = _parse_single(theme, source, raw_data)
            else:
                # Structured data: split raw text into lines, drop errors/empty lines
                facts = [
                    line.strip()
                    for line in raw_data.split("\n")
                    if line.strip()
                    and not line.strip().startswith("Error fetching")
                ]
                # Cap length to protect the research node's context window
                if len(facts) > 50:
                    facts = facts[:50]
                parsed = {
                    "source_type": source,
                    "relevant_facts": facts,
                }
            facts = parsed.get("relevant_facts", [])
            logger.info("  -> parsed %s | facts=%d", source, len(facts))
            parsed_sources.append(parsed)
        except Exception as e:
            logger.warning("  -> parse %s FAILED: %s", source, e)
            parsed_sources.append({
                "source_type": source,
                "relevant_facts": [f"Parsing failed: {e}"],
            })

    logger.info("Node | source_parser | done | sources=%d | %.2fs", len(parsed_sources), time.time() - t0)
    return {"parsed_sources": parsed_sources}
