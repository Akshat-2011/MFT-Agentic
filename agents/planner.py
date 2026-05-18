import json
import time
import re
from core.state import ResearchPlan
from core.llm import get_llm, strip_markdown_fences, invoke_with_retry
from core.logging_config import get_logger

logger = get_logger(__name__)

# Demo scope: only these 4 major currencies
_SUPPORTED_CURRENCIES = {"USD", "EUR", "GBP", "JPY"}


def _extract_currencies_from_pairs(pairs: list[str]) -> set[str]:
    """Extract 3-letter currency codes from pair strings."""
    currencies = set()
    for pair in pairs:
        pair_clean = pair.upper().replace("=X", "").replace("/", "").replace("-", "")
        if len(pair_clean) == 6:
            currencies.add(pair_clean[:3])
            currencies.add(pair_clean[3:])
        else:
            # Try to find known currency codes in the string
            for curr in _SUPPORTED_CURRENCIES:
                if curr in pair_clean:
                    currencies.add(curr)
    return currencies


def _validate_research_plan(plan: ResearchPlan) -> tuple[bool, str]:
    """Validate parsed research plan for demo constraints.

    Returns (is_valid, error_message).
    """
    # 1. Check for out-of-scope currency pairs
    if plan.target_pairs:
        found_currencies = _extract_currencies_from_pairs(plan.target_pairs)
        unsupported = found_currencies - _SUPPORTED_CURRENCIES
        if unsupported:
            unsupported_list = ", ".join(sorted(unsupported))
            supported_pairs = "EURUSD, GBPUSD, USDJPY, EURGBP, EURJPY, GBPJPY"
            return False, (
                f"Currency code(s) {unsupported_list} are out of scope for this demo. "
                f"Supported pairs: {supported_pairs}."
            )

    # 2. Check for vague queries
    theme = (plan.theme or "").strip().lower()
    is_vague = (
        not theme
        or len(theme) < 5
        or theme in {"fx", "forex", "trading", "strategy", "help", "test", "hello"}
    )
    has_strategy_hint = bool(plan.strategy_type_hint)
    has_pairs = bool(plan.target_pairs)
    has_horizon = bool(plan.preferred_horizon)

    if is_vague and not (has_strategy_hint and has_pairs):
        return False, (
            "Query is too vague. Please provide: "
            "1) A currency pair (e.g., EUR/USD), "
            "2) A strategy type (e.g., mean-reversion, momentum), "
            "3) A trading session or time horizon."
        )

    return True, ""


def planner_node(state: dict) -> dict:
    """Parses natural language query into structured ResearchPlan."""
    raw_query = state["raw_query"]
    logger.info("Node | planner | query=%s", raw_query[:80])
    t0 = time.time()
    llm = get_llm(temperature=0.0)

    with open("prompts/planner.txt", encoding="utf-8") as f:
        system_prompt = f.read()

    try:
        response = invoke_with_retry(llm, [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"User query: {raw_query}"},
        ])
        parsed = json.loads(strip_markdown_fences(response.content))
    except Exception as exc:
        logger.error("Node | planner | LLM call failed after retries | error=%s", str(exc)[:200])
        return {
            "research_plan": {
                "theme": raw_query[:50],
                "target_pairs": ["EURUSD"],
                "preferred_horizon": "hours",
                "risk_constraints": {},
                "session_preferences": {},
                "strategy_type_hint": "",
                "data_sources_needed": ["tavily", "fx_data", "fred_data", "cot_data"],
                "num_hypotheses_requested": 3,
            },
            "validation_error": f"Planner LLM unavailable: {str(exc)[:200]}",
            "pipeline_stopped": True,
        }
    plan = ResearchPlan(**parsed)

    # Validate plan against demo constraints
    is_valid, error_msg = _validate_research_plan(plan)
    if not is_valid:
        logger.warning("Node | planner | validation failed | error=%s", error_msg[:100])
        return {
            "research_plan": plan.model_dump(),
            "validation_error": error_msg,
            "pipeline_stopped": True,
        }

    logger.info("Node | planner | done | theme=%s pairs=%s sources=%s | %.2fs",
                plan.theme, plan.target_pairs, plan.data_sources_needed, time.time() - t0)

    return {"research_plan": plan.model_dump()}
