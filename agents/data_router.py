"""Deterministic data router — maps ResearchPlan to DataRequest.

No LLM call. Extracts currencies from target_pairs, maps them to
FX tickers / FRED series / COT codes via hardcoded lookup tables.
Demo scope: 4 major currencies (USD, EUR, GBP, JPY).
"""

from core.state import DataRequest
from core.logging_config import get_logger

logger = get_logger(__name__)

# --- Hardcoded mappings (demo scope: 4 majors) ---

FX_SUFFIX = "=X"

FRED_SERIES_MAP = {
    "USD": "DGS10",                    # US 10-Year Treasury
    "EUR": "IRLTLT01EZM156N",          # Germany 10-Year (Euro Area proxy)
    "GBP": "IRLTLT01GBM156N",          # UK 10-Year Gilt
    "JPY": "IRLTLT01JPM156N",          # Japan 10-Year
}

COT_CODES_MAP = {
    "EUR": "099741",
    "GBP": "096742",
    "JPY": "097741",
    "USD": "095741",
}

DEFAULT_PAIRS = ["EURUSD", "GBPUSD", "USDJPY"]


def _extract_currencies(pairs: list[str]) -> list[str]:
    """Extract unique 3-letter currency codes from pair strings.

    Examples:
        ["EURUSD", "GBPJPY"] -> ["EUR", "USD", "GBP", "JPY"]
        ["USDJPY"] -> ["USD", "JPY"]
    """
    currencies = set()
    for pair in pairs:
        pair = pair.upper().replace("=X", "").replace("/", "")
        # Standard 6-char pair: first 3 + last 3
        if len(pair) == 6:
            currencies.add(pair[:3])
            currencies.add(pair[3:])
        else:
            # Fallback: try to split at known currencies
            for curr in list(FRED_SERIES_MAP.keys()):
                if curr in pair:
                    currencies.add(curr)
    return sorted(currencies)


def _build_fx_tickers(pairs: list[str]) -> list[str]:
    """Append =X suffix to each pair for yfinance."""
    tickers = []
    for pair in pairs:
        pair = pair.upper().replace("=X", "")
        tickers.append(f"{pair}{FX_SUFFIX}")
    return tickers


def _build_fred_series(currencies: list[str]) -> list[str]:
    """Map currencies to FRED series codes."""
    series = []
    for curr in currencies:
        code = FRED_SERIES_MAP.get(curr.upper())
        if code:
            series.append(code)
    return series


def _build_cot_currencies(currencies: list[str]) -> list[str]:
    """Filter to currencies that have COT codes configured."""
    return [c for c in currencies if c.upper() in COT_CODES_MAP]


def _build_tavily_queries(theme: str, pairs: list[str]) -> list[str]:
    """Build contextual Tavily search queries."""
    queries = [f"{theme} FX trading strategy"]
    if pairs:
        pair_str = " ".join(pairs)
        queries.append(f"{pair_str} macro outlook central bank policy")
    return queries


def _build_arxiv_queries(theme: str, pairs: list[str]) -> list[str]:
    """Build contextual arXiv search queries."""
    queries = [theme]
    if pairs:
        pair_str = " ".join(pairs)
        queries.append(f"foreign exchange {pair_str} quantitative strategy")
    return queries


def data_router_node(state: dict) -> dict:
    """Maps research_plan to a structured DataRequest.

    Reads:
        - research_plan.theme (str)
        - research_plan.target_pairs (list[str])
        - research_plan.data_sources_needed (list[str])

    Writes:
        - data_request (dict)
    """
    plan = state.get("research_plan", {})
    theme = plan.get("theme", "")
    pairs = plan.get("target_pairs", [])
    sources = plan.get("data_sources_needed", ["tavily", "arxiv", "fx_data", "fred_data", "cot_data"])

    # Fallback to defaults if no pairs specified
    if not pairs:
        pairs = DEFAULT_PAIRS

    currencies = _extract_currencies(pairs)

    # Build request components only for enabled sources
    fx_tickers = _build_fx_tickers(pairs) if "fx_data" in sources else []
    fred_series = _build_fred_series(currencies) if "fred_data" in sources else []
    cot_currencies = _build_cot_currencies(currencies) if "cot_data" in sources else []
    tavily_queries = _build_tavily_queries(theme, pairs) if "tavily" in sources else []
    arxiv_queries = _build_arxiv_queries(theme, pairs) if "arxiv" in sources else []

    logger.info("Node | data_router | pairs=%s currencies=%s sources=%s",
                pairs, currencies, sources)
    logger.debug("Node | data_router | fx=%s fred=%s cot=%s tavily=%s arxiv=%s",
                 fx_tickers, fred_series, cot_currencies, tavily_queries, arxiv_queries)

    request = DataRequest(
        fx_tickers=fx_tickers,
        fred_series=fred_series,
        cot_currencies=cot_currencies,
        tavily_queries=tavily_queries,
        arxiv_queries=arxiv_queries,
    )

    return {"data_request": request.model_dump()}
