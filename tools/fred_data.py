import pandas_datareader as pdr
from datetime import datetime, timedelta

# --- Demo scope: 4 major currencies ---
FRED_SERIES_MAP = {
    "USD": "DGS10",                    # US 10-Year Treasury
    "EUR": "IRLTLT01EZM156N",          # Germany 10-Year (Euro Area proxy)
    "GBP": "IRLTLT01GBM156N",          # UK 10-Year Gilt
    "JPY": "IRLTLT01JPM156N",          # Japan 10-Year
}


def _fetch_single_series(code: str, start: datetime, end: datetime) -> str:
    """Fetch a single FRED series and return a summary string."""
    try:
        data = pdr.get_data_fred(code, start, end)
        if data.empty:
            return f"{code}: no data returned"
        latest = data.iloc[-1][code]
        return f"{code}: {latest:.2f}%"
    except Exception as e:
        return f"{code}: unavailable ({e})"


def fetch_fred_series(series_codes: list[str]) -> str:
    """Generic FRED fetcher for any list of series codes.

    Args:
        series_codes: List of FRED series codes (e.g., ["DGS10", "IRLTLT01EZM156N"])

    Returns:
        Newline-separated summary of each series' latest value.
    """
    end = datetime.now()
    start = end - timedelta(days=30)

    results = []
    for code in series_codes:
        results.append(_fetch_single_series(code, start, end))

    return "\n".join(results)


def get_macro_summary_for_currencies(currencies: list[str]) -> str:
    """Fetch macro data (yield curves) for specific currencies.

    Args:
        currencies: List of 3-letter currency codes (e.g., ["USD", "EUR"])

    Returns:
        Newline-separated yield data for each requested currency.
    """
    series_codes = []
    for curr in currencies:
        code = FRED_SERIES_MAP.get(curr.upper())
        if code:
            series_codes.append(code)

    if not series_codes:
        return "No valid FRED series found for requested currencies."

    return fetch_fred_series(series_codes)


# --- Legacy wrappers (for backward compatibility) ---

def get_yield_differentials() -> str:
    """Legacy: US-Germany 10Y spread."""
    return get_macro_summary_for_currencies(["USD", "EUR"])


def get_dxy_summary() -> str:
    """Legacy: DXY index."""
    end = datetime.now()
    start = end - timedelta(days=30)
    return _fetch_single_series("DTWEXBGS", start, end)


def get_macro_summary() -> str:
    """Legacy: full macro dashboard (all 4 majors + DXY)."""
    parts = [
        get_macro_summary_for_currencies(["USD", "EUR", "GBP", "JPY"]),
        get_dxy_summary(),
    ]
    return "\n".join(parts)
