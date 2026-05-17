import requests
import pandas as pd
from io import StringIO

FRED_BASE = "https://fred.stlouisfed.org/graph/fredgraph.csv"

FRED_SERIES_MAP = {
    "USD": "DGS10",
    "EUR": "IRLTLT01EZM156N",
    "GBP": "IRLTLT01GBM156N",
    "JPY": "IRLTLT01JPM156N",
}


def _fetch_single_series(code: str) -> str:
    """Fetch a single FRED series via public CSV endpoint and return a summary string."""
    try:
        url = f"{FRED_BASE}?id={code}"
        response = requests.get(url, timeout=10)
        response.raise_for_status()

        df = pd.read_csv(StringIO(response.text), parse_dates=["observation_date"], index_col="observation_date")
        # Drop missing values (FRED uses "." for missing)
        df = df[df.iloc[:, 0] != "."]
        df.iloc[:, 0] = df.iloc[:, 0].astype(float)

        if df.empty:
            return f"{code}: no data returned"

        # Use the latest non-null value regardless of date — monthly OECD series
        # often lag by several weeks/months, so a strict date filter drops them.
        latest = df.iloc[-1, 0]
        latest_date = df.index[-1].strftime("%Y-%m-%d")
        return f"{code}: {latest:.2f}% (as of {latest_date})"
    except Exception as e:
        return f"{code}: unavailable ({e})"


def fetch_fred_series(series_codes: list[str]) -> str:
    """Generic FRED fetcher for any list of series codes.

    Args:
        series_codes: List of FRED series codes (e.g., ["DGS10", "IRLTLT01EZM156N"])

    Returns:
        Newline-separated summary of each series' latest value.
    """
    results = [_fetch_single_series(code) for code in series_codes]
    return "\n".join(results)


def get_macro_summary_for_currencies(currencies: list[str]) -> str:
    """Fetch macro data (yield curves) for specific currencies.

    Args:
        currencies: List of 3-letter currency codes (e.g., ["USD", "EUR"])

    Returns:
        Newline-separated yield data for each requested currency.
    """
    series_codes = [
        FRED_SERIES_MAP[curr.upper()]
        for curr in currencies
        if curr.upper() in FRED_SERIES_MAP
    ]

    if not series_codes:
        return "No valid FRED series found for requested currencies."

    return fetch_fred_series(series_codes)


# --- Legacy wrappers (for backward compatibility) ---

def get_yield_differentials() -> str:
    """Legacy: US-Germany 10Y spread."""
    return get_macro_summary_for_currencies(["USD", "EUR"])


def get_dxy_summary() -> str:
    """Legacy: DXY index."""
    return _fetch_single_series("DTWEXBGS")


def get_macro_summary() -> str:
    """Legacy: full macro dashboard (all 4 majors + DXY)."""
    parts = [
        get_macro_summary_for_currencies(["USD", "EUR", "GBP", "JPY"]),
        get_dxy_summary(),
    ]
    return "\n".join(parts)