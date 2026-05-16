import pandas as pd
from io import StringIO
import requests

COT_URL = "https://www.cftc.gov/dea/futures/deacmesf.htm"

# --- Demo scope: 4 major currencies ---
COT_CODES = {
    "EUR": "099741",
    "GBP": "096742",
    "JPY": "097741",
    "USD": "095741",
}


def fetch_cot_legacy() -> pd.DataFrame:
    resp = requests.get(COT_URL, timeout=30)
    resp.raise_for_status()
    # CFTC files are pipe-delimited
    lines = resp.text.splitlines()
    df = pd.read_csv(StringIO("\n".join(lines)), sep="|", skiprows=0, low_memory=False)
    return df


def get_cot_for_currencies(currencies: list[str]) -> str:
    """Fetch COT positioning data for specific currencies.

    Args:
        currencies: List of 3-letter currency codes (e.g., ["EUR", "GBP"])

    Returns:
        Newline-separated net speculative positioning per currency.
    """
    try:
        df = fetch_cot_legacy()
        summaries = []
        for currency in currencies:
            code = COT_CODES.get(currency.upper())
            if not code:
                summaries.append(f"{currency}: COT code not configured")
                continue

            row = df[df["Market and Exchange Names"].str.contains(code, na=False)]
            if not row.empty:
                non_comm_long = pd.to_numeric(row.iloc[0]["Noncommercial Longs"], errors="coerce")
                non_comm_short = pd.to_numeric(row.iloc[0]["Noncommercial Shorts"], errors="coerce")
                net = non_comm_long - non_comm_short
                direction = "long" if net > 0 else "short"
                summaries.append(f"{currency} net spec: {net:+.0f} contracts ({direction})")
            else:
                summaries.append(f"{currency}: COT data not found")
        return "\n".join(summaries)
    except Exception as e:
        return f"COT data unavailable: {e}"


# --- Legacy wrapper (for backward compatibility) ---

def get_cot_positioning() -> str:
    """Legacy: fetch all configured currencies."""
    return get_cot_for_currencies(list(COT_CODES.keys()))
