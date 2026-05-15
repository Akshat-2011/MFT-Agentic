import pandas as pd
from io import StringIO
import requests

COT_URL = "https://www.cftc.gov/dea/futures/deacmesf.htm"

# Legacy COT: EUR=099741, GBP=096742, JPY=097741
COT_CODES = {
    "EUR": "099741",
    "GBP": "096742",
    "JPY": "097741",
}

def fetch_cot_legacy() -> pd.DataFrame:
    resp = requests.get(COT_URL, timeout=30)
    resp.raise_for_status()
    # CFTC files are pipe-delimited with header on second line
    lines = resp.text.splitlines()
    df = pd.read_csv(StringIO("\n".join(lines)), sep="|", skiprows=0, low_memory=False)
    return df

def get_cot_positioning() -> str:
    try:
        df = fetch_cot_legacy()
        summaries = []
        for currency, code in COT_CODES.items():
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
