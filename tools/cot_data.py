import re
import requests

COT_URL = "https://www.cftc.gov/dea/futures/deacmesf.htm"

# --- Demo scope: 4 major currencies ---
COT_CODES = {
    "EUR": "099741",
    "GBP": "096742",
    "JPY": "097741",
    "USD": "095741",
}


def _parse_cot_block(text: str, code: str) -> tuple[int, int] | None:
    """Parse non-commercial long/short from a CFTC preformatted text block."""
    # Find the block containing this code
    pattern = re.compile(rf"Code-{code}\b", re.IGNORECASE)
    match = pattern.search(text)
    if not match:
        return None

    # Extract a chunk of text after the code (enough to cover one instrument block)
    start = match.start()
    block = text[start:start + 1500]

    # Find the "COMMITMENTS" line and the numeric line immediately after it
    lines = block.splitlines()
    for i, line in enumerate(lines):
        if "COMMITMENTS" in line:
            # The next non-empty line contains the numbers
            for j in range(i + 1, min(i + 5, len(lines))):
                num_line = lines[j].strip()
                if num_line and num_line[0].isdigit():
                    # Split on whitespace and remove commas
                    nums = [n.replace(",", "") for n in num_line.split()]
                    if len(nums) >= 2:
                        try:
                            non_comm_long = int(nums[0])
                            non_comm_short = int(nums[1])
                            return non_comm_long, non_comm_short
                        except ValueError:
                            continue
            break
    return None


def fetch_cot_text() -> str:
    """Fetch the CFTC COT report and extract text from the <pre> tag."""
    resp = requests.get(COT_URL, timeout=30)
    resp.raise_for_status()
    # The data is inside a <pre> tag; fall back to full text if not found
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(resp.text, "html.parser")
    pre = soup.find("pre")
    return pre.get_text() if pre else resp.text


def get_cot_for_currencies(currencies: list[str]) -> str:
    """Fetch COT positioning data for specific currencies.

    Args:
        currencies: List of 3-letter currency codes (e.g., ["EUR", "GBP"])

    Returns:
        Newline-separated net speculative positioning per currency.
    """
    try:
        text = fetch_cot_text()
        summaries = []
        for currency in currencies:
            code = COT_CODES.get(currency.upper())
            if not code:
                summaries.append(f"{currency}: COT code not configured")
                continue

            result = _parse_cot_block(text, code)
            if result:
                non_comm_long, non_comm_short = result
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
