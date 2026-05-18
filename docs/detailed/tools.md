# Tools — Detailed Documentation

The `tools/` module provides data fetching wrappers for external APIs and data sources. All tools return strings for direct injection into LLM prompts.

---

## Design Principle: String Output

All tools return strings rather than DataFrames or structured objects. This design choice:
- **Avoids serialization issues:** No need to convert DataFrames to JSON for LLM prompts
- **Allows direct injection:** Tool output can be concatenated directly into prompt strings
- **Simplifies error handling:** Errors are returned as human-readable strings

---

## 1. `tools/tavily_search.py` — Web Search

**Function:** `search_macro_context(query: str) -> str`

**Data source:** Tavily API (https://tavily.com)

**Behavior:**
1. Calls Tavily search with the provided query
2. Returns a formatted string with search results

**Typical output format:**
```
Tavily Search Results for: "mean-reversion FX trading strategy"

1. Title: ...
   URL: ...
   Content: ...

2. Title: ...
   ...
```

**Error handling:** Returns error message string if API call fails.

---

## 2. `tools/arxiv_search.py` — Academic Paper Search

**Function:** `search_fx_papers(query: str) -> str`

**Data source:** arXiv API (http://export.arxiv.org/api/query)

**Behavior:**
1. Searches arXiv for papers matching the query
2. Returns a formatted string with paper titles, authors, abstracts, and URLs

**Typical output format:**
```
arXiv Papers for: "foreign exchange quantitative strategy"

1. Title: ...
   Authors: ...
   Summary: ...
   URL: ...
```

**Error handling:** Returns error message string if API call fails.

---

## 3. `tools/fx_data.py` — FX Price Data

**Functions:**
- `get_recent_fx_summary(tickers: list[str]) -> str`
- `get_vix_summary() -> str`

**Data source:** Yahoo Finance via `yfinance`

**Behavior:**
1. Downloads recent OHLCV data for the specified FX tickers
2. Computes summary statistics (current price, daily change, volatility)
3. Returns formatted string

**Typical output format:**
```
FX Data Summary:

EURUSD=X:
  Current: 1.0845
  Change: +0.12%
  Volatility (20d): 8.5%

GBPUSD=X:
  Current: 1.2630
  ...
```

**VIX Summary:**
```
VIX (Volatility Index):
  Current: 14.2
  Change: -2.1%
```

**Error handling:** Returns error message string if download fails.

---

## 4. `tools/fred_data.py` — Macroeconomic Data

**Function:** `get_macro_summary_for_currencies(currencies: list[str]) -> str`

**Data source:** FRED (Federal Reserve Economic Data) via `pandas_datareader`

**Behavior:**
1. Maps currencies to FRED series codes (see Data Router mappings)
2. Downloads latest values for each series
3. Returns formatted string with macro indicators

**Typical output format:**
```
Macroeconomic Data Summary:

USD — DGS10 (US 10-Year Treasury):
  Current: 4.32%
  Change (1m): +0.15%

EUR — IRLTLT01EZM156N (Germany 10-Year):
  Current: 2.45%
  ...
```

**Error handling:** Returns error message string if download fails.

**Note:** No API key required for FRED data.

---

## 5. `tools/cot_data.py` — Commitment of Traders

**Function:** `get_cot_for_currencies(currencies: list[str]) -> str`

**Data source:** CFTC COT reports (https://cftc.gov)

**Behavior:**
1. Scrapes CFTC COT report page for specified currency codes
2. Parses pipe-delimited CSV data
3. Returns formatted string with positioning data

**Typical output format:**
```
COT Positioning Data:

EUR (099741):
  Date: 2024-01-02
  Non-Commercial Long: 125,432
  Non-Commercial Short: 98,123
  Net Position: +27,309
  Change from Last: +3,421

GBP (096742):
  ...
```

**Error handling:** Returns error message string if scraping/parsing fails.

**Known Issue:** The COT data scraping is brittle. It scrapes HTML from `cftc.gov` and parses with pipe-delimited `pd.read_csv`. Will break if CFTC changes page layout or file format. **Severity: Medium** — planned hardening in Phase 1.

**Note:** No API key required for CFTC COT data.

---

## Tool Usage in Source Parser

The Source Parser dynamically selects which tools to call based on `data_sources_needed` from the research plan:

| Source | Tool Function | Input from `data_request` |
|---|---|---|
| `fx_data` | `get_recent_fx_summary` + `get_vix_summary` | `fx_tickers` |
| `fred_data` | `get_macro_summary_for_currencies` | `cot_currencies` |
| `cot_data` | `get_cot_for_currencies` | `cot_currencies` |
| `tavily` | `search_macro_context` | `tavily_queries[0]` |
| `arxiv` | `search_fx_papers` | `arxiv_queries[0]` |

All tool calls are executed in parallel via `ThreadPoolExecutor`.
