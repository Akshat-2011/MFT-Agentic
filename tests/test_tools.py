"""Mocked unit tests for all tool modules."""

import os
import sys
from unittest.mock import patch, MagicMock

import numpy as np
import pandas as pd
import pytest

# Prevent tavily_search from crashing on module import during test collection
os.environ.setdefault("TAVILY_API_KEY", "test_key")


# ── tools/tavily_search.py ────────────────────────────────────────

class TestTavilySearch:
    @patch("tools.tavily_search._client")
    def test_search_success(self, mock_client):
        mock_client.search.return_value = {
            "results": [
                {"title": "T1", "content": "C1" * 400},
                {"title": "T2", "content": "C2"},
            ]
        }
        from tools.tavily_search import search_macro_context
        result = search_macro_context("EURUSD outlook")
        assert "T1" in result
        assert "T2" in result

    @patch("tools.tavily_search._client")
    def test_search_empty(self, mock_client):
        mock_client.search.return_value = {"results": []}
        from tools.tavily_search import search_macro_context
        result = search_macro_context("query")
        assert result == ""


# ── tools/arxiv_search.py ─────────────────────────────────────────

class TestArxivSearch:
    def test_import_error(self):
        # Simulate arxiv module missing
        with patch.dict(sys.modules, {"arxiv": None}):
            import importlib
            import tools.arxiv_search as arxiv_mod
            importlib.reload(arxiv_mod)
            result = arxiv_mod.search_fx_papers("query")
            assert "unavailable" in result

    def test_success(self):
        mock_paper = MagicMock()
        mock_paper.title = "Paper 1"
        mock_paper.summary = "Summary" * 100
        mock_search = MagicMock()
        mock_search.results.return_value = [mock_paper]

        mock_arxiv = MagicMock()
        mock_arxiv.Search.return_value = mock_search
        mock_arxiv.SortCriterion = MagicMock()

        with patch.dict(sys.modules, {"arxiv": mock_arxiv}):
            import importlib
            import tools.arxiv_search as arxiv_mod
            importlib.reload(arxiv_mod)
            result = arxiv_mod.search_fx_papers("query")
            assert "Paper 1" in result

    def test_empty_results(self):
        mock_search = MagicMock()
        mock_search.results.return_value = []
        mock_arxiv = MagicMock()
        mock_arxiv.Search.return_value = mock_search
        mock_arxiv.SortCriterion = MagicMock()

        with patch.dict(sys.modules, {"arxiv": mock_arxiv}):
            import importlib
            import tools.arxiv_search as arxiv_mod
            importlib.reload(arxiv_mod)
            result = arxiv_mod.search_fx_papers("query")
            assert "No arXiv papers found" in result

    def test_429_retry_success(self):
        mock_paper = MagicMock()
        mock_paper.title = "Paper"
        mock_paper.summary = "Sum"
        mock_search = MagicMock()
        mock_search.results.side_effect = [
            Exception("429 Too Many Requests"),
            [mock_paper],
        ]
        mock_arxiv = MagicMock()
        mock_arxiv.Search.return_value = mock_search
        mock_arxiv.SortCriterion = MagicMock()

        with patch.dict(sys.modules, {"arxiv": mock_arxiv}):
            import importlib
            import tools.arxiv_search as arxiv_mod
            importlib.reload(arxiv_mod)
            result = arxiv_mod.search_fx_papers("query")
            assert "Paper" in result

    def test_429_max_retries(self):
        mock_search = MagicMock()
        mock_search.results.side_effect = Exception("429 Too Many Requests")
        mock_arxiv = MagicMock()
        mock_arxiv.Search.return_value = mock_search
        mock_arxiv.SortCriterion = MagicMock()

        with patch.dict(sys.modules, {"arxiv": mock_arxiv}):
            import importlib
            import tools.arxiv_search as arxiv_mod
            importlib.reload(arxiv_mod)
            result = arxiv_mod.search_fx_papers("query")
            assert "arXiv search unavailable" in result
            assert "429" in result

    def test_other_error(self):
        mock_search = MagicMock()
        mock_search.results.side_effect = Exception("Connection refused")
        mock_arxiv = MagicMock()
        mock_arxiv.Search.return_value = mock_search
        mock_arxiv.SortCriterion = MagicMock()

        with patch.dict(sys.modules, {"arxiv": mock_arxiv}):
            import importlib
            import tools.arxiv_search as arxiv_mod
            importlib.reload(arxiv_mod)
            result = arxiv_mod.search_fx_papers("query")
            assert "unavailable" in result


# ── tools/fx_data.py ──────────────────────────────────────────────

class TestFxData:
    def _make_hist(self, closes):
        idx = pd.date_range("2024-01-01", periods=len(closes), freq="h")
        high = np.array(closes) + 0.1
        low = np.array(closes) - 0.1
        return pd.DataFrame({"Close": closes, "High": high, "Low": low}, index=idx)

    @patch("tools.fx_data.yf.Ticker")
    def test_summary_success(self, mock_ticker_cls):
        hist = self._make_hist([1.0 + i * 0.01 for i in range(100)])
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = hist
        mock_ticker_cls.return_value = mock_ticker

        from tools.fx_data import get_recent_fx_summary
        result = get_recent_fx_summary(["EURUSD=X"])
        assert "EURUSD=X" in result
        assert "Close=" in result

    @patch("tools.fx_data.yf.Ticker")
    def test_summary_empty(self, mock_ticker_cls):
        mock_hist = pd.DataFrame()
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = mock_hist
        mock_ticker_cls.return_value = mock_ticker

        from tools.fx_data import get_recent_fx_summary
        result = get_recent_fx_summary(["EURUSD=X"])
        assert "No data" in result

    @patch("tools.fx_data.yf.Ticker")
    def test_multiple_pairs(self, mock_ticker_cls):
        hist = self._make_hist([1.0] * 100)
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = hist
        mock_ticker_cls.return_value = mock_ticker

        from tools.fx_data import get_recent_fx_summary
        result = get_recent_fx_summary(["EURUSD=X", "GBPUSD=X"])
        assert result.count("Close=") == 2

    @patch("tools.fx_data.yf.Ticker")
    def test_vix_high(self, mock_ticker_cls):
        hist = pd.DataFrame({"Close": [30.0]}, index=pd.date_range("2024-01-01", periods=1))
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = hist
        mock_ticker_cls.return_value = mock_ticker

        from tools.fx_data import get_vix_summary
        result = get_vix_summary()
        assert "high" in result

    @patch("tools.fx_data.yf.Ticker")
    def test_vix_elevated(self, mock_ticker_cls):
        hist = pd.DataFrame({"Close": [22.0]}, index=pd.date_range("2024-01-01", periods=1))
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = hist
        mock_ticker_cls.return_value = mock_ticker

        from tools.fx_data import get_vix_summary
        result = get_vix_summary()
        assert "elevated" in result

    @patch("tools.fx_data.yf.Ticker")
    def test_vix_low(self, mock_ticker_cls):
        hist = pd.DataFrame({"Close": [15.0]}, index=pd.date_range("2024-01-01", periods=1))
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = hist
        mock_ticker_cls.return_value = mock_ticker

        from tools.fx_data import get_vix_summary
        result = get_vix_summary()
        assert "low" in result

    @patch("tools.fx_data.yf.Ticker")
    def test_vix_empty(self, mock_ticker_cls):
        mock_ticker = MagicMock()
        mock_ticker.history.return_value = pd.DataFrame()
        mock_ticker_cls.return_value = mock_ticker

        from tools.fx_data import get_vix_summary
        result = get_vix_summary()
        assert "No data" in result


# ── tools/fred_data.py ────────────────────────────────────────────

class TestFredData:
    @patch("tools.fred_data.requests.get")
    def test_fetch_single_success(self, mock_get):
        csv_text = "observation_date,value\n2024-01-01,4.5\n2024-01-02,4.6\n"
        mock_resp = MagicMock()
        mock_resp.text = csv_text
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        from tools.fred_data import _fetch_single_series
        result = _fetch_single_series("DGS10")
        assert "4.60%" in result
        assert "2024-01-02" in result

    @patch("tools.fred_data.requests.get")
    def test_fetch_single_empty(self, mock_get):
        csv_text = "observation_date,value\n2024-01-01,.\n"
        mock_resp = MagicMock()
        mock_resp.text = csv_text
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        from tools.fred_data import _fetch_single_series
        result = _fetch_single_series("DGS10")
        assert "no data returned" in result

    @patch("tools.fred_data.requests.get")
    def test_fetch_single_exception(self, mock_get):
        mock_get.side_effect = Exception("Timeout")

        from tools.fred_data import _fetch_single_series
        result = _fetch_single_series("DGS10")
        assert "unavailable" in result

    @patch("tools.fred_data._fetch_single_series")
    def test_get_macro_summary_success(self, mock_fetch):
        mock_fetch.return_value = "DGS10: 4.50%"
        from tools.fred_data import get_macro_summary_for_currencies
        result = get_macro_summary_for_currencies(["USD"])
        assert "4.50%" in result

    @patch("tools.fred_data._fetch_single_series")
    def test_get_macro_summary_no_valid(self, mock_fetch):
        from tools.fred_data import get_macro_summary_for_currencies
        result = get_macro_summary_for_currencies(["XYZ"])
        assert "No valid FRED series" in result

    @patch("tools.fred_data.get_macro_summary_for_currencies")
    def test_legacy_yield_differentials(self, mock_macro):
        mock_macro.return_value = "spread"
        from tools.fred_data import get_yield_differentials
        result = get_yield_differentials()
        assert result == "spread"
        mock_macro.assert_called_with(["USD", "EUR"])

    @patch("tools.fred_data._fetch_single_series")
    def test_legacy_dxy(self, mock_fetch):
        mock_fetch.return_value = "DXY: 100"
        from tools.fred_data import get_dxy_summary
        result = get_dxy_summary()
        assert "DXY" in result
        mock_fetch.assert_called_with("DTWEXBGS")

    @patch("tools.fred_data.get_macro_summary_for_currencies")
    @patch("tools.fred_data.get_dxy_summary")
    def test_legacy_macro_summary(self, mock_dxy, mock_macro):
        mock_macro.return_value = "yields"
        mock_dxy.return_value = "dxy"
        from tools.fred_data import get_macro_summary
        result = get_macro_summary()
        assert "yields" in result
        assert "dxy" in result


# ── tools/cot_data.py ─────────────────────────────────────────────

class TestCotData:
    def test_parse_cot_block_success(self):
        from tools.cot_data import _parse_cot_block
        text = "Some header\nCode-099741\nCOMMITMENTS\n123,456  78,910\n"
        result = _parse_cot_block(text, "099741")
        assert result == (123456, 78910)

    def test_parse_cot_block_code_not_found(self):
        from tools.cot_data import _parse_cot_block
        assert _parse_cot_block("no code", "099741") is None

    def test_parse_cot_block_no_commitments(self):
        from tools.cot_data import _parse_cot_block
        text = "Code-099741\n123,456  78,910\n"
        assert _parse_cot_block(text, "099741") is None

    def test_parse_cot_block_value_error(self):
        from tools.cot_data import _parse_cot_block
        # First token is numeric, second is not — should hit ValueError at lines 42-43
        text = "Code-099741\nCOMMITMENTS\n123,456  abc\n"
        assert _parse_cot_block(text, "099741") is None

    @patch("tools.cot_data.requests.get")
    def test_fetch_cot_text_success(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.text = "<html><pre>COT data here</pre></html>"
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        from tools.cot_data import fetch_cot_text
        result = fetch_cot_text()
        assert "COT data here" in result

    @patch("tools.cot_data.requests.get")
    def test_fetch_cot_text_no_pre(self, mock_get):
        mock_resp = MagicMock()
        mock_resp.text = "plain text"
        mock_resp.raise_for_status.return_value = None
        mock_get.return_value = mock_resp

        from tools.cot_data import fetch_cot_text
        result = fetch_cot_text()
        assert result == "plain text"

    @patch("tools.cot_data.fetch_cot_text")
    def test_get_cot_for_currencies_success(self, mock_fetch):
        mock_fetch.return_value = "Code-099741\nCOMMITMENTS\n100,000  50,000\n"
        from tools.cot_data import get_cot_for_currencies
        result = get_cot_for_currencies(["EUR"])
        assert "net spec: +50000 contracts (long)" in result

    @patch("tools.cot_data.fetch_cot_text")
    def test_get_cot_unknown_currency(self, mock_fetch):
        mock_fetch.return_value = ""
        from tools.cot_data import get_cot_for_currencies
        result = get_cot_for_currencies(["XYZ"])
        assert "COT code not configured" in result

    @patch("tools.cot_data.fetch_cot_text")
    def test_get_cot_not_found(self, mock_fetch):
        mock_fetch.return_value = ""
        from tools.cot_data import get_cot_for_currencies
        result = get_cot_for_currencies(["EUR"])
        assert "COT data not found" in result

    @patch("tools.cot_data.fetch_cot_text")
    def test_get_cot_exception(self, mock_fetch):
        mock_fetch.side_effect = Exception("Network error")
        from tools.cot_data import get_cot_for_currencies
        result = get_cot_for_currencies(["EUR"])
        assert "COT data unavailable" in result

    @patch("tools.cot_data.get_cot_for_currencies")
    def test_legacy_get_cot_positioning(self, mock_get):
        mock_get.return_value = "all cot"
        from tools.cot_data import get_cot_positioning
        result = get_cot_positioning()
        assert result == "all cot"
