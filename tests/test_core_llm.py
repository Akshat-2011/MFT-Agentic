"""Unit tests for core.llm utilities."""

import json
import os
from unittest.mock import patch, MagicMock

import pytest

from core.llm import strip_markdown_fences, extract_json_object, get_llm, _is_transient_error, invoke_with_retry


# ── strip_markdown_fences ─────────────────────────────────────────

class TestStripMarkdownFences:
    def test_json_fence(self):
        text = '```json\n{"a": 1}\n```'
        assert strip_markdown_fences(text) == '{"a": 1}'

    def test_python_fence(self):
        text = '```python\nx = 1\n```'
        assert strip_markdown_fences(text) == 'x = 1'

    def test_no_fence(self):
        text = 'plain text'
        assert strip_markdown_fences(text) == 'plain text'

    def test_trailing_text_after_fence(self):
        text = '```json\n{"a": 1}\n```\nExtra explanation here'
        assert strip_markdown_fences(text) == '{"a": 1}'

    def test_inline_fence(self):
        text = '```\ninline code\n```'
        assert strip_markdown_fences(text) == 'inline code'

    def test_leading_newlines(self):
        text = '\n\n```json\n{"a": 1}\n```\n'
        assert strip_markdown_fences(text) == '{"a": 1}'


# ── extract_json_object ───────────────────────────────────────────

class TestExtractJsonObject:
    def test_simple_object(self):
        text = '{"a": 1} extra text'
        assert extract_json_object(text) == '{"a": 1}'

    def test_nested_object(self):
        text = '{"a": {"b": 1}} extra'
        assert extract_json_object(text) == '{"a": {"b": 1}}'

    def test_escaped_quotes(self):
        text = '{"a": "say \\"hi\\""}'
        assert extract_json_object(text) == '{"a": "say \\"hi\\""}'

    def test_unbalanced_braces_fallback(self):
        text = '{"a": 1'
        assert extract_json_object(text) == '{"a": 1'

    def test_no_brace(self):
        text = 'no json here'
        assert extract_json_object(text) == 'no json here'

    def test_json_followed_by_explanatory_text(self):
        text = '{"result": "ok"}\nThis is a great result.'
        assert extract_json_object(text) == '{"result": "ok"}'

    def test_multiple_objects(self):
        text = '{"first": 1}{"second": 2}'
        assert extract_json_object(text) == '{"first": 1}'

    def test_object_with_braces_in_string(self):
        text = '{"code": "if (x) { y = 1 }"}'
        assert extract_json_object(text) == '{"code": "if (x) { y = 1 }"}'

    def test_backslash_before_quote(self):
        text = '{"path": "C:\\\\Users\\\\test"}'
        assert extract_json_object(text) == '{"path": "C:\\\\Users\\\\test"}'


# ── get_llm ───────────────────────────────────────────────────────

class TestGetLlm:
    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key"}, clear=False)
    def test_get_llm_default_model(self):
        with patch("core.llm.ChatOpenAI") as mock_cls:
            get_llm()
            call_kwargs = mock_cls.call_args.kwargs
            assert call_kwargs["model"] == "openrouter/owl-alpha"
            assert call_kwargs["openai_api_key"] == "test_key"
            assert call_kwargs["openai_api_base"] == "https://openrouter.ai/api/v1"
            assert call_kwargs["temperature"] == 0.0
            assert call_kwargs["max_tokens"] == 4096

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key", "DEFAULT_MODEL": "custom/model"}, clear=False)
    def test_get_llm_env_model_override(self):
        with patch("core.llm.ChatOpenAI") as mock_cls:
            get_llm()
            call_kwargs = mock_cls.call_args.kwargs
            assert call_kwargs["model"] == "custom/model"

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "test_key"}, clear=False)
    def test_get_llm_custom_temperature(self):
        with patch("core.llm.ChatOpenAI") as mock_cls:
            get_llm(temperature=0.5)
            call_kwargs = mock_cls.call_args.kwargs
            assert call_kwargs["temperature"] == 0.5


# ── _is_transient_error ───────────────────────────────────────────

class TestIsTransientError:
    def test_provider_error(self):
        assert _is_transient_error(Exception("provider returned error")) is True

    def test_502_503_504(self):
        assert _is_transient_error(Exception("502 Bad Gateway")) is True
        assert _is_transient_error(Exception("503 Service Unavailable")) is True
        assert _is_transient_error(Exception("504 Gateway Timeout")) is True

    def test_connection_timeout(self):
        assert _is_transient_error(Exception("connection reset")) is True
        assert _is_transient_error(Exception("timeout")) is True

    def test_rate_limit(self):
        assert _is_transient_error(Exception("rate limit exceeded")) is True
        assert _is_transient_error(Exception("too many requests")) is True

    def test_httpx(self):
        import httpx
        assert _is_transient_error(httpx.ConnectError("fail")) is True

    def test_exception_with_code_attribute(self):
        class CodedExc(Exception):
            def __init__(self, msg, code):
                super().__init__(msg)
                self.code = code
        assert _is_transient_error(CodedExc("bad gateway", 502)) is True
        assert _is_transient_error(CodedExc("rate limit", 429)) is True
        assert _is_transient_error(CodedExc("server error", 500)) is False

    def test_non_transient(self):
        assert _is_transient_error(Exception("invalid api key")) is False
        assert _is_transient_error(Exception("random failure")) is False


# ── invoke_with_retry ─────────────────────────────────────────────

class TestInvokeWithRetry:
    def test_success_on_first_attempt(self):
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = {"content": "ok"}
        result = invoke_with_retry(mock_llm, [{"role": "user", "content": "hi"}], max_retries=1)
        assert result == {"content": "ok"}
        assert mock_llm.invoke.call_count == 1

    @patch("core.llm.time.sleep")
    def test_retries_on_transient_error(self, mock_sleep):
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = [
            Exception("502 Bad Gateway"),
            {"content": "ok"},
        ]
        result = invoke_with_retry(mock_llm, [{"role": "user", "content": "hi"}], max_retries=2)
        assert result == {"content": "ok"}
        assert mock_llm.invoke.call_count == 2

    @patch("core.llm.time.sleep")
    def test_raises_after_exhaustion(self, mock_sleep):
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("502 Bad Gateway")
        with pytest.raises(Exception, match="502 Bad Gateway"):
            invoke_with_retry(mock_llm, [{"role": "user", "content": "hi"}], max_retries=1)
        assert mock_llm.invoke.call_count == 2  # initial + 1 retry

    def test_no_retry_on_non_transient(self):
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("invalid api key")
        with pytest.raises(Exception, match="invalid api key"):
            invoke_with_retry(mock_llm, [{"role": "user", "content": "hi"}], max_retries=3)
        assert mock_llm.invoke.call_count == 1
