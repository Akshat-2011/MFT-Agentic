"""Unit tests for core.llm utilities."""

import json
import os
from unittest.mock import patch

import pytest

from core.llm import strip_markdown_fences, extract_json_object, get_llm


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
