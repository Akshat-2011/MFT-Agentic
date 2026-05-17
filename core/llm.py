import os
import re
from langchain_openai import ChatOpenAI
from langsmith import traceable
from core.config import LANGSMITH_TRACING, LANGSMITH_PROJECT


def strip_markdown_fences(text: str) -> str:
    """Strip markdown code fences (```json ... ```) from LLM output."""
    text = text.strip()
    # Remove opening fence with optional language tag
    text = re.sub(r'^```(?:\w+)?\n?', '', text)
    # Remove closing fence
    text = re.sub(r'\n?```$', '', text)
    return text.strip()


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    kwargs = {
        "model": os.environ.get("DEFAULT_MODEL", "openrouter/owl-alpha"),
        "openai_api_key": os.environ["OPENROUTER_API_KEY"],
        "openai_api_base": "https://openrouter.ai/api/v1",
        "temperature": temperature,
        "max_tokens": 4096,
    }
    return ChatOpenAI(**kwargs)
