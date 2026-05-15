import os
from langchain_openai import ChatOpenAI
from langsmith import traceable
from core.config import LANGSMITH_TRACING, LANGSMITH_PROJECT

def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    kwargs = {
        "model": os.environ.get("DEFAULT_MODEL", "inclusionai/ring-2.6-1t:free"),
        "openai_api_key": os.environ["OPENROUTER_API_KEY"],
        "openai_api_base": "https://openrouter.ai/api/v1",
        "temperature": temperature,
        "max_tokens": 4096,
    }
    return ChatOpenAI(**kwargs)
