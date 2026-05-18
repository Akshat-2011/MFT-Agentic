import os
import re
from langchain_openai import ChatOpenAI
from langsmith import traceable
from core.config import LANGSMITH_TRACING, LANGSMITH_PROJECT


def strip_markdown_fences(text: str) -> str:
    """Strip markdown code fences (```json ... ```) from LLM output.

    Handles leading preamble text AND trailing text after the closing fence.
    Finds the first opening fence anywhere in the text, extracts content
    between it and the matching closing fence.
    If no fences are found, returns the text stripped.
    """
    text = text.strip()
    # Find first opening fence anywhere in text (handles leading preamble)
    match = re.search(r'```(?:\w+)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def extract_json_object(text: str) -> str:
    """Extract the first top-level JSON object from a string.

    Useful when an LLM returns valid JSON followed by explanatory text.
    Uses brace counting to find the matching closing brace.
    """
    text = text.strip()
    start = text.find('{')
    if start == -1:
        return text  # No JSON object found, let caller handle it

    brace_count = 0
    in_string = False
    escape_next = False

    for i, ch in enumerate(text[start:], start=start):
        if escape_next:
            escape_next = False
            continue
        if ch == '\\':
            escape_next = True
            continue
        if ch == '"' and not escape_next:
            in_string = not in_string
            continue
        if not in_string:
            if ch == '{':
                brace_count += 1
            elif ch == '}':
                brace_count -= 1
                if brace_count == 0:
                    return text[start:i + 1]

    # Unbalanced braces — return from start to end and let json.loads fail cleanly
    return text[start:]


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    kwargs = {
        "model": os.environ.get("DEFAULT_MODEL", "openrouter/owl-alpha"),
        "openai_api_key": os.environ["OPENROUTER_API_KEY"],
        "openai_api_base": "https://openrouter.ai/api/v1",
        "temperature": temperature,
        "max_tokens": 4096,
    }
    return ChatOpenAI(**kwargs)
