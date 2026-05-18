import os
import re
import time
import random
from langchain_openai import ChatOpenAI
from langsmith import traceable
from core.config import LANGSMITH_TRACING, LANGSMITH_PROJECT
from core.logging_config import get_logger

logger = get_logger(__name__)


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


# ── Retry logic for transient LLM failures ────────────────────────

_MAX_RETRIES = 3
_BASE_DELAY = 2.0  # seconds


def _is_transient_error(exc: Exception) -> bool:
    """Determine if an exception is worth retrying."""
    msg = str(exc).lower()
    # OpenRouter / provider transient errors
    if "provider returned error" in msg:
        return True
    if "502" in msg or "503" in msg or "504" in msg:
        return True
    # HTTP / connection errors
    if "connection" in msg or "timeout" in msg:
        return True
    if "rate limit" in msg or "too many requests" in msg:
        return True
    # OpenAI-specific transient codes
    if hasattr(exc, "code"):
        code = getattr(exc, "code", None)
        if code in (502, 503, 504, 429, 529):
            return True
    # httpx exceptions
    if "httpx" in type(exc).__module__.lower():
        return True
    return False


def invoke_with_retry(llm: ChatOpenAI, messages: list[dict], max_retries: int = _MAX_RETRIES) -> object:
    """Invoke LLM with exponential-backoff retry on transient errors.

    Args:
        llm: Configured ChatOpenAI instance.
        messages: List of {"role": ..., "content": ...} dicts.
        max_retries: Number of retry attempts (default 3).

    Returns:
        The LLM response object (same as llm.invoke).

    Raises:
        The last exception if all retries are exhausted.
    """
    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return llm.invoke(messages)
        except Exception as exc:
            last_exc = exc
            if attempt < max_retries and _is_transient_error(exc):
                delay = (_BASE_DELAY ** attempt) + random.uniform(0, 1)
                logger.warning(
                    "LLM call failed (attempt %d/%d) | retrying in %.1fs | error=%s",
                    attempt + 1, max_retries + 1, delay, str(exc)[:150]
                )
                time.sleep(delay)
            else:
                break
    logger.error("LLM call failed after %d attempts | error=%s", max_retries + 1, str(last_exc)[:200])
    raise last_exc
