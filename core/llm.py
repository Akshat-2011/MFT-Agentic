import os
from langchain_openai import ChatOpenAI

def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(
        model="inclusionai/ring-2.6-1t:free",
        openai_api_key=os.environ["OPENROUTER_API_KEY"],
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=temperature,
        max_tokens=4096,
    )
