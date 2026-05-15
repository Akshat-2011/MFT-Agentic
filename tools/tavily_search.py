import os
from tavily import TavilyClient

_client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])

def search_macro_context(query: str, max_results: int = 5) -> str:
    response = _client.search(query, max_results=max_results)
    snippets = []
    for r in response.get("results", []):
        snippets.append(f"- {r['title']}: {r['content'][:300]}")
    return "\n".join(snippets)
