import time
from core.logging_config import get_logger

logger = get_logger(__name__)

def search_fx_papers(query: str, max_results: int = 3) -> str:
    """Search arXiv for FX-related papers with retry on 429 rate limit."""
    try:
        import arxiv
    except ImportError:
        return "arXiv search unavailable: arxiv package not installed"

    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )

    # Retry with exponential backoff on 429
    max_retries = 3
    for attempt in range(1, max_retries + 1):
        try:
            snippets = []
            for paper in search.results():
                snippets.append(f"- {paper.title}: {paper.summary[:300]}")
            return "\n".join(snippets) if snippets else "No arXiv papers found for this query."
        except Exception as e:
            err_str = str(e)
            if "429" in err_str or "Too Many Requests" in err_str:
                if attempt < max_retries:
                    wait = 2 ** attempt  # 2, 4, 8 seconds
                    logger.warning("arXiv 429 (attempt %d/%d), retrying in %ds...", attempt, max_retries, wait)
                    time.sleep(wait)
                    continue
            logger.warning("arXiv search failed: %s", err_str[:200])
            return f"arXiv search unavailable: {err_str[:200]}"

    return "arXiv search unavailable: rate limited after retries"
