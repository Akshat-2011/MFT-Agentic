import arxiv

def search_fx_papers(query: str, max_results: int = 3) -> str:
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    snippets = []
    for paper in search.results():
        snippets.append(f"- {paper.title}: {paper.summary[:300]}")
    return "\n".join(snippets)
