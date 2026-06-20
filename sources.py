"""
sources.py — pluggable source connectors for the research agent.

Each connector returns a list of dicts with:
  { "text": str, "url": str, "title": str, "source_type": str }

Adding a new source = write a class with a .fetch(query) method.
"""

import re
import requests
import feedparser
from rich.console import Console

console = Console()


class WebSearchSource:
    """
    Live web search via DuckDuckGo (no API key required).

    Uses the duckduckgo-search library which scrapes DDG's HTML endpoint.
    In production you'd swap this for Bing Search API or SerpAPI for
    higher rate limits and more reliable results.
    """
    name = "web"

    def __init__(self, max_results: int = 5):
        self.max_results = max_results

    def fetch(self, query: str) -> list[dict]:
        try:
            from ddgs import DDGS
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(query, max_results=self.max_results):
                    results.append({
                        "text":        r.get("body", ""),
                        "url":         r.get("href", ""),
                        "title":       r.get("title", ""),
                        "source_type": "web",
                    })
            console.print(f"  [dim]web: fetched {len(results)} results[/dim]")
            return results
        except Exception as e:
            console.print(f"  [yellow]web search failed: {e}[/yellow]")
            return []


class ArxivSource:
    """
    Search arXiv papers via its public Atom feed API (no key needed).

    Returns the abstract of each paper as text, plus a link to the full PDF.
    The arXiv API is free and doesn't require authentication — great for demos.
    """
    name = "arxiv"
    BASE  = "http://export.arxiv.org/api/query"

    def __init__(self, max_results: int = 3):
        self.max_results = max_results

    def fetch(self, query: str) -> list[dict]:
        try:
            params = {
                "search_query": f"all:{query}",
                "start":        0,
                "max_results":  self.max_results,
                "sortBy":       "relevance",
            }
            resp = requests.get(self.BASE, params=params, timeout=10)
            resp.raise_for_status()
            feed = feedparser.parse(resp.text)

            results = []
            for entry in feed.entries:
                # Clean up abstract whitespace
                abstract = re.sub(r"\s+", " ", entry.get("summary", "")).strip()
                results.append({
                    "text":        abstract,
                    "url":         entry.get("link", ""),
                    "title":       entry.get("title", "").replace("\n", " ").strip(),
                    "source_type": "arxiv",
                    "authors":     ", ".join(
                        a.get("name", "") for a in entry.get("authors", [])
                    ),
                    "published":   entry.get("published", "")[:10],
                })
            console.print(f"  [dim]arxiv: fetched {len(results)} papers[/dim]")
            return results
        except Exception as e:
            console.print(f"  [yellow]arXiv fetch failed: {e}[/yellow]")
            return []


class LocalDocsSource:
    """
    Your own ingested documents from ChromaDB.
    Wraps the same vector store used in the basic RAG app.
    """
    name = "local"

    def __init__(self, collection):
        self.collection = collection

    def fetch(self, query: str, top_k: int = 3) -> list[dict]:
        if self.collection.count() == 0:
            return []
        try:
            results = self.collection.query(
                query_texts=[query],
                n_results=min(top_k, self.collection.count()),
                include=["documents", "metadatas", "distances"],
            )
            out = []
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                out.append({
                    "text":        doc,
                    "url":         "",
                    "title":       f"{meta.get('source','?')} — chunk {meta.get('chunk_index','?')}",
                    "source_type": "local",
                    "similarity":  round(1 - dist, 3),
                })
            console.print(f"  [dim]local docs: fetched {len(out)} chunks[/dim]")
            return out
        except Exception as e:
            console.print(f"  [yellow]local docs fetch failed: {e}[/yellow]")
            return []
