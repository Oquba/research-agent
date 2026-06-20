"""
agent.py — the Research Agent.

Architecture:
  1. PLAN    — LLM decides which sources to query and rewrites the query per source
  2. FETCH   — all sources run in parallel (threads)
  3. RANK    — embed all results, keep top-k by cosine similarity to the question
  4. DEDUPE  — drop near-duplicate chunks (cosine > 0.97)
  5. SYNTH   — LLM synthesises a final answer with inline citations

This is the "agentic" pattern: the LLM is used twice —
  once to PLAN (decide what to do) and once to SYNTHESISE (produce the answer).
That's the core idea behind agents: LLM as a reasoning engine, not just a text generator.
"""

import os
import json
import re
import concurrent.futures
from typing import Optional

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

from sources import WebSearchSource, ArxivSource, LocalDocsSource

load_dotenv()

console = Console()

EMBED_MODEL  = "text-embedding-3-small"
CHAT_MODEL   = "gpt-4o-mini"
TOP_K        = 8    # max results to pass to final synthesis
MIN_TEXT_LEN = 60   # ignore snippets shorter than this


class ResearchAgent:
    def __init__(self):
        self.client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

        # Vector store for local docs + re-ranking
        self.chroma  = chromadb.PersistentClient(path="./chroma_db")
        self.embed_fn = embedding_functions.OpenAIEmbeddingFunction(
            api_key=os.environ["OPENAI_API_KEY"],
            model_name=EMBED_MODEL,
        )
        self.collection = self.chroma.get_or_create_collection(
            name="local_docs",
            embedding_function=self.embed_fn,
        )

        # Source connectors
        self.sources = {
            "web":   WebSearchSource(max_results=5),
            "arxiv": ArxivSource(max_results=4),
            "local": LocalDocsSource(self.collection),
        }

    # ─── step 1: plan ────────────────────────────────────────────────────────

    def plan(self, question: str) -> dict:
        """
        Ask the LLM which sources to use and how to rephrase the query for each.

        Why rephrase per source? A good arXiv query is different from a good
        web search query. 'transformer attention mechanism' works for arXiv;
        'how does transformer attention work explained simply' works better for web.

        Returns a dict like:
          {
            "web":   "how does transformer attention work",
            "arxiv": "transformer self-attention mechanism survey",
            "local": "transformer attention"   # or null to skip
          }
        """
        system = """You are a research planning assistant.
Given a research question, output a JSON object specifying:
- which sources to use (web, arxiv, local)
- the best search query for each source

Rules:
- Use "arxiv" only if the question is about scientific/technical topics
- Use "local" only if the question might be answered by personal notes/docs
- Always use "web" unless the question is clearly about unpublished personal info
- Tailor each query to the source — arxiv queries should be technical, web queries more natural
- Output ONLY valid JSON, no markdown, no explanation

Example output:
{
  "web": "how does CRISPR gene editing work",
  "arxiv": "CRISPR Cas9 mechanism review",
  "local": null
}"""

        resp = self.client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[
                {"role": "system", "content": system},
                {"role": "user",   "content": question},
            ],
            temperature=0,
        )

        raw = resp.choices[0].message.content.strip()
        # Strip markdown fences if present
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()

        try:
            plan = json.loads(raw)
        except json.JSONDecodeError:
            # Fallback: use all sources with original query
            plan = {"web": question, "arxiv": question, "local": question}

        return plan

    # ─── step 2: fetch ───────────────────────────────────────────────────────

    def fetch_all(self, plan: dict) -> list[dict]:
        """
        Run all sources in parallel using a thread pool.

        Why parallel? Each source makes network requests. Running them
        concurrently cuts total wait time from sum(latencies) to max(latency).
        """
        results = []

        def fetch_source(name: str, query: str) -> list[dict]:
            if query is None:
                return []
            source = self.sources.get(name)
            if source is None:
                return []
            return source.fetch(query)

        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            futures = {
                pool.submit(fetch_source, name, query): name
                for name, query in plan.items()
            }
            for future in concurrent.futures.as_completed(futures):
                try:
                    results.extend(future.result())
                except Exception as e:
                    console.print(f"  [yellow]source error: {e}[/yellow]")

        # Filter out empty / very short snippets
        return [r for r in results if len(r.get("text", "")) >= MIN_TEXT_LEN]

    # ─── step 3: rank + dedupe ───────────────────────────────────────────────

    def rank_and_dedupe(self, question: str, results: list[dict]) -> list[dict]:
        """
        Re-rank all results by semantic similarity to the question,
        then drop near-duplicates.

        Why re-rank? Each source returns results ranked by *its own* relevance
        signal. Web search ranks by PageRank, arXiv by keyword match. Neither
        knows about the other's results or your actual question. A unified
        semantic re-ranking gives the synthesiser the best possible context.

        Why dedupe? Web snippets often repeat the same sentence slightly reworded.
        Feeding duplicates wastes context window tokens.
        """
        if not results:
            return []

        texts = [r["text"] for r in results]

        # Embed question + all result texts in one batch (1 API call)
        all_texts = [question] + texts
        resp      = self.client.embeddings.create(model=EMBED_MODEL, input=all_texts)
        embeds    = [e.embedding for e in resp.data]

        q_vec   = embeds[0]
        r_vecs  = embeds[1:]

        def cosine(a, b):
            dot  = sum(x*y for x,y in zip(a,b))
            magA = sum(x*x for x in a) ** 0.5
            magB = sum(x*x for x in b) ** 0.5
            return dot / (magA * magB) if magA and magB else 0.0

        # Score each result
        for i, r in enumerate(results):
            r["_score"] = cosine(q_vec, r_vecs[i])
            r["_vec"]   = r_vecs[i]

        # Sort by relevance
        results.sort(key=lambda r: r["_score"], reverse=True)

        # Deduplicate: if two results are >97% similar to each other, keep the higher-scored one
        deduped = []
        for r in results:
            is_dup = any(
                cosine(r["_vec"], kept["_vec"]) > 0.97
                for kept in deduped
            )
            if not is_dup:
                deduped.append(r)

        # Clean up internal fields before returning
        for r in deduped:
            r.pop("_vec", None)

        return deduped[:TOP_K]

    # ─── step 4: synthesise ──────────────────────────────────────────────────

    def synthesise(self, question: str, results: list[dict]) -> str:
        """
        Send the question + all ranked results to the LLM for final synthesis.

        The LLM is instructed to:
        - synthesise across sources (not just summarise each one)
        - use inline citations [1], [2], ...
        - flag conflicts between sources
        - admit when information is missing
        """
        if not results:
            return "No relevant results were found across any source."

        # Build context string with numbered references
        context_parts = []
        for i, r in enumerate(results, 1):
            label = f"[{i}] ({r['source_type'].upper()}) {r.get('title','')}"
            if r.get("url"):
                label += f" — {r['url']}"
            if r.get("published"):
                label += f" ({r['published']})"
            context_parts.append(f"{label}\n{r['text']}")

        context = "\n\n---\n\n".join(context_parts)

        prompt = f"""You are a research analyst synthesising information from multiple sources.

SOURCES:
{context}

QUESTION: {question}

Instructions:
- Write a comprehensive, well-structured answer synthesising ALL relevant sources
- Use inline citations like [1], [2] referring to the source numbers above
- If sources conflict, note the disagreement explicitly
- Distinguish between web sources (current/practical) and arXiv papers (academic/rigorous)
- End with a "References" section listing sources you cited
- If information is missing or uncertain, say so clearly

ANSWER:"""

        resp = self.client.chat.completions.create(
            model=CHAT_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        return resp.choices[0].message.content.strip()

    # ─── main entry point ────────────────────────────────────────────────────

    def research(self, question: str) -> str:
        """Run the full agentic pipeline."""
        console.rule("[bold]Research Agent[/bold]")
        console.print(f"[bold]Question:[/bold] {question}\n")

        # Step 1: Plan
        console.print("[bold]Step 1 — Planning sources…[/bold]")
        plan = self.plan(question)
        for source, query in plan.items():
            if query:
                console.print(f"  [cyan]{source:8}[/cyan] → {query}")
        console.print()

        # Step 2: Fetch (parallel)
        console.print("[bold]Step 2 — Fetching from sources…[/bold]")
        raw_results = self.fetch_all(plan)
        console.print(f"  → {len(raw_results)} raw results collected\n")

        if not raw_results:
            return "Could not fetch results from any source. Check your internet connection."

        # Step 3: Rank + dedupe
        console.print("[bold]Step 3 — Ranking and deduplicating…[/bold]")
        ranked = self.rank_and_dedupe(question, raw_results)
        console.print(f"  → {len(ranked)} results after ranking/dedup\n")

        # Print ranked results table
        table = Table(box=box.SIMPLE, show_header=True, header_style="bold")
        table.add_column("#",      width=3)
        table.add_column("Type",   width=7)
        table.add_column("Score",  width=7)
        table.add_column("Title",  width=50)
        for i, r in enumerate(ranked, 1):
            table.add_row(
                str(i),
                r["source_type"],
                f"{r['_score']:.3f}",
                (r.get("title") or r["text"])[:55],
            )
        console.print(table)

        # Step 4: Synthesise
        console.print("[bold]Step 4 — Synthesising answer…[/bold]\n")
        answer = self.synthesise(question, ranked)
        console.print(Panel(answer, title="[bold green]Research Summary[/bold green]", expand=False))

        return answer

    # ─── local doc ingestion ─────────────────────────────────────────────────

    def ingest_file(self, path: str) -> int:
        """Add a local file to the vector store for retrieval."""
        from pathlib import Path
        import re as _re

        p = Path(path)
        if p.suffix.lower() == ".pdf":
            from pypdf import PdfReader
            text = "\n\n".join(pg.extract_text() or "" for pg in PdfReader(str(p)).pages)
        else:
            text = p.read_text(encoding="utf-8")

        text   = _re.sub(r"\s+", " ", text).strip()
        chunks = [text[i:i+500] for i in range(0, len(text), 450)]
        ids    = [f"{p.name}::chunk_{i}" for i in range(len(chunks))]
        metas  = [{"source": p.name, "chunk_index": i} for i in range(len(chunks))]

        self.collection.upsert(documents=chunks, ids=ids, metadatas=metas)
        console.print(f"[green]Ingested[/green] {p.name} → {len(chunks)} chunks")
        return len(chunks)
