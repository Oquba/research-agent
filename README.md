# Multi-source Research Agent

An agentic RAG system that researches any question across three sources simultaneously:
- **Web** (DuckDuckGo — no API key needed)
- **arXiv** (academic papers — free public API)
- **Local docs** (your own notes/PDFs via ChromaDB)

Then synthesises a single cited answer.

## What makes this an "agent"?

A standard RAG app retrieves → generates. This agent has two LLM steps:

```
Question
   ↓
[LLM] PLAN — which sources? what query per source?
   ↓
[Parallel fetch] web + arXiv + local docs
   ↓
[Embed + rank] cosine similarity re-ranking across all results
   ↓
[Deduplicate] drop near-identical chunks
   ↓
[LLM] SYNTHESISE — write answer with inline citations
   ↓
Answer + References
```

The first LLM call (planning) decides *what* to do. The second (synthesis) produces the answer. This two-step pattern is the foundation of all agentic systems.

## Setup

```bash
cd research-agent
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Paste your OpenAI key in .env
```

## Usage

```bash
# Research a topic
python main.py research "How does RAG compare to fine-tuning LLMs?"
python main.py research "Latest advances in protein folding prediction"
python main.py research "What is the attention mechanism in transformers?"

# Add your own documents for local retrieval
python main.py ingest docs/my_notes.txt
python main.py ingest docs/paper.pdf
python main.py status
```

## File structure

```
research-agent/
├── agent.py           # Core agent: plan → fetch → rank → synthesise
├── sources.py         # Source connectors: web, arXiv, local docs
├── main.py            # CLI entrypoint
├── requirements.txt
├── .env.example
└── docs/              # Put your local documents here
```

## Component deep-dive

### Planning (`agent.plan`)
The LLM receives the question and outputs JSON specifying which sources to
query and how to rephrase the query for each. This is important because:
- A good arXiv query uses formal terminology ("transformer self-attention survey")
- A good web query is more conversational ("how does transformer attention work explained")
- Local docs may not need querying at all if the question is clearly general-purpose

### Parallel fetching (`agent.fetch_all`)
All source fetches run in a `ThreadPoolExecutor`. This cuts latency from the
sum of all request times to just the slowest one — typically arXiv at ~2s.

### Semantic re-ranking (`agent.rank_and_dedupe`)
Each source has its own relevance signal (PageRank for web, keyword match for
arXiv). After collecting all results, we embed everything in one batch call and
rank by cosine similarity to the original question. This gives a unified
relevance score across heterogeneous sources.

Deduplication drops any result that's >97% cosine similar to a higher-ranked
result already kept — this prevents the synthesiser wasting tokens on repeats.

### Synthesis (`agent.synthesise`)
The LLM sees all ranked results with numbered labels and is prompted to:
- Synthesise (not just summarise each source separately)
- Use inline citations [1], [2]…
- Flag conflicts between sources (web vs academic paper disagreements)
- Distinguish practical web knowledge from rigorous academic findings

## Interview talking points

- "The agent uses the LLM twice: once to plan retrieval strategy, once to synthesise — that's the core agentic loop"
- "Parallel fetching with ThreadPoolExecutor cuts latency from ~6s to ~2s when all three sources run simultaneously"
- "Semantic re-ranking is the key insight — each source ranks by its own signal, but cosine similarity gives a unified cross-source relevance score"
- "Deduplication prevents context window waste — web results especially tend to repeat the same snippet from multiple sites"
- "The planning step lets the agent skip irrelevant sources — a question about personal finances won't query arXiv"

## What to add next

| Feature | Benefit |
|---|---|
| Tool-use / function calling | Let the LLM explicitly call `search_web()` instead of planning via JSON — more robust |
| Multi-hop reasoning | If answer is incomplete, agent formulates a follow-up query automatically |
| Streamlit UI | Chat interface with source highlighting |
| LangSmith tracing | Observe every LLM call, latency, token count in a dashboard |
| PubMed source | Add biomedical literature for healthcare queries |
| Caching | Cache embeddings and search results to avoid redundant API calls |
