# Enterprise Agentic RAG

[![CI](https://github.com/VIMALAN2023/enterprise-agentic-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/VIMALAN2023/enterprise-agentic-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![Qdrant](https://img.shields.io/badge/Qdrant-vector%20search-DC244C)
![License](https://img.shields.io/badge/license-MIT-green)

A multilingual assistant that answers employee questions from company policy documents. **Every answer cites its sources, and when the documents don't contain the answer, it says so** instead of guessing.

It's built as a LangGraph agent: it rewrites the question for search, runs hybrid keyword + vector search, reranks the results, retries with a different query when nothing relevant comes back, and checks every citation before returning an answer.

> The documents describe **Northwind Robotics, a fictional company**: HR, travel, procurement, IT security and remote-work policies, plus one policy written in German.

<!-- Add a screenshot or GIF of the UI here: docs/demo.gif -->

## What it does

```text
Q: Combien de jours de télétravail par semaine ?
A: Les employés occupant des postes de bureau peuvent travailler à distance jusqu'à
   3 jours par semaine [S1]. Ils sont tenus d'être présents au bureau au moins
   2 jours par semaine [S1].
   Sources: [S1] remote-work-policy.md › Hybrid working

Q: What is the maximum list price for an electric company car in Germany?
A: For pure electric company cars in Germany, the maximum gross list price is
   55,000 Euro [S1]. This is higher than the standard limit of 45,000 Euro [S1].
   Sources: [S1] dienstwagen-richtlinie.md › Fahrzeugauswahl   (German source, English answer)

Q: What is the CEO's salary?
A: I'm sorry, but the documents do not contain information regarding the CEO's
   salary; please contact HR for further assistance.        (2 retrieval attempts, refused)

Q: What is the hotel limit per night in London?
A: The maximum nightly rate for hotels in London, including taxes and excluding
   breakfast, is GBP 220 [S1].
Q: And in Paris?
   understood as: "What is the hotel limit per night in Paris?"
A: Paris is not specifically listed in the hotel rate table, so it falls under the
   "Any other city" category, which has a maximum nightly rate of EUR 150 ... [S1]
Q: Who approves exceptions to that?
   understood as: "Who approves exceptions to the hotel limit in Paris?"
A: Stays above the hotel cap require approval from your department head before
   booking [S1].
```

## Results

Measured with the evaluation suite in [`src/rag/evaluation`](src/rag/evaluation): 25 labelled questions, including 5 non-English questions, 1 cross-language question and 4 questions the documents can't answer.

| Metric | Score | What it means |
|---|---|---|
| Retrieval recall | **100%** | The right document was in the search results for every answerable question |
| Context precision | **100%** | Every passage passed to the model came from the right document |
| Answer accuracy (LLM judge) | **100%** (21/21) | Answer contains the key facts of the reference answer |
| Citation accuracy | **100%** | Every citation pointed to the correct document |
| False refusal rate | **0%** | Never said "I don't know" when the answer was in the documents |
| Out-of-scope refusal | **100%** (4/4) | Always refused questions the documents can't answer |
| Latency p50 / p95 | **11.7 s / 24 s** | End to end, on the rate-limited free Gemini tier |

Model: `gemini-3.5-flash-lite` with Gemini embeddings. Scores can move by a few points between runs because neither the model nor the LLM judge is fully deterministic. Full per-question results: [`results/eval_report.md`](results/eval_report.md).

**A bug the evaluation caught.** One run dropped to 86%: both questions about the German car policy were refused. The cause was in fusion, not the model. Reciprocal-rank fusion rewards chunks found by *both* retrievers, and BM25 can never match an English query to a German document, so the policy's best chunk, ranked #1 by vector search, was pushed out of the 12-candidate shortlist. The fix reserves shortlist slots for each retriever's top hits (see `HybridIndex.search`), with a regression test that fails without it.

**Two answer-quality fixes, also found by evaluation.** Answers were correct but incomplete: "Who approves a purchase of 30,000 euros?" named the approvers and left out the 3 quotes the same table row requires. The generation prompt now asks for every condition the passages attach to the answer. Separately, English questions about the German car policy were sometimes answered in German, copied from the source; the prompt now names the target language in words and asks for a translation. Answer accuracy went from 90% to 100%.

## How it works

```mermaid
flowchart LR
    Q([Question]) --> A[analyze<br/><sub>detect language,<br/>resolve follow-ups,<br/>rewrite for search</sub>]
    A --> R[retrieve<br/><sub>BM25 + vectors,<br/>RRF fusion</sub>]
    R --> RR[rerank<br/><sub>LLM scores 0-10</sub>]
    RR -->|relevant passages| G[generate<br/><sub>answer with<br/>citations</sub>]
    RR -->|nothing relevant,<br/>attempts left| W[rewrite<br/><sub>different query</sub>]
    W --> R
    RR -->|nothing relevant,<br/>no attempts left| N([no answer])
    G --> V[validate<br/><sub>check every<br/>citation</sub>]
    V -->|valid| OK([answer + sources])
    V -->|no valid citation| N
```

| Step | What happens |
|---|---|
| **Ingest** | Markdown, text and PDF files are split on headings first, then into ~900-character windows with overlap. Each chunk keeps its heading path (e.g. *Travel Policy › Hotels*), which is embedded with the text. |
| **Analyze** | One LLM call detects the user's language, turns a follow-up ("and in Paris?") into a standalone question using the last 4 turns of the conversation, rewrites it as an English search query, and prepares a "not found" message in the user's language. Every later step works on the standalone question. |
| **Retrieve** | Dense search (Gemini embeddings in Qdrant) and BM25 keyword search run side by side. Each retriever's top hits are guaranteed a place in the 12-candidate shortlist, and the rest is filled by reciprocal-rank fusion. |
| **Rerank** | The LLM scores each of the 12 candidates from 0 to 10. Only passages scoring 6 or more are kept (top 5). The best score is the agent's confidence. |
| **Fallback** | If no passage clears the bar, the agent writes a different query and searches again, once by default. If that also fails, it refuses. |
| **Generate** | The answer is written in the user's language, using only the kept passages, with a `[S1]`-style citation after each sentence. |
| **Validate** | Citations pointing at passages the model was never given are removed. An answer left with no valid citation becomes a refusal. |

## Design decisions

- **Hybrid search instead of vectors only.** Embeddings handle paraphrases and other languages ("congé" finds "leave"), but blur exact terms like policy names, amounts and codes. BM25 catches those. Reciprocal-rank fusion merges the two lists without calibrating their very different score scales.
- **The reranker doubles as a confidence check.** Instead of a separate hallucination detector, the agent uses the reranker's best relevance score to decide between answering, retrying and refusing. That means no answer is ever generated from weak context.
- **Rewrite before refusing.** A failed first search is often a vocabulary mismatch ("where can I sleep" vs "hotel"). One reworded retry recovers those questions; out-of-scope questions still end in a refusal.
- **Citations are checked in code, not trusted.** The model must cite passage ids, and `validate` drops any id it wasn't given. "Cited but unsupported" can't reach the user.
- **Cross-lingual by design.** Questions are rewritten to English for search, documents in any language are found through multilingual embeddings, and the answer comes back in the user's language. The German car policy answers English questions and vice versa.
- **Provider behind an interface.** The agent only knows the `LLM` and `Embedder` protocols. Gemini lives in one file, with retries and a fallback chain across models, so an overloaded model doesn't fail the request. Tests use deterministic fakes and need no API key.

## Quick start

Add a free [Gemini API key](https://aistudio.google.com): `cp .env.example .env`, then set `GOOGLE_API_KEY`.

```bash
docker compose up --build
```

Open http://localhost:8000. The documents in `data/docs` are indexed on first start.

<details>
<summary><b>Run without Docker</b></summary>

<br>

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/). Qdrant runs embedded, on disk in `data/index`, so no server is needed.

```bash
uv sync
uv run rag-ingest             # chunk, embed and index data/docs
uv run uvicorn rag.api:app    # open http://localhost:8000
```

</details>

To use your own documents, put `.md`, `.txt` or `.pdf` files in `data/docs` and run `uv run rag-ingest` again. With Docker, rebuild and re-index: `docker compose build api && docker compose run --rm api rag-ingest`, then `docker compose up`.

## API

`POST /ask`

```json
{ "question": "Who approves a purchase of 30,000 euros?", "thread_id": null }
```

Leave `thread_id` out (or `null`) to start a conversation; send the one from the reply to ask a follow-up.

```json
{
  "thread_id": "3f9c2a...",
  "question": "Who approves a purchase of 30,000 euros?",
  "standalone_question": "Who approves a purchase of 30,000 euros?",
  "answer": "For a purchase of 30,000 euros ... approval is required from both the Department head and the Finance Director [S1]. Additionally, three quotes must be obtained [S1].",
  "status": "answered",
  "language": "en",
  "confidence": 1.0,
  "citations": [{ "id": "S1", "source": "procurement-policy.md", "section": "Approval thresholds", "snippet": "..." }],
  "retrieval_attempts": 1,
  "latency_ms": 4874,
  "trace": [{ "step": "analyze", "ms": 5752, "language": "en", "query": "..." }, "..."]
}
```

Every response includes a step-by-step `trace` (timings, rewritten queries, reranker scores, refusal reasons), so you can see why the agent answered or refused. `GET /health` reports the index size.

## Testing and evaluation

```bash
uv run pytest            # 28 offline tests: chunking, fusion, agent routing, citations, follow-ups, API, fallback
uv run rag-eval          # full evaluation against the live model, writes results/
uv run rag-eval --limit 5
```

The agent tests drive the real LangGraph graph with a fake LLM, covering the happy path, the query-rewrite fallback, refusal when nothing relevant is found, rejection of made-up citations, follow-ups rewritten from the conversation (and conversations kept apart), and model fallback when the provider is overloaded. CI runs lint, the tests and a Docker build on every push.

## Project structure

```text
src/rag/
  agent.py          LangGraph state machine: nodes, routing, citation validation, follow-up memory
  retrieval.py      Qdrant + BM25 hybrid index, reciprocal-rank fusion
  documents.py      loaders (md/txt/pdf) and heading-aware chunking
  prompts.py        prompts and structured-output schemas for each step
  llm.py            provider interfaces, Gemini client, retries, model fallback
  api.py            FastAPI service and web UI
  ingest.py         indexing CLI
  evaluation/       labelled dataset, metrics, LLM judge, report writer
data/docs/          the fictional company's policies
tests/              offline tests with fake LLM and embedder
```

## Limitations

- **Latency and quotas.** Each question makes 3–5 model calls. On the free Gemini tier that's about 5 s typically, with spikes when the API is overloaded, and full Flash models allow only ~20 requests a day, which is why the defaults use Flash-Lite. A paid tier, or moving reranking to a local cross-encoder, removes both limits.
- **The LLM reranker** costs one model call per question. A cross-encoder such as `bge-reranker` would be cheaper at scale; the step is isolated, so it can be swapped.
- **Conversation memory is in-process** (last 4 turns per conversation): it's lost on restart and not shared between server replicas. Redis or a LangGraph checkpointer on Postgres would fix both.
- **Access control** isn't modelled. A real deployment would filter retrieval by each user's document permissions.

## License

MIT
