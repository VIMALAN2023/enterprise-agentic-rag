"""The agentic RAG loop, built as a LangGraph state machine.

    analyze -> retrieve -> rerank --(relevant passages)--> generate -> validate -> END
                  ^          |
                  |          +--(nothing relevant, attempts left)--> rewrite --+
                  |          |                                                 |
                  +----------|-------------------------------------------------+
                             +--(nothing relevant, no attempts left)--> no_answer -> END

Design choices:
- The reranker's score doubles as a confidence signal. If no passage clears the bar, the agent
  retries with a reworded query before giving up, instead of answering from weak context.
- The generator must cite passage ids, and `validate` checks every cited id was actually
  provided. An answer with no valid citation is turned into a refusal, so the assistant never
  returns an unsupported claim.
"""

from __future__ import annotations

import operator
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from rag import prompts
from rag.config import Settings
from rag.llm import LLM
from rag.retrieval import Hit, HybridIndex

_CITATION = re.compile(r"\[(S\d+)\]")


@dataclass
class Citation:
    id: str
    source: str
    section: str
    snippet: str


class AgentState(TypedDict, total=False):
    question: str
    language: str
    search_query: str
    no_answer_message: str
    attempts: int
    hits: list[Hit]
    context: list[Hit]
    confidence: float
    draft: prompts.GroundedAnswer
    answer: str
    citations: list[Citation]
    status: str  # "answered" | "no_answer"
    trace: Annotated[list[dict[str, Any]], operator.add]


def _timed(step: str, fn: Callable[[AgentState], dict]) -> Callable[[AgentState], dict]:
    """Wrap a node so every step records its duration and a short summary in the trace."""

    def node(state: AgentState) -> dict:
        start = time.perf_counter()
        update = fn(state)
        info = update.pop("_trace", {})
        ms = round((time.perf_counter() - start) * 1000)
        return {**update, "trace": [{"step": step, "ms": ms, **info}]}

    return node


class RAGAgent:
    def __init__(self, llm: LLM, index: HybridIndex, settings: Settings):
        self.llm = llm
        self.index = index
        self.settings = settings
        self.graph = self._build()

    # ---- nodes ----
    def analyze(self, state: AgentState) -> dict:
        result = self.llm.generate_json(
            prompts.ANALYZE.format(question=state["question"]),
            prompts.QueryAnalysis,
            system=prompts.SYSTEM,
        )
        return {
            "language": result.language.lower(),
            "search_query": result.search_query,
            "no_answer_message": result.no_answer_message,
            "attempts": 1,
            "_trace": {"language": result.language, "query": result.search_query},
        }

    def retrieve(self, state: AgentState) -> dict:
        hits = self.index.search(
            state["search_query"], limit=self.settings.retrieve_k, rrf_k=self.settings.rrf_k
        )
        return {"hits": hits, "_trace": {"candidates": len(hits)}}

    def rerank(self, state: AgentState) -> dict:
        hits = state["hits"]
        if not hits:
            return {"context": [], "confidence": 0.0, "_trace": {"kept": 0}}

        ids = [f"P{i}" for i in range(len(hits))]
        passages = prompts.format_passages(
            [(pid, _header(h), h.chunk.text) for pid, h in zip(ids, hits, strict=True)]
        )
        result = self.llm.generate_json(
            prompts.RERANK.format(question=state["question"], passages=passages),
            prompts.Rerank,
        )
        relevance = {s.id: max(0, min(10, s.relevance)) / 10 for s in result.scores}
        scored = [
            Hit(chunk=h.chunk, score=relevance.get(pid, 0.0))
            for pid, h in zip(ids, hits, strict=True)
        ]
        scored.sort(key=lambda h: h.score, reverse=True)
        kept = [h for h in scored if h.score >= self.settings.min_relevance]
        kept = kept[: self.settings.context_k]
        confidence = scored[0].score if scored else 0.0
        return {
            "context": kept,
            "confidence": confidence,
            "_trace": {"kept": len(kept), "top_relevance": confidence},
        }

    def rewrite(self, state: AgentState) -> dict:
        result = self.llm.generate_json(
            prompts.REWRITE.format(
                question=state["question"], previous_query=state["search_query"]
            ),
            prompts.QueryRewrite,
        )
        return {
            "search_query": result.search_query,
            "attempts": state["attempts"] + 1,
            "_trace": {"query": result.search_query},
        }

    def generate(self, state: AgentState) -> dict:
        passages = prompts.format_passages(
            [(f"S{i + 1}", _header(h), h.chunk.text) for i, h in enumerate(state["context"])]
        )
        draft = self.llm.generate_json(
            prompts.GENERATE.format(
                question=state["question"], language=state["language"], passages=passages
            ),
            prompts.GroundedAnswer,
            system=prompts.SYSTEM,
        )
        return {"draft": draft, "_trace": {"answerable": draft.answerable}}

    def validate(self, state: AgentState) -> dict:
        draft, context = state["draft"], state["context"]
        provided = {f"S{i + 1}": h for i, h in enumerate(context)}
        cited = [c for c in dict.fromkeys(_CITATION.findall(draft.answer)) if c in provided]

        if not draft.answerable or not draft.answer.strip() or not cited:
            reason = "model said unanswerable" if not draft.answerable else "no valid citation"
            return {
                "status": "no_answer",
                "answer": state["no_answer_message"],
                "citations": [],
                "_trace": {"result": "refused", "reason": reason},
            }

        # Drop any marker that points at a passage the model was never given.
        answer = _CITATION.sub(lambda m: m.group(0) if m.group(1) in provided else "", draft.answer)
        citations = [
            Citation(
                id=cid,
                source=provided[cid].chunk.source,
                section=provided[cid].chunk.section,
                snippet=provided[cid].chunk.text[:300],
            )
            for cid in cited
        ]
        return {
            "status": "answered",
            "answer": answer.strip(),
            "citations": citations,
            "_trace": {"result": "answered", "citations": cited},
        }

    def no_answer(self, state: AgentState) -> dict:
        return {
            "status": "no_answer",
            "answer": state["no_answer_message"],
            "citations": [],
            "_trace": {"reason": "no relevant passages after retries"},
        }

    # ---- routing ----
    def after_rerank(self, state: AgentState) -> str:
        if state["context"]:
            return "generate"
        if state["attempts"] < self.settings.max_retrieval_attempts:
            return "rewrite"
        return "no_answer"

    def _build(self):
        g = StateGraph(AgentState)
        for name in ("analyze", "retrieve", "rerank", "rewrite", "generate", "validate"):
            g.add_node(name, _timed(name, getattr(self, name)))
        g.add_node("no_answer", _timed("no_answer", self.no_answer))

        g.add_edge(START, "analyze")
        g.add_edge("analyze", "retrieve")
        g.add_edge("retrieve", "rerank")
        g.add_conditional_edges("rerank", self.after_rerank, ["generate", "rewrite", "no_answer"])
        g.add_edge("rewrite", "retrieve")
        g.add_edge("generate", "validate")
        g.add_edge("validate", END)
        g.add_edge("no_answer", END)
        return g.compile()

    # ---- public API ----
    def ask(self, question: str) -> dict[str, Any]:
        start = time.perf_counter()
        state = self.graph.invoke({"question": question, "trace": []})
        return {
            "question": question,
            "answer": state["answer"],
            "status": state["status"],
            "language": state.get("language", ""),
            "confidence": round(state.get("confidence", 0.0), 2),
            "citations": [asdict(c) for c in state.get("citations", [])],
            "retrieved_sources": [h.chunk.source for h in state.get("hits", [])],
            "context_sources": [h.chunk.source for h in state.get("context", [])],
            "retrieval_attempts": state.get("attempts", 1),
            "latency_ms": round((time.perf_counter() - start) * 1000),
            "trace": state["trace"],
        }


def _header(hit: Hit) -> str:
    c = hit.chunk
    return f"{c.title} > {c.section}" if c.section else c.title
