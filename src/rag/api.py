"""FastAPI service.

uv run uvicorn rag.api:app --reload
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from rag.agent import RAGAgent
from rag.config import get_settings
from rag.factory import build_agent

log = logging.getLogger("rag.api")
_STATIC = Path(__file__).parent / "static"


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    thread_id: str | None = Field(
        default=None,
        max_length=64,
        description="Leave out to start a conversation; send the one from a reply to follow up",
    )


class CitationOut(BaseModel):
    id: str
    source: str
    section: str
    snippet: str


class AskResponse(BaseModel):
    thread_id: str
    question: str
    standalone_question: str
    answer: str
    status: str
    language: str
    confidence: float
    citations: list[CitationOut]
    context_sources: list[str]
    retrieval_attempts: int
    latency_ms: int
    trace: list[dict]


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if getattr(app.state, "agent", None) is None:  # tests inject a fake agent instead
        app.state.agent = build_agent(get_settings())
    yield


app = FastAPI(title="Enterprise Agentic RAG", version="0.1.0", lifespan=lifespan)


def get_agent(request: Request) -> RAGAgent:
    return request.app.state.agent


AgentDep = Annotated[RAGAgent, Depends(get_agent)]


@app.get("/health")
def health(agent: AgentDep) -> dict:
    return {"status": "ok", "indexed_chunks": agent.index.size}


@app.post("/ask", response_model=AskResponse)
async def ask(body: AskRequest, agent: AgentDep) -> dict:
    try:
        # The agent makes blocking network calls; keep the event loop free.
        result = await run_in_threadpool(agent.ask, body.question, body.thread_id)
    except Exception as exc:
        log.exception("ask failed")
        raise HTTPException(status_code=502, detail=f"Model provider error: {exc}") from exc
    log.info(
        "ask status=%s lang=%s attempts=%s latency_ms=%s",
        result["status"],
        result["language"],
        result["retrieval_attempts"],
        result["latency_ms"],
    )
    return result


@app.get("/", include_in_schema=False)
def ui() -> FileResponse:
    return FileResponse(_STATIC / "index.html")
