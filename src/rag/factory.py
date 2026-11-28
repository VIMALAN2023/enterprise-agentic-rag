"""Wiring: build the real Gemini + Qdrant components from settings."""

from __future__ import annotations

from qdrant_client import QdrantClient

from rag.agent import RAGAgent
from rag.config import Settings
from rag.llm import GeminiEmbedder, GeminiLLM
from rag.retrieval import HybridIndex


def _require_key(settings: Settings) -> None:
    if not settings.google_api_key:
        raise RuntimeError("GOOGLE_API_KEY is not set. Copy .env.example to .env and add it.")


def build_index(settings: Settings) -> HybridIndex:
    _require_key(settings)
    embedder = GeminiEmbedder(
        settings.google_api_key,
        settings.embedding_model,
        settings.embedding_dim,
        settings.request_timeout_s,
    )
    if settings.qdrant_url:
        client = QdrantClient(url=settings.qdrant_url)
    else:
        client = QdrantClient(path=str(settings.index_dir / "qdrant"))
    return HybridIndex(client, settings.collection, embedder)


def build_agent(settings: Settings) -> RAGAgent:
    index = build_index(settings)
    index.load_chunks(settings.index_dir)
    llm = GeminiLLM(settings.google_api_key, settings.chat_models, settings.request_timeout_s)
    return RAGAgent(llm, index, settings)
