"""Hybrid retrieval: dense vectors (Qdrant) + BM25 keywords, merged with reciprocal-rank fusion.

Dense search catches paraphrases and cross-language matches ("congÃ©" -> "leave"); BM25 catches
exact terms that embeddings blur, such as policy codes, product names and numbers. RRF merges
the two ranked lists without having to calibrate their very different score scales.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from rag.documents import Chunk
from rag.llm import Embedder

_TOKEN = re.compile(r"\w+", re.UNICODE)
_CHUNKS_FILE = "chunks.json"


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


@dataclass
class Hit:
    chunk: Chunk
    score: float  # fused (RRF) score, later replaced by the reranker's 0-1 relevance


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    """Fuse several ranked lists of ids: score(d) = sum over lists of 1 / (k + rank(d))."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class HybridIndex:
    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder):
        self._client = client
        self._collection = collection
        self._embedder = embedder
        self._chunks: dict[str, Chunk] = {}
        self._bm25: BM25Okapi | None = None
        self._bm25_ids: list[str] = []

    # ---- building ----
    def build(self, chunks: list[Chunk]) -> None:
        if self._client.collection_exists(self._collection):
            self._client.delete_collection(self._collection)
        self._client.create_collection(
            self._collection,
            vectors_config=models.VectorParams(
                size=self._embedder.dim, distance=models.Distance.COSINE
            ),
        )
        vectors = self._embedder.embed([c.search_text for c in chunks], task="document")
        self._client.upsert(
            self._collection,
            points=[
                models.PointStruct(id=_point_id(c.id), vector=v, payload=c.to_dict())
                for c, v in zip(chunks, vectors, strict=True)
            ],
        )
        self._set_chunks(chunks)

    def _set_chunks(self, chunks: list[Chunk]) -> None:
        self._chunks = {c.id: c for c in chunks}
        self._bm25_ids = [c.id for c in chunks]
        self._bm25 = BM25Okapi([tokenize(c.search_text) for c in chunks])

    def save_chunks(self, index_dir: Path) -> None:
        index_dir.mkdir(parents=True, exist_ok=True)
        data = [c.to_dict() for c in self._chunks.values()]
        (index_dir / _CHUNKS_FILE).write_text(
            json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8"
        )

    def load_chunks(self, index_dir: Path) -> None:
        path = index_dir / _CHUNKS_FILE
        if not path.exists():
            raise FileNotFoundError(f"No index at {index_dir}. Run `uv run rag-ingest` first.")
        self._set_chunks([Chunk(**d) for d in json.loads(path.read_text(encoding="utf-8"))])

    @property
    def size(self) -> int:
        return len(self._chunks)

    # ---- searching ----
    def dense_search(self, query: str, limit: int) -> list[str]:
        vector = self._embedder.embed([query], task="query")[0]
        result = self._client.query_points(self._collection, query=vector, limit=limit)
        return [p.payload["id"] for p in result.points]

    def keyword_search(self, query: str, limit: int) -> list[str]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self._bm25_ids[i] for i in ranked[:limit] if scores[i] > 0]

    def search(self, query: str, limit: int, rrf_k: int = 60) -> list[Hit]:
        pool = limit * 2  # over-fetch from each retriever so fusion has something to merge
        dense = self.dense_search(query, pool)
        keyword = self.keyword_search(query, pool)
        fused = reciprocal_rank_fusion([dense, keyword], k=rrf_k)

        # Plain RRF favours chunks that appear in *both* lists, so a retriever's best hit can be
        # pushed out of the candidates when the other retriever can't see it at all - e.g. a
        # German document for an English query, which BM25 never matches. Reserve slots for each
        # retriever's top hits, then fill the rest by fused score. The reranker decides the final
        # order, so what matters here is that strong candidates make the shortlist.
        quota = max(1, limit // 3)
        selected = dict.fromkeys(dense[:quota] + keyword[:quota])
        for cid in sorted(fused, key=fused.get, reverse=True):
            if len(selected) >= limit:
                break
            selected.setdefault(cid)
        ranked = sorted(selected, key=fused.get, reverse=True)
        return [Hit(chunk=self._chunks[cid], score=fused[cid]) for cid in ranked]
