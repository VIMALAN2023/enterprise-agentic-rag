from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from rag.config import Settings
from rag.documents import load_corpus
from rag.retrieval import HybridIndex
from tests.fakes import FakeEmbedder

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


@pytest.fixture
def settings() -> Settings:
    return Settings(google_api_key="test", docs_dir=DOCS)


@pytest.fixture
def index(settings: Settings) -> HybridIndex:
    idx = HybridIndex(QdrantClient(":memory:"), "test", FakeEmbedder())
    idx.build(load_corpus(DOCS, settings.chunk_size, settings.chunk_overlap))
    return idx
