"""Runtime settings, read from environment variables or a local .env file."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    google_api_key: str = ""

    # Models
    # Tried in order: if one model is overloaded, the next one takes the request.
    # Override with e.g. CHAT_MODELS='["gemini-3.5-flash"]' in .env.
    # Flash-Lite models come first: on the free tier, full Flash models allow only ~20 requests/day.
    chat_models: list[str] = [
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-flash-lite-latest",
        "gemini-3.5-flash",
    ]
    request_timeout_s: int = 60
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = 768

    # Storage
    docs_dir: Path = Path("data/docs")
    index_dir: Path = Path("data/index")
    qdrant_url: str = ""  # empty = embedded Qdrant on disk; set to use a Qdrant server
    collection: str = "enterprise_docs"

    # Chunking
    chunk_size: int = 900  # characters
    chunk_overlap: int = 150

    # Retrieval
    retrieve_k: int = 12  # candidates after hybrid fusion
    context_k: int = 5  # passages passed to the generator after reranking
    rrf_k: int = 60  # reciprocal-rank-fusion constant

    # Agent behaviour
    min_relevance: float = 0.6  # reranker score (0-1) a passage needs to be used
    max_retrieval_attempts: int = 2  # first try + query-rewrite fallbacks


@lru_cache
def get_settings() -> Settings:
    return Settings()
