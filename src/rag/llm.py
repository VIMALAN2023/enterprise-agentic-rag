"""Thin, swappable interfaces over the model provider.

Everything else in the project depends on the `LLM` and `Embedder` protocols, never on the
Gemini SDK directly. That keeps the agent testable offline (see tests/fakes.py) and makes
switching provider a one-file change.
"""

from __future__ import annotations

import logging
import math
import time
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
EmbedTask = Literal["document", "query"]


class LLM(Protocol):
    def generate_json(self, prompt: str, schema: type[T], system: str | None = None) -> T: ...


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str], task: EmbedTask) -> list[list[float]]: ...


_TRANSIENT = (429, 500, 502, 503, 504)


def _status(exc: Exception) -> int | None:
    return getattr(exc, "code", None) or getattr(exc, "status_code", None)


def _with_retry(fn, *, attempts: int = 5, base_delay: float = 2.0):
    """Retry on rate limits and transient server errors with exponential backoff."""
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # the SDK raises several error types; inspect the status
            code = _status(exc)
            if code not in _TRANSIENT or attempt == attempts:
                raise
            delay = base_delay * 2 ** (attempt - 1)
            log.warning("Model call failed with %s, retrying in %.0fs", code, delay)
            time.sleep(delay)


def _client(api_key: str, timeout_s: int):
    """Gemini client with a hard timeout and the SDK's own retries switched off.

    Retries are handled here (with model fallback), so the SDK's built-in retry loop would only
    stack extra waiting on top of ours.
    """
    from google import genai
    from google.genai import types

    return genai.Client(
        api_key=api_key,
        http_options=types.HttpOptions(
            api_version="v1beta",
            timeout=timeout_s * 1000,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class GeminiLLM:
    """Gemini chat model with a fallback chain.

    If the primary model stays overloaded after a couple of retries, the call moves on to the
    next model instead of failing the user's request.
    """

    def __init__(self, api_key: str, models: list[str], timeout_s: int = 60):
        if not models:
            raise ValueError("at least one model is required")
        self._client = _client(api_key, timeout_s)
        self._models = models

    def generate_json(self, prompt: str, schema: type[T], system: str | None = None) -> T:
        from google.genai import types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=schema,
        )
        for i, model in enumerate(self._models):
            try:
                response = _with_retry(
                    lambda model=model: self._client.models.generate_content(
                        model=model, contents=prompt, config=config
                    ),
                    attempts=2,
                )
                return schema.model_validate_json(response.text)
            except Exception as exc:
                is_last = i == len(self._models) - 1
                if _status(exc) not in _TRANSIENT or is_last:
                    raise
                log.warning(
                    "%s unavailable (%s); falling back to %s",
                    model,
                    _status(exc),
                    self._models[i + 1],
                )
        raise AssertionError("unreachable")


class GeminiEmbedder:
    _BATCH = 100  # API limit per request

    def __init__(self, api_key: str, model: str, dim: int, timeout_s: int = 60):
        self._client = _client(api_key, timeout_s)
        self._model = model
        self.dim = dim

    def embed(self, texts: list[str], task: EmbedTask) -> list[list[float]]:
        from google.genai import types

        task_type = "RETRIEVAL_DOCUMENT" if task == "document" else "RETRIEVAL_QUERY"
        config = types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim)
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._BATCH):
            batch = texts[start : start + self._BATCH]
            response = _with_retry(
                lambda batch=batch: self._client.models.embed_content(
                    model=self._model, contents=batch, config=config
                )
            )
            # Truncated Gemini embeddings are not unit-length; normalise for cosine search.
            vectors.extend(_normalize(list(e.values)) for e in response.embeddings)
        return vectors
