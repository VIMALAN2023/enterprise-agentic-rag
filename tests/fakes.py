"""Deterministic offline stand-ins for the model provider, so tests need no API key."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable

from pydantic import BaseModel

from rag.retrieval import tokenize


class FakeEmbedder:
    """Hashed bag-of-words vectors: texts sharing words end up close together."""

    dim = 64

    def embed(self, texts: list[str], task: str) -> list[list[float]]:
        vectors = []
        for text in texts:
            vec = [0.0] * self.dim
            for token in tokenize(text):
                vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            vectors.append([v / norm for v in vec])
        return vectors


class FakeLLM:
    """Routes each call to a handler by output schema and records every prompt it saw."""

    def __init__(self, handlers: dict[type[BaseModel], Callable[[str], BaseModel]]):
        self.handlers = handlers
        self.calls: list[tuple[str, str]] = []

    def generate_json(self, prompt, schema, system=None):
        self.calls.append((schema.__name__, prompt))
        return self.handlers[schema](prompt)

    def count(self, schema: type[BaseModel]) -> int:
        return sum(1 for name, _ in self.calls if name == schema.__name__)
