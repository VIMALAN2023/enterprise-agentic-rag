"""The provider wrapper's fallback logic, with the Gemini client replaced by a stub."""

import pytest
from pydantic import BaseModel

from rag import llm as llm_module
from rag.llm import GeminiLLM


class Out(BaseModel):
    answer: str


class ApiError(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.code = code


class StubModels:
    def __init__(self, behaviour: dict[str, int | str]):
        self.behaviour = behaviour  # model -> error code to raise, or JSON text to return
        self.calls: list[str] = []

    def generate_content(self, *, model, contents, config):
        self.calls.append(model)
        result = self.behaviour[model]
        if isinstance(result, int):
            raise ApiError(result)
        return type("Response", (), {"text": result})()


def make_llm(monkeypatch, behaviour) -> tuple[GeminiLLM, StubModels]:
    monkeypatch.setattr(llm_module.time, "sleep", lambda s: None)
    llm = GeminiLLM.__new__(GeminiLLM)
    stub = StubModels(behaviour)
    llm._client = type("Client", (), {"models": stub})()
    llm._models = list(behaviour)
    return llm, stub


def test_falls_back_to_next_model_when_primary_is_overloaded(monkeypatch):
    llm, stub = make_llm(monkeypatch, {"primary": 503, "backup": '{"answer": "ok"}'})
    assert llm.generate_json("q", Out).answer == "ok"
    assert stub.calls == ["primary", "primary", "backup"]  # 2 tries, then move on


def test_does_not_fall_back_on_client_errors(monkeypatch):
    llm, stub = make_llm(monkeypatch, {"primary": 400, "backup": '{"answer": "ok"}'})
    with pytest.raises(ApiError):
        llm.generate_json("q", Out)
    assert stub.calls == ["primary"]


def test_raises_when_every_model_is_down(monkeypatch):
    llm, _ = make_llm(monkeypatch, {"primary": 503, "backup": 503})
    with pytest.raises(ApiError):
        llm.generate_json("q", Out)
