import pytest
from fastapi.testclient import TestClient

from rag.api import app
from tests.test_agent import make_agent


@pytest.fixture
def client(index, settings):
    agent, _ = make_agent(index, settings)
    app.state.agent = agent
    with TestClient(app) as c:
        yield c
    app.state.agent = None


def test_health_reports_index_size(client, index):
    assert client.get("/health").json() == {"status": "ok", "indexed_chunks": index.size}


def test_ask_returns_answer_citations_and_trace(client):
    res = client.post("/ask", json={"question": "What is the hotel limit per night in London?"})
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "answered"
    assert body["citations"][0]["source"] == "travel-expense-policy.md"
    assert body["trace"][0]["step"] == "analyze"


def test_ask_validates_input(client):
    assert client.post("/ask", json={"question": "hi"}).status_code == 422


def test_ui_is_served(client):
    res = client.get("/")
    assert res.status_code == 200
    assert "Enterprise Agentic RAG" in res.text


def test_follow_up_through_the_api(client):
    question = "What is the hotel limit per night in London?"
    first = client.post("/ask", json={"question": question}).json()
    assert first["thread_id"]
    follow_up = {"question": "And in Paris?", "thread_id": first["thread_id"]}
    second = client.post("/ask", json=follow_up)
    assert second.status_code == 200
    assert second.json()["thread_id"] == first["thread_id"]
