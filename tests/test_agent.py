import re

import pytest

from rag import prompts
from rag.agent import RAGAgent
from tests.fakes import FakeLLM

_PASSAGE = re.compile(r"\[(P\d+)\] \(.*?\)\n(.*?)(?=\n\n\[P\d+\] |\Z)", re.S)


def analysis(prompt: str) -> prompts.QueryAnalysis:
    question = prompt.rsplit("Question: ", 1)[1].strip()
    return prompts.QueryAnalysis(
        language="en", search_query=question, no_answer_message="Not in the documents."
    )


def rerank_by_keyword(keyword: str):
    """Score a passage 9/10 if it contains `keyword`, else 1/10."""

    def handler(prompt: str) -> prompts.Rerank:
        return prompts.Rerank(
            scores=[
                prompts.PassageScore(id=pid, relevance=9 if keyword in text else 1)
                for pid, text in _PASSAGE.findall(prompt)
            ]
        )

    return handler


def answer(text: str, answerable: bool = True):
    return lambda prompt: prompts.GroundedAnswer(
        answerable=answerable, answer=text, citations=re.findall(r"S\d+", text)
    )


def make_agent(index, settings, overrides=None) -> tuple[RAGAgent, FakeLLM]:
    handlers = {
        prompts.QueryAnalysis: analysis,
        prompts.Rerank: rerank_by_keyword("GBP 220"),
        prompts.GroundedAnswer: answer("The London cap is GBP 220 per night [S1]."),
        prompts.QueryRewrite: lambda p: prompts.QueryRewrite(search_query="hotel nightly rate"),
    }
    handlers.update(overrides or {})
    llm = FakeLLM(handlers)
    return RAGAgent(llm, index, settings), llm


def test_answers_with_citations_from_the_right_document(index, settings):
    agent, llm = make_agent(index, settings)
    result = agent.ask("What is the hotel limit per night in London?")

    assert result["status"] == "answered"
    assert "[S1]" in result["answer"]
    assert result["citations"][0]["source"] == "travel-expense-policy.md"
    assert result["confidence"] == pytest.approx(0.9)
    assert [s["step"] for s in result["trace"]] == [
        "analyze",
        "retrieve",
        "rerank",
        "generate",
        "validate",
    ]
    assert llm.count(prompts.QueryRewrite) == 0


def test_rewrites_the_query_when_first_retrieval_is_weak(index, settings):
    calls = {"n": 0}
    strict = rerank_by_keyword("GBP 220")

    def weak_then_good(prompt):
        calls["n"] += 1
        return rerank_by_keyword("no-such-text")(prompt) if calls["n"] == 1 else strict(prompt)

    agent, llm = make_agent(index, settings, {prompts.Rerank: weak_then_good})
    result = agent.ask("Where can I sleep in London?")

    assert result["status"] == "answered"
    assert result["retrieval_attempts"] == 2
    assert llm.count(prompts.QueryRewrite) == 1
    assert [s["step"] for s in result["trace"]].count("retrieve") == 2


def test_refuses_when_nothing_relevant_is_found(index, settings):
    agent, llm = make_agent(index, settings, {prompts.Rerank: rerank_by_keyword("CEO salary")})
    result = agent.ask("What is the CEO's salary?")

    assert result["status"] == "no_answer"
    assert result["answer"] == "Not in the documents."
    assert result["citations"] == []
    assert llm.count(prompts.GroundedAnswer) == 0  # never asked to answer from weak context
    assert result["retrieval_attempts"] == settings.max_retrieval_attempts


def test_refuses_an_answer_whose_only_citation_was_never_provided(index, settings):
    agent, _ = make_agent(index, settings, {prompts.GroundedAnswer: answer("It is GBP 999 [S9].")})
    result = agent.ask("What is the hotel limit per night in London?")
    assert result["status"] == "no_answer"
    assert result["trace"][-1]["reason"] == "no valid citation"


def test_respects_the_model_saying_unanswerable(index, settings):
    agent, _ = make_agent(index, settings, {prompts.GroundedAnswer: answer("", answerable=False)})
    assert agent.ask("What is the hotel limit per night in London?")["status"] == "no_answer"


def test_strips_invalid_citation_markers_but_keeps_valid_ones(index, settings):
    agent, _ = make_agent(
        index, settings, {prompts.GroundedAnswer: answer("GBP 220 [S1]. Also free spa [S7].")}
    )
    result = agent.ask("What is the hotel limit per night in London?")
    assert result["status"] == "answered"
    assert "[S7]" not in result["answer"]
    assert [c["id"] for c in result["citations"]] == ["S1"]


def follow_up_analysis(prompt: str) -> prompts.QueryAnalysis:
    """Rewrites "And in Paris?" using the conversation, like the real model is asked to."""
    question = prompt.rsplit("Question: ", 1)[1].strip()
    standalone = question
    if "Conversation so far" in prompt and question == "And in Paris?":
        standalone = "What is the hotel limit per night in Paris?"
    return prompts.QueryAnalysis(
        language="en",
        standalone_question=standalone,
        search_query=standalone,
        no_answer_message="Not in the documents.",
    )


def test_follow_up_is_rewritten_with_the_conversation(index, settings):
    agent, llm = make_agent(index, settings, {prompts.QueryAnalysis: follow_up_analysis})
    first = agent.ask("What is the hotel limit per night in London?")
    assert first["standalone_question"] == first["question"]
    assert "Conversation so far" not in llm.calls[0][1], "a new conversation has no history"

    second = agent.ask("And in Paris?", thread_id=first["thread_id"])
    assert second["thread_id"] == first["thread_id"]
    assert second["standalone_question"] == "What is the hotel limit per night in Paris?"
    analyze_prompt = [p for name, p in llm.calls if name == "QueryAnalysis"][-1]
    assert "Q: What is the hotel limit per night in London?" in analyze_prompt
    assert "GBP 220" in analyze_prompt, "the previous answer is part of the context"
    # Later steps work on the standalone question, not on "And in Paris?".
    generate_prompt = [p for name, p in llm.calls if name == "GroundedAnswer"][-1]
    assert "Question: What is the hotel limit per night in Paris?" in generate_prompt


def test_conversations_are_kept_apart(index, settings):
    agent, llm = make_agent(index, settings, {prompts.QueryAnalysis: follow_up_analysis})
    agent.ask("What is the hotel limit per night in London?")
    other = agent.ask("And in Paris?")  # no thread_id: a new conversation
    assert other["standalone_question"] == "And in Paris?"
    assert "Conversation so far" not in [p for n, p in llm.calls if n == "QueryAnalysis"][-1]


def test_history_keeps_only_the_last_turns(index, settings):
    from rag.agent import MAX_HISTORY_TURNS

    agent, llm = make_agent(index, settings)
    thread = agent.ask("Question number 0 about hotels?")["thread_id"]
    for i in range(1, MAX_HISTORY_TURNS + 2):
        agent.ask(f"Question number {i} about hotels?", thread_id=thread)
    last_prompt = [p for n, p in llm.calls if n == "QueryAnalysis"][-1]
    assert last_prompt.count("\nQ: ") == MAX_HISTORY_TURNS
    assert "Question number 0 " not in last_prompt
