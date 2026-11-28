"""Offline evaluation: run the agent over a labelled question set and score it.

    uv run rag-eval                 # full run, writes results/eval_report.md
    uv run rag-eval --limit 5       # quick smoke run

Metrics
- retrieval_recall: share of answerable questions where an expected document is among the
  hybrid-search candidates (before reranking).
- context_precision: share of passages passed to the generator that come from an expected
  document.
- answer_accuracy: share of answerable questions answered correctly, judged by an LLM against
  a reference answer (works across languages, unlike string matching).
- citation_accuracy: share of answered questions whose citations all point to expected documents.
- false_refusal_rate: share of answerable questions the agent refused.
- refusal_accuracy: share of out-of-scope questions the agent correctly refused.
- latency p50 / p95 per question.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from datetime import date
from pathlib import Path

from pydantic import BaseModel, Field

from rag.config import get_settings
from rag.factory import build_agent
from rag.llm import LLM

DATASET = Path(__file__).with_name("dataset.jsonl")
RESULTS = Path("results")


class Verdict(BaseModel):
    correct: bool = Field(description="True if the answer states the key facts of the reference")
    reason: str


JUDGE = """You grade an internal assistant's answer against a reference answer.
The answer may be in any language. Mark it correct if it contains the key facts of the reference
(numbers, limits, approvers) without contradicting it. Extra correct detail is fine.

Question: {question}
Reference: {reference}
Answer: {answer}"""


def load_dataset(path: Path = DATASET) -> list[dict]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def judge(llm: LLM, item: dict, answer: str) -> Verdict:
    prompt = JUDGE.format(question=item["question"], reference=item["reference"], answer=answer)
    return llm.generate_json(prompt, Verdict)


def _share(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def score(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["expected_sources"]]
    out_of_scope = [r for r in rows if not r["expected_sources"]]
    answered = [r for r in answerable if r["status"] == "answered"]
    context = [s in r["expected_sources"] for r in answerable for s in r["context_sources"]]
    latencies = sorted(r["latency_ms"] for r in rows)
    p95_index = max(0, round(0.95 * len(latencies)) - 1)
    return {
        "questions": len(rows),
        "retrieval_recall": _share(
            [any(s in r["expected_sources"] for s in r["retrieved_sources"]) for r in answerable]
        ),
        "context_precision": _share(context),
        "answer_accuracy": _share([r.get("correct", False) for r in answerable]),
        "citation_accuracy": _share(
            [
                bool(r["cited_sources"])
                and all(s in r["expected_sources"] for s in r["cited_sources"])
                for r in answered
            ]
        ),
        "false_refusal_rate": _share([r["status"] == "no_answer" for r in answerable]),
        "refusal_accuracy": _share([r["status"] == "no_answer" for r in out_of_scope]),
        "latency_p50_ms": round(statistics.median(latencies)) if latencies else None,
        "latency_p95_ms": latencies[p95_index] if latencies else None,
    }


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.0f}%"


def write_report(metrics: dict, rows: list[dict], models: list[str]) -> Path:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "eval_results.json").write_text(
        json.dumps({"metrics": metrics, "rows": rows}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    lines = [
        "# Evaluation report",
        "",
        f"Run on {date.today().isoformat()} · {metrics['questions']} questions · "
        f"models: {', '.join(models)}",
        "",
        "| Metric | Score |",
        "|---|---|",
        f"| Retrieval recall | {_pct(metrics['retrieval_recall'])} |",
        f"| Context precision | {_pct(metrics['context_precision'])} |",
        f"| Answer accuracy (LLM judge) | {_pct(metrics['answer_accuracy'])} |",
        f"| Citation accuracy | {_pct(metrics['citation_accuracy'])} |",
        f"| False refusal rate | {_pct(metrics['false_refusal_rate'])} |",
        f"| Out-of-scope refusal accuracy | {_pct(metrics['refusal_accuracy'])} |",
        f"| Latency p50 / p95 | {metrics['latency_p50_ms']} ms / {metrics['latency_p95_ms']} ms |",
        "",
        "## Per question",
        "",
        "| ID | Status | Correct | Cited | Attempts | Latency |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        correct = "–" if not r["expected_sources"] else ("✅" if r.get("correct") else "❌")
        if not r["expected_sources"]:
            correct = "✅ refused" if r["status"] == "no_answer" else "❌ answered"
        cited = ", ".join(sorted(set(r["cited_sources"]))) or "–"
        lines.append(
            f"| {r['id']} | {r['status']} | {correct} | {cited} | "
            f"{r['retrieval_attempts']} | {r['latency_ms']} ms |"
        )
    path = RESULTS / "eval_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def evaluate_one(agent, item: dict) -> dict:
    result = agent.ask(item["question"])
    row = {
        "id": item["id"],
        "question": item["question"],
        "expected_sources": item["expected_sources"],
        "status": result["status"],
        "answer": result["answer"],
        "cited_sources": [c["source"] for c in result["citations"]],
        "retrieved_sources": result["retrieved_sources"],
        "context_sources": result["context_sources"],
        "retrieval_attempts": result["retrieval_attempts"],
        "latency_ms": result["latency_ms"],
    }
    if item["expected_sources"] and result["status"] == "answered":
        verdict = judge(agent.llm, item, result["answer"])
        row["correct"], row["judge_reason"] = verdict.correct, verdict.reason
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG agent")
    parser.add_argument("--limit", type=int, help="only run the first N questions")
    parser.add_argument("--fresh", action="store_true", help="ignore saved progress")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    settings = get_settings()
    agent = build_agent(settings)
    dataset = load_dataset()[: args.limit]
    started = time.perf_counter()

    # Progress is saved after every question, so a provider outage mid-run loses nothing:
    # re-running picks up where it stopped. Failed questions are retried on the next run.
    RESULTS.mkdir(exist_ok=True)
    progress = RESULTS / "eval_progress.jsonl"
    if args.fresh:
        progress.unlink(missing_ok=True)
    done: dict[str, dict] = {}
    if progress.exists():
        for line in progress.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done[row["id"]] = row

    failed: list[str] = []
    for n, item in enumerate(dataset, start=1):
        if item["id"] in done:
            continue
        try:
            row = evaluate_one(agent, item)
        except Exception as exc:
            failed.append(item["id"])
            print(f"[{n}/{len(dataset)}] {item['id']:<10} ERROR {str(exc)[:100]}", flush=True)
            continue
        done[item["id"]] = row
        with progress.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(
            f"[{n}/{len(dataset)}] {item['id']:<10} {row['status']:<9} "
            f"correct={row.get('correct', '-')} {row['latency_ms']} ms",
            flush=True,
        )

    rows = [done[i["id"]] for i in dataset if i["id"] in done]
    metrics = score(rows)
    path = write_report(metrics, rows, settings.chat_models)
    print(json.dumps(metrics, indent=1))
    print(f"Report: {path}  ({time.perf_counter() - started:.0f}s)")
    if failed:
        print(f"{len(failed)} questions failed ({', '.join(failed)}); run again to retry them.")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
