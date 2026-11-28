from rag.evaluation.run import load_dataset, score


def row(id_, expected, status, cited=(), context=(), retrieved=(), correct=None, ms=100):
    r = {
        "id": id_,
        "expected_sources": list(expected),
        "status": status,
        "cited_sources": list(cited),
        "context_sources": list(context),
        "retrieved_sources": list(retrieved),
        "retrieval_attempts": 1,
        "latency_ms": ms,
    }
    if correct is not None:
        r["correct"] = correct
    return r


def test_dataset_is_well_formed():
    items = load_dataset()
    assert len(items) >= 20
    assert len({i["id"] for i in items}) == len(items)
    assert any(not i["expected_sources"] for i in items), "needs out-of-scope questions"
    for i in items:
        assert i["question"] and (i["reference"] or not i["expected_sources"])


def test_score_computes_each_metric():
    rows = [
        row(
            "a",
            ["x.md"],
            "answered",
            cited=["x.md"],
            context=["x.md", "y.md"],
            retrieved=["x.md"],
            correct=True,
            ms=100,
        ),
        row(
            "b",
            ["x.md"],
            "answered",
            cited=["y.md"],
            context=["y.md"],
            retrieved=["y.md"],
            correct=False,
            ms=300,
        ),
        row("c", ["x.md"], "no_answer", retrieved=["x.md"], ms=200),
        row("d", [], "no_answer", ms=400),
    ]
    m = score(rows)
    assert m["questions"] == 4
    assert m["retrieval_recall"] == round(2 / 3, 3)
    assert m["context_precision"] == round(1 / 3, 3)
    assert m["answer_accuracy"] == round(1 / 3, 3)
    assert m["citation_accuracy"] == 0.5
    assert m["false_refusal_rate"] == round(1 / 3, 3)
    assert m["refusal_accuracy"] == 1.0
    assert m["latency_p50_ms"] == 250
