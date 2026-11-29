from rag.retrieval import reciprocal_rank_fusion


def test_rrf_rewards_documents_ranked_well_by_both_retrievers():
    dense = ["a", "b", "c"]
    keyword = ["b", "d", "a"]
    scores = reciprocal_rank_fusion([dense, keyword], k=60)
    ranked = sorted(scores, key=scores.get, reverse=True)
    assert ranked[:2] == ["b", "a"]  # in both lists beats top of only one
    assert set(ranked) == {"a", "b", "c", "d"}


def test_keyword_search_finds_exact_terms(index):
    ids = index.keyword_search("ProcureHub purchase order thresholds", limit=3)
    assert ids and ids[0].startswith("procurement-policy.md")


def test_hybrid_search_returns_fused_hits(index):
    hits = index.search("hotel maximum per night London", limit=5)
    assert len(hits) == 5
    # the offline fake embedder is noise, so only require that BM25 pulls the right document in;
    # real ranking quality is measured by the evaluation suite with Gemini embeddings
    assert "travel-expense-policy.md" in {h.chunk.source for h in hits}
    assert hits == sorted(hits, key=lambda h: h.score, reverse=True)


def test_top_hit_of_one_retriever_is_kept_even_if_the_other_cannot_see_it(index, monkeypatch):
    """Regression: a German document ranked #1 by dense search but invisible to BM25 used to be
    pushed out of the shortlist by chunks that both retrievers ranked mediocrely."""
    ids = list(index._chunks)
    german_only = "dienstwagen-richtlinie.md#2"
    shared = [i for i in ids if not i.startswith("dienstwagen")]
    monkeypatch.setattr(index, "dense_search", lambda q, n: ([german_only] + shared)[:n])
    # Both retrievers agree on the other chunks, so each of those gets two RRF contributions.
    monkeypatch.setattr(index, "keyword_search", lambda q, n: shared[:n])

    hits = index.search("company car price limit", limit=12)
    assert len(hits) == 12
    assert german_only in [h.chunk.id for h in hits]


def test_index_persists_chunks_for_bm25(index, tmp_path):
    from qdrant_client import QdrantClient

    from rag.retrieval import HybridIndex
    from tests.fakes import FakeEmbedder

    index.save_chunks(tmp_path)
    fresh = HybridIndex(QdrantClient(":memory:"), "unused", FakeEmbedder())
    fresh.load_chunks(tmp_path)
    assert fresh.size == index.size
    assert fresh.keyword_search("parental leave", limit=1)
