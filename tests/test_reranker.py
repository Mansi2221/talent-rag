"""
Tests for the reranker module.

Covers the HybridScoreReranker (no external model needed) and the
top-level Reranker dispatcher. CrossEncoderReranker and LLMReranker
are excluded because they require heavyweight model downloads or
API keys; integration tests for those belong in a separate suite.
"""

from talent_rag.vectorstore.faiss_store import SearchResult
from talent_rag.rag.reranker import HybridScoreReranker, Reranker


def _make_result(
    id: str,
    text: str,
    score: float,
    metadata: dict | None = None,
    rank: int = 0,
) -> SearchResult:
    return SearchResult(
        id=id,
        score=score,
        text=text,
        metadata=metadata or {},
        rank=rank,
    )


class TestHybridScoreReranker:
    """Tests for HybridScoreReranker."""

    def test_empty_results_returns_empty(self):
        reranker = HybridScoreReranker()
        assert reranker.rerank("any query", [], top_k=5) == []

    def test_top_k_limits_output(self):
        reranker = HybridScoreReranker()
        results = [
            _make_result(f"doc_{i}", f"document number {i}", score=0.5)
            for i in range(10)
        ]
        reranked = reranker.rerank("query", results, top_k=3)
        assert len(reranked) == 3

    def test_keyword_boost_promotes_matching_doc(self):
        """A document that shares keywords with the query should rank higher."""
        reranker = HybridScoreReranker(keyword_boost=0.5)

        no_match = _make_result(
            "doc_a",
            "The weather is sunny and warm today in California",
            score=0.8,
        )
        keyword_match = _make_result(
            "doc_b",
            "Python machine learning engineer with deep experience",
            score=0.7,
        )

        reranked = reranker.rerank(
            "Python machine learning engineer",
            [no_match, keyword_match],
            top_k=2,
        )

        # keyword_match should be promoted to rank 0 despite lower base score
        assert reranked[0].id == "doc_b"

    def test_skill_match_boost(self):
        """Documents with matching skills metadata should rank higher."""
        reranker = HybridScoreReranker(skill_match_boost=0.6)

        with_skills = _make_result(
            "doc_a",
            "Experienced developer with broad background",
            score=0.5,
            metadata={"skills": ["Python", "ML", "NLP"]},
        )
        without_skills = _make_result(
            "doc_b",
            "Experienced developer with broad background",
            score=0.5,
            metadata={"skills": ["Java", "Spring"]},
        )

        reranked = reranker.rerank(
            "Find Python ML engineers",
            [without_skills, with_skills],
            top_k=2,
            target_skills=["Python", "ML"],
        )

        assert reranked[0].id == "doc_a"

    def test_short_document_penalty(self):
        """Very short documents should be penalized."""
        reranker = HybridScoreReranker(length_penalty=0.3)

        short_doc = _make_result("doc_short", "tiny text", score=0.9)
        long_doc = _make_result(
            "doc_long",
            " ".join(["substantial content"] * 40),
            score=0.85,
        )

        reranked = reranker.rerank("query terms", [short_doc, long_doc], top_k=2)

        # The long doc should beat the short one despite lower base score
        assert reranked[0].id == "doc_long"

    def test_rank_field_is_set_correctly(self):
        reranker = HybridScoreReranker()
        results = [
            _make_result(f"doc_{i}", f"text about topic {i}", score=float(i) / 10)
            for i in range(5)
        ]
        reranked = reranker.rerank("topic", results, top_k=5)
        for idx, r in enumerate(reranked):
            assert r.rank == idx

    def test_scores_are_sorted_descending(self):
        reranker = HybridScoreReranker()
        results = [
            _make_result("a", "low scoring text", score=0.1),
            _make_result("b", "high scoring text", score=0.9),
            _make_result("c", "mid scoring text", score=0.5),
        ]
        reranked = reranker.rerank("text", results, top_k=3)
        scores = [r.score for r in reranked]
        assert scores == sorted(scores, reverse=True)


class TestRerankerDispatcher:
    """Tests for the top-level Reranker class."""

    def test_hybrid_score_strategy(self):
        reranker = Reranker(strategy="hybrid_score")
        assert reranker.strategy == "hybrid_score"

    def test_unknown_strategy_raises(self):
        try:
            Reranker(strategy="nonexistent")
            assert False, "Should have raised ValueError"
        except ValueError as exc:
            assert "nonexistent" in str(exc)

    def test_rerank_delegates_to_underlying(self):
        reranker = Reranker(strategy="hybrid_score")
        results = [
            _make_result("doc_1", "some text about engineering", score=0.8),
            _make_result("doc_2", "other text about design", score=0.6),
        ]
        reranked = reranker.rerank("engineering", results, top_k=2)
        assert len(reranked) == 2
        assert all(isinstance(r, SearchResult) for r in reranked)
