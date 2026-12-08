"""Retriever tests (offline: fake embeddings).

They verify filtering, fusion, metadata, thresholds and failure handling, not semantic
quality. Semantic quality is measured by `python -m evals.run_retrieval_eval`.
"""

from datetime import date

import pytest
from sqlalchemy import select, update
from sqlalchemy.orm import sessionmaker

from app.core.config import Settings
from app.db.models import ChunkRecord, DocumentRecord
from app.db.repository import SearchCandidate
from app.ingestion.parser import parse_markdown_file
from app.ingestion.pipeline import ingest_directory
from app.retrieval.hybrid_search import fuse, rrf_score
from app.retrieval.retriever import MAX_QUERY_CHARS, KnowledgeBaseRetriever, build_retriever

TODAY = date(2026, 12, 8)
CURRENT_DOCS = {"KB-001", "KB-003", "KB-004", "KB-005", "KB-006", "KB-007", "KB-008"}
METADATA_KEYS = {
    "chunk_id", "doc_id", "title", "section", "status", "effective_date",
    "similarity", "dense_rank", "keyword_rank", "fused_score",
}


def _ingest(session_factory, kb_dir, embeddings) -> None:
    report = ingest_directory(session_factory, kb_dir, embeddings, embedding_model="fake", max_tokens=400, today=TODAY)
    assert report.succeeded


def _chunk_text(session_factory, doc_id: str) -> str:
    with session_factory() as session:
        return session.scalars(select(ChunkRecord.content).where(ChunkRecord.doc_id == doc_id)).one()


def _retriever(session_factory, embeddings, **options) -> KnowledgeBaseRetriever:
    return KnowledgeBaseRetriever(session_factory=session_factory, embeddings=embeddings, **options)


def _doc_ids(documents) -> list[str]:
    return [d.metadata["doc_id"] for d in documents]


# ---------------------------------------------------------------- fusion (pure)


def _candidate(chunk_id: str, dense: int | None, keyword: int | None) -> SearchCandidate:
    return SearchCandidate(chunk_id, chunk_id[:6], "t", "s", "current", None, "text", 0.5, dense, keyword)


def test_rrf_rewards_chunks_found_by_both_searches() -> None:
    assert rrf_score([1, 1], k=60) == pytest.approx(2 / 61)
    assert rrf_score([None, 3], k=60) == pytest.approx(1 / 63)
    assert rrf_score([None, None], k=60) == 0.0
    ranked = fuse([_candidate("A", 1, None), _candidate("B", 2, 1), _candidate("C", None, 2)], k=60)
    assert [c.chunk_id for c, _ in ranked] == ["B", "A", "C"]


# ---------------------------------------------------------------- retriever (database)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_exact_chunk_text_is_the_top_hit_with_full_metadata(session_factory, kb_dir, fake_embeddings, mode) -> None:
    _ingest(session_factory, kb_dir, fake_embeddings)
    [top, *_] = _retriever(session_factory, fake_embeddings, mode=mode, top_k=3).invoke(
        _chunk_text(session_factory, "KB-007")
    )
    assert set(top.metadata) == METADATA_KEYS
    assert top.metadata["doc_id"] == "KB-007"
    assert top.metadata["chunk_id"] == "KB-007#000"
    assert top.metadata["title"] == "Connecting to VPN with ZenTunnel"
    assert top.metadata["status"] == "current"
    assert top.metadata["effective_date"] == "2026-04-01"
    assert top.metadata["similarity"] == pytest.approx(1.0, abs=1e-6)
    assert top.metadata["dense_rank"] == 1


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["dense", "hybrid"])
def test_deprecated_and_unverified_content_is_never_returned(session_factory, kb_dir, fake_embeddings, mode) -> None:
    """Query with each excluded article's exact text: if it were indexed it would score 1.0
    and match every keyword, so its absence proves it is not retrievable."""
    _ingest(session_factory, kb_dir, fake_embeddings)
    retriever = _retriever(session_factory, fake_embeddings, mode=mode, top_k=50, similarity_threshold=0.0)
    for filename in ["KB-002_vpn_securelink.md", "KB-099_community_tips.md"]:
        results = retriever.invoke(parse_markdown_file(kb_dir / filename).body)
        assert set(_doc_ids(results)) <= CURRENT_DOCS
        assert all(doc.metadata["similarity"] < 0.5 for doc in results)


@pytest.mark.integration
def test_status_filter_in_sql_is_independent_of_ingestion(session_factory, kb_dir, fake_embeddings) -> None:
    """Defence in depth: even if a document's chunks exist, a non-current status hides them."""
    _ingest(session_factory, kb_dir, fake_embeddings)
    with session_factory.begin() as session:
        session.execute(update(DocumentRecord).where(DocumentRecord.doc_id == "KB-007").values(status="deprecated"))
    retriever = _retriever(session_factory, fake_embeddings, top_k=50, similarity_threshold=0.0)
    assert "KB-007" not in _doc_ids(retriever.invoke(_chunk_text(session_factory, "KB-007")))


@pytest.mark.integration
def test_dense_mode_applies_threshold_and_top_k(session_factory, kb_dir, fake_embeddings) -> None:
    _ingest(session_factory, kb_dir, fake_embeddings)
    query = _chunk_text(session_factory, "KB-003")
    strict = _retriever(session_factory, fake_embeddings, mode="dense", similarity_threshold=0.99)
    assert _doc_ids(strict.invoke(query)) == ["KB-003"]
    loose = _retriever(session_factory, fake_embeddings, mode="dense", top_k=2, similarity_threshold=0.0)
    results = loose.invoke(query)
    assert len(results) == 2 and results[0].metadata["similarity"] >= results[1].metadata["similarity"]


@pytest.mark.integration
def test_keyword_matches_alone_never_open_the_gate(session_factory, kb_dir, fake_embeddings) -> None:
    """'dispatch' matches KB-003 and KB-005 by keyword, but nothing is close in meaning
    (fake vectors), so the knowledge base is treated as not covering the question."""
    _ingest(session_factory, kb_dir, fake_embeddings)
    retriever = _retriever(session_factory, fake_embeddings, mode="hybrid", similarity_threshold=0.99)
    assert retriever.invoke("dispatch") == []


@pytest.mark.integration
def test_only_top_keyword_matches_are_rescued_once_gate_is_open(session_factory, kb_dir, fake_embeddings) -> None:
    """KB-005's own text opens the gate (similarity 1.0). Other articles are far below the
    threshold by meaning, so they can only enter as one of the top N keyword matches."""
    _ingest(session_factory, kb_dir, fake_embeddings)
    query = _chunk_text(session_factory, "KB-005")
    options = {"mode": "hybrid", "similarity_threshold": 0.99, "top_k": 7}

    without_rescue = _retriever(session_factory, fake_embeddings, keyword_max_rank=0, **options).invoke(query)
    assert _doc_ids(without_rescue) == ["KB-005"]

    with_rescue = _retriever(session_factory, fake_embeddings, keyword_max_rank=2, **options).invoke(query)
    rescued = [d for d in with_rescue if d.metadata["similarity"] < 0.99]
    assert _doc_ids(with_rescue)[0] == "KB-005"
    assert len(rescued) == 1 and rescued[0].metadata["keyword_rank"] <= 2


@pytest.mark.integration
def test_stopword_only_question_matches_no_keywords(session_factory, kb_dir, fake_embeddings) -> None:
    _ingest(session_factory, kb_dir, fake_embeddings)
    retriever = _retriever(session_factory, fake_embeddings, mode="hybrid", similarity_threshold=0.0, top_k=7)
    assert all(d.metadata["keyword_rank"] is None for d in retriever.invoke("what is it and how do I do it?"))


@pytest.mark.integration
def test_query_is_masked_before_embedding(session_factory, kb_dir, fake_embeddings) -> None:
    _ingest(session_factory, kb_dir, fake_embeddings)
    _retriever(session_factory, fake_embeddings).invoke("I am anand.sharma@vectralogistics.example, +91 9876543210, mail broken")
    sent = fake_embeddings.texts_embedded[-1]
    assert "anand.sharma" not in sent and "9876543210" not in sent


def test_empty_and_oversized_queries(fake_embeddings) -> None:
    retriever = _retriever(sessionmaker(), fake_embeddings)  # unbound: never used
    assert retriever.invoke("   ") == []
    with pytest.raises(ValueError, match="longer than"):
        retriever.invoke("x" * (MAX_QUERY_CHARS + 1))
    assert fake_embeddings.query_calls == 0


def test_build_retriever_reads_settings_and_overrides(fake_embeddings) -> None:
    settings = Settings(
        database_url="postgresql://u:p@localhost/db", embedding_model="m", embedding_dimensions=8,
        retrieval_mode="dense", retrieval_top_k=4, similarity_threshold=0.4,
    )
    retriever = build_retriever(settings, sessionmaker(), fake_embeddings)
    assert (retriever.mode, retriever.top_k, retriever.similarity_threshold) == ("dense", 4, 0.4)
    assert build_retriever(settings, sessionmaker(), fake_embeddings, mode="hybrid", top_k=2).mode == "hybrid"
