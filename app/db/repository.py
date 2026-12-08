"""All SQL lives here. Functions take a Session; the caller owns the transaction."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from datetime import date, datetime, UTC
from typing import Any

from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session

from app.db.models import ChunkRecord, DocumentRecord, IngestionRun
from app.ingestion.chunker import Chunk
from app.ingestion.parser import ParsedDocument


@dataclass(frozen=True)
class SearchCandidate:
    chunk_id: str
    doc_id: str
    title: str
    section: str
    status: str
    effective_date: date | None
    content: str
    similarity: float  # cosine similarity to the question, 1.0 = same direction
    dense_rank: int | None  # 1 = most similar; None = outside the vector candidate pool
    keyword_rank: int | None  # 1 = best keyword match; None = no keyword match


def get_document(session: Session, doc_id: str) -> DocumentRecord | None:
    return session.scalar(select(DocumentRecord).where(DocumentRecord.doc_id == doc_id))


def list_documents(session: Session) -> Sequence[DocumentRecord]:
    return session.scalars(select(DocumentRecord).order_by(DocumentRecord.doc_id)).all()


def upsert_document(
    session: Session,
    doc: ParsedDocument,
    *,
    is_indexed: bool,
    exclusion_reason: str | None,
    embedding_model: str | None,
    index_fingerprint: str | None,
) -> DocumentRecord:
    record = get_document(session, doc.doc_id)
    if record is None:
        record = DocumentRecord(doc_id=doc.doc_id)
        session.add(record)
    record.title = doc.title
    record.status = doc.status
    record.effective_date = doc.effective_date
    record.owner = doc.owner
    record.supersedes = doc.supersedes
    record.superseded_by = doc.superseded_by
    record.source_path = doc.source_path
    record.content_hash = doc.content_hash
    record.frontmatter = doc.frontmatter
    record.is_indexed = is_indexed
    record.exclusion_reason = exclusion_reason
    record.embedding_model = embedding_model
    record.index_fingerprint = index_fingerprint
    session.flush()  # assigns record.id for new documents
    return record


def delete_chunks(session: Session, document_id: int) -> int:
    result = session.execute(delete(ChunkRecord).where(ChunkRecord.document_id == document_id))
    return result.rowcount or 0


def replace_chunks(
    session: Session, document_id: int, chunks: Sequence[Chunk], embeddings: Sequence[list[float]]
) -> None:
    """Delete a document's old chunks and insert the new ones (same transaction)."""
    if len(chunks) != len(embeddings):
        raise ValueError("chunks and embeddings must have the same length")
    delete_chunks(session, document_id)
    session.flush()  # old rows must be gone before chunk_ids are reused
    session.add_all(
        ChunkRecord(
            chunk_id=chunk.chunk_id,
            document_id=document_id,
            doc_id=chunk.doc_id,
            chunk_index=chunk.chunk_index,
            section=chunk.section,
            content=chunk.content,
            content_hash=chunk.content_hash,
            token_count=chunk.token_count,
            embedding=list(vector),
        )
        for chunk, vector in zip(chunks, embeddings, strict=True)
    )


def mark_document_removed(session: Session, record: DocumentRecord) -> None:
    """Source file is gone: stop serving it but keep the metadata for audit."""
    delete_chunks(session, record.id)
    record.is_indexed = False
    record.exclusion_reason = "source file no longer present"
    record.index_fingerprint = None


# One round trip returns both rankings. Only eligible chunks are considered: the status
# filter repeats the ingestion rule on purpose (defence in depth).
# Keyword search ORs the question's terms: plainto_tsquery() safely parses free text but
# ANDs every word, which almost never matches a whole question.
_CANDIDATES_SQL = text("""
WITH query AS (
    SELECT CAST(:embedding AS vector) AS embedding,
           replace(plainto_tsquery('english', :question)::text, '&', '|')::tsquery AS terms
),
eligible AS (
    SELECT c.chunk_id, c.doc_id, c.section, c.content, c.embedding, c.search_tsv,
           d.title, d.status, d.effective_date
    FROM chunks c
    JOIN documents d ON d.id = c.document_id
    WHERE d.is_indexed AND d.status = ANY(:statuses)
),
dense AS (
    SELECT e.chunk_id,
           row_number() OVER (ORDER BY e.embedding <=> q.embedding, e.chunk_id) AS rank
    FROM eligible e CROSS JOIN query q
    ORDER BY rank
    LIMIT :pool
),
keyword AS (
    SELECT e.chunk_id,
           row_number() OVER (ORDER BY ts_rank_cd(e.search_tsv, q.terms) DESC, e.chunk_id) AS rank
    FROM eligible e CROSS JOIN query q
    WHERE :use_keyword AND e.search_tsv @@ q.terms
    ORDER BY rank
    LIMIT :pool
)
SELECT e.chunk_id, e.doc_id, e.title, e.section, e.status, e.effective_date, e.content,
       1 - (e.embedding <=> q.embedding) AS similarity,
       dense.rank AS dense_rank,
       keyword.rank AS keyword_rank
FROM eligible e
CROSS JOIN query q
LEFT JOIN dense ON dense.chunk_id = e.chunk_id
LEFT JOIN keyword ON keyword.chunk_id = e.chunk_id
WHERE dense.rank IS NOT NULL OR keyword.rank IS NOT NULL
""")


def search_candidates(
    session: Session,
    *,
    query_embedding: Sequence[float],
    query_text: str,
    pool_size: int,
    use_keyword: bool,
    allowed_statuses: Collection[str],
) -> list[SearchCandidate]:
    """Top `pool_size` chunks by vector similarity, plus (if `use_keyword`) top `pool_size`
    by full-text match. A chunk found by both searches appears once with both ranks."""
    rows = session.execute(
        _CANDIDATES_SQL,
        {
            "embedding": "[" + ",".join(map(str, query_embedding)) + "]",
            "question": query_text,
            "statuses": list(allowed_statuses),
            "pool": pool_size,
            "use_keyword": use_keyword,
        },
    ).mappings()
    return [SearchCandidate(**row) for row in rows]


def start_ingestion_run(session: Session) -> IngestionRun:
    run = IngestionRun(status="running")
    session.add(run)
    session.flush()
    return run


def finish_ingestion_run(
    session: Session, run_id: int, status: str, report: dict[str, Any]
) -> None:
    run = session.get_one(IngestionRun, run_id)
    run.status = status
    run.report = report
    run.finished_at = datetime.now(UTC)
