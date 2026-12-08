"""Idempotent ingestion: parse -> check eligibility -> chunk -> embed -> store.

Per document:
  * ineligible (deprecated / unverified / ...) -> metadata stored, chunks removed, reported
  * eligible and fingerprint unchanged         -> skipped, no OpenAI call
  * eligible and new or changed                -> embedded, chunks replaced atomically
Documents in the database whose file has disappeared are de-indexed (metadata kept).

All new/changed chunks are embedded in ONE batched call (the client splits very large
batches itself). Each document is then committed in its own transaction, so one failure
does not roll back the others; re-running the ingestion repairs whatever failed.
Embeddings are computed before any write transaction opens, so no database connection is
held while waiting for OpenAI. If embedding fails, every pending document is reported and
nothing is written; a fatal provider error (invalid key, no access) marks the run aborted.
"""

import hashlib
import logging
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from sqlalchemy.orm import Session, sessionmaker

from app.core.llm import is_fatal_provider_error
from app.core.policy import exclusion_reason
from app.db import repository
from app.ingestion.chunker import CHUNKER_VERSION, Chunk, chunk_document
from app.ingestion.parser import DocumentParseError, ParsedDocument, parse_markdown_file

logger = logging.getLogger(__name__)


@dataclass
class IngestionReport:
    run_id: int | None = None
    indexed_new: list[str] = field(default_factory=list)
    indexed_updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    excluded: list[dict[str, str]] = field(default_factory=list)  # {doc_id, status, reason}
    removed: list[str] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)  # {source, error}
    aborted: str | None = None  # set when a fatal error stopped the run early
    chunks_written: int = 0
    embedding_requests: int = 0
    duration_ms: float = 0.0

    @property
    def succeeded(self) -> bool:
        return not self.errors

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def index_fingerprint(doc: ParsedDocument, embedding_model: str, max_tokens: int) -> str:
    """Changes whenever anything that affects the stored chunks or vectors changes."""
    key = f"{doc.content_hash}|{embedding_model}|{max_tokens}|chunker-v{CHUNKER_VERSION}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def ingest_directory(
    session_factory: sessionmaker[Session],
    kb_dir: Path,
    embeddings: Embeddings,
    *,
    embedding_model: str,
    max_tokens: int,
    today: date | None = None,
) -> IngestionReport:
    started = time.perf_counter()
    today = today or date.today()
    report = IngestionReport()

    with session_factory.begin() as session:
        report.run_id = repository.start_ingestion_run(session).id

    documents, failed_sources = _parse_all(kb_dir, report)
    pending = _plan(session_factory, documents, embedding_model, max_tokens, today, report)
    if pending:
        _embed_and_store(session_factory, pending, embeddings, embedding_model, report)

    if not report.aborted:
        _deindex_missing(session_factory, {doc.doc_id for doc in documents}, failed_sources, report)

    report.duration_ms = round((time.perf_counter() - started) * 1000, 1)
    with session_factory.begin() as session:
        repository.finish_ingestion_run(
            session,
            report.run_id,
            status="aborted" if report.aborted else ("succeeded" if report.succeeded else "completed_with_errors"),
            report=report.to_dict(),
        )
    logger.info(
        "ingestion_finished",
        extra={
            "run_id": report.run_id,
            "new": len(report.indexed_new),
            "updated": len(report.indexed_updated),
            "unchanged": len(report.unchanged),
            "excluded": len(report.excluded),
            "removed": len(report.removed),
            "errors": len(report.errors),
            "aborted": report.aborted,
            "duration_ms": report.duration_ms,
        },
    )
    return report


def _parse_all(kb_dir: Path, report: IngestionReport) -> tuple[list[ParsedDocument], set[str]]:
    if not kb_dir.is_dir():
        raise FileNotFoundError(f"knowledge base directory not found: {kb_dir}")
    documents: list[ParsedDocument] = []
    failed_sources: set[str] = set()
    seen: dict[str, str] = {}
    for path in sorted(kb_dir.glob("*.md")):
        try:
            doc = parse_markdown_file(path)
        except (DocumentParseError, UnicodeDecodeError) as exc:
            failed_sources.add(path.as_posix())
            report.errors.append({"source": path.as_posix(), "error": str(exc)})
            continue
        if doc.doc_id in seen:
            failed_sources.add(path.as_posix())
            report.errors.append(
                {"source": path.as_posix(), "error": f"duplicate doc_id {doc.doc_id} (also in {seen[doc.doc_id]})"}
            )
            continue
        seen[doc.doc_id] = path.as_posix()
        documents.append(doc)
    return documents, failed_sources


@dataclass
class _PendingDocument:
    doc: ParsedDocument
    chunks: list[Chunk]
    fingerprint: str
    is_new: bool


def _plan(
    session_factory: sessionmaker[Session],
    documents: list[ParsedDocument],
    embedding_model: str,
    max_tokens: int,
    today: date,
    report: IngestionReport,
) -> list[_PendingDocument]:
    """Record excluded documents, skip unchanged ones, return those needing embeddings."""
    with session_factory() as session:
        existing = {record.doc_id: record for record in repository.list_documents(session)}

    pending: list[_PendingDocument] = []
    for doc in documents:
        reason = exclusion_reason(doc, today)
        if reason is not None:
            try:
                with session_factory.begin() as session:
                    record = repository.upsert_document(
                        session, doc, is_indexed=False, exclusion_reason=reason,
                        embedding_model=None, index_fingerprint=None,
                    )
                    repository.delete_chunks(session, record.id)
            except Exception as exc:
                logger.exception("document_exclusion_failed", extra={"doc_id": doc.doc_id})
                report.errors.append({"source": doc.source_path, "error": type(exc).__name__})
                continue
            report.excluded.append({"doc_id": doc.doc_id, "status": doc.status, "reason": reason})
            continue

        fingerprint = index_fingerprint(doc, embedding_model, max_tokens)
        record = existing.get(doc.doc_id)
        if record is not None and record.is_indexed and record.index_fingerprint == fingerprint:
            report.unchanged.append(doc.doc_id)
            continue
        pending.append(
            _PendingDocument(doc, chunk_document(doc, max_tokens=max_tokens), fingerprint, record is None)
        )
    return pending


def _embed_and_store(
    session_factory: sessionmaker[Session],
    pending: list[_PendingDocument],
    embeddings: Embeddings,
    embedding_model: str,
    report: IngestionReport,
) -> None:
    try:
        vectors = embeddings.embed_documents([chunk.content for item in pending for chunk in item.chunks])
    except Exception as exc:
        report.errors.extend({"source": item.doc.source_path, "error": type(exc).__name__} for item in pending)
        if is_fatal_provider_error(exc):
            report.aborted = f"{type(exc).__name__}: check OpenAI configuration"
            logger.error("ingestion_aborted", extra={"error": type(exc).__name__})
        else:
            logger.exception("embedding_failed", extra={"documents": len(pending)})
        return
    report.embedding_requests += 1

    offset = 0
    for item in pending:
        doc_vectors = vectors[offset : offset + len(item.chunks)]
        offset += len(item.chunks)
        try:
            with session_factory.begin() as session:
                record = repository.upsert_document(
                    session, item.doc, is_indexed=True, exclusion_reason=None,
                    embedding_model=embedding_model, index_fingerprint=item.fingerprint,
                )
                repository.replace_chunks(session, record.id, item.chunks, doc_vectors)
        except Exception as exc:
            logger.exception("document_store_failed", extra={"doc_id": item.doc.doc_id})
            report.errors.append({"source": item.doc.source_path, "error": type(exc).__name__})
            continue
        report.chunks_written += len(item.chunks)
        (report.indexed_new if item.is_new else report.indexed_updated).append(item.doc.doc_id)


def _deindex_missing(
    session_factory: sessionmaker[Session],
    present_doc_ids: set[str],
    failed_sources: set[str],
    report: IngestionReport,
) -> None:
    with session_factory.begin() as session:
        for record in repository.list_documents(session):
            if record.doc_id in present_doc_ids or not record.is_indexed:
                continue
            if record.source_path in failed_sources:
                # The file still exists but failed to parse: keep serving the last good
                # version rather than silently dropping it. The error is in the report.
                continue
            repository.mark_document_removed(session, record)
            report.removed.append(record.doc_id)
