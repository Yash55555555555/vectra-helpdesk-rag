"""Ingest the knowledge base into PostgreSQL.

    uv run python -m scripts.ingest_documents             # ingest (idempotent)
    uv run python -m scripts.ingest_documents --dry-run   # parse + chunk only: no DB, no OpenAI

Exit code 0 = success, 1 = completed with errors, 2 = could not run.
Suitable for a scheduled job / background worker: all state lives in the database.
"""

import argparse
import json
import logging
import sys
from datetime import date
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.policy import exclusion_reason
from app.ingestion.chunker import chunk_document
from app.ingestion.parser import DocumentParseError, parse_markdown_file

logger = logging.getLogger("scripts.ingest_documents")


def dry_run(kb_dir: Path, max_tokens: int) -> int:
    """Show what would be indexed and how it would be chunked."""
    for path in sorted(kb_dir.glob("*.md")):
        try:
            doc = parse_markdown_file(path)
        except DocumentParseError as exc:
            print(f"ERROR    {path.name}: {exc}")
            continue
        reason = exclusion_reason(doc, date.today())
        if reason:
            print(f"EXCLUDE  {doc.doc_id} ({doc.status}): {reason}")
            continue
        chunks = chunk_document(doc, max_tokens=max_tokens)
        print(f"INDEX    {doc.doc_id} -> {len(chunks)} chunk(s)")
        for chunk in chunks:
            print(f"           {chunk.chunk_id}  {chunk.token_count:4d} tokens  [{chunk.section}]")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kb-dir", type=Path, help="knowledge base folder (default: KNOWLEDGE_BASE_DIR)")
    parser.add_argument("--dry-run", action="store_true", help="parse and chunk only")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)
    kb_dir = args.kb_dir or settings.knowledge_base_dir

    if args.dry_run:
        return dry_run(kb_dir, settings.chunk_max_tokens)

    # Imported here so --dry-run works without database/OpenAI dependencies configured.
    from app.core.llm import build_embeddings
    from app.db.session import get_session_factory
    from app.ingestion.pipeline import ingest_directory

    try:
        report = ingest_directory(
            get_session_factory(),
            kb_dir,
            build_embeddings(settings),
            embedding_model=settings.embedding_model,
            max_tokens=settings.chunk_max_tokens,
        )
    except Exception:
        logger.exception("ingestion_aborted")
        return 2
    print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.succeeded else 1


if __name__ == "__main__":
    sys.exit(main())
