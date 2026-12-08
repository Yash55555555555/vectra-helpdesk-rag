"""Document eligibility rules: the single source of truth for which articles may be used
to answer questions. Ingestion uses it to decide what to index; the retriever uses
`INDEXABLE_STATUSES` as a second, independent filter in SQL.
"""

from datetime import date
from typing import Protocol

INDEXABLE_STATUSES: frozenset[str] = frozenset({"current"})


class DocumentMetadata(Protocol):
    doc_id: str
    status: str
    effective_date: date | None
    superseded_by: str | None


def exclusion_reason(doc: DocumentMetadata, today: date) -> str | None:
    """Return why a document must not be indexed, or None if it is eligible."""
    if doc.status == "deprecated":
        successor = f"; superseded by {doc.superseded_by}" if doc.superseded_by else ""
        return f"deprecated{successor}"
    if doc.status == "unverified":
        return "unverified user-contributed content; not an authoritative source"
    if doc.status not in INDEXABLE_STATUSES:
        return f"status '{doc.status}' is not approved for answering"
    # Defensive consistency checks on 'current' documents.
    if doc.superseded_by:
        return f"marked current but superseded by {doc.superseded_by}; metadata needs review"
    if doc.effective_date is None:
        return "missing effective_date"
    if doc.effective_date > today:
        return f"not yet effective (effective_date {doc.effective_date.isoformat()})"
    return None
