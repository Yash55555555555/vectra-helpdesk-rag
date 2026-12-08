"""Build golden-dataset/faithfulness.json: question + golden context for generator evaluation.

    uv run python -m evals.build_faithfulness_dataset

Questions come from the retrieval golden dataset; the golden context is every indexed chunk
of the case's relevant articles, exported from the vector database exactly as stored. The
generator evaluation reads this file and never touches the retriever. Re-run after
re-ingesting with a different chunking configuration. Needs the database only (no OpenAI).
"""

import json

from sqlalchemy import select

from app.core.policy import INDEXABLE_STATUSES
from app.db.models import ChunkRecord, DocumentRecord
from app.db.session import get_session_factory
from evals.dataset import FAITHFULNESS_DATASET, ContextChunk, FaithfulnessCase, FaithfulnessDataset, load_dataset

# 15 cases: the 8 answerable acceptance questions + one per remaining topic, covering all
# current articles, a two-article case (acc-09), PII in the question (acc-05) and
# "not allowed / not supported" answers (acc-06, acc-08, vpn-06).
CASE_IDS = [
    "acc-01", "acc-02", "acc-03", "acc-05", "acc-06", "acc-07", "acc-08", "acc-09",
    "pwd-01", "mail-02", "wh-03", "sec-02", "vpn-06", "sw-01", "sla-01",
]


def export_chunks() -> dict[str, list[ContextChunk]]:
    """All retrievable chunks, grouped by article, in chunk order."""
    query = (
        select(ChunkRecord, DocumentRecord)
        .join(DocumentRecord, ChunkRecord.document_id == DocumentRecord.id)
        .where(DocumentRecord.is_indexed, DocumentRecord.status.in_(INDEXABLE_STATUSES))
        .order_by(ChunkRecord.doc_id, ChunkRecord.chunk_index)
    )
    chunks: dict[str, list[ContextChunk]] = {}
    with get_session_factory()() as session:
        for chunk, document in session.execute(query):
            chunks.setdefault(chunk.doc_id, []).append(
                ContextChunk(
                    chunk_id=chunk.chunk_id,
                    doc_id=chunk.doc_id,
                    title=document.title,
                    effective_date=document.effective_date.isoformat() if document.effective_date else None,
                    content=chunk.content,
                )
            )
    return chunks


def main() -> None:
    golden = {case.id: case for case in load_dataset().cases}
    chunks = export_chunks()
    cases = [
        FaithfulnessCase(
            id=case_id,
            question=golden[case_id].question,
            # Articles in the order the retrieval dataset lists them (most relevant first).
            golden_context=[c for doc_id in golden[case_id].relevant_doc_ids for c in chunks[doc_id]],
        )
        for case_id in CASE_IDS
    ]
    dataset = FaithfulnessDataset(
        version=1,
        description=(
            "Generator golden dataset: each question with the knowledge-base chunks that answer it, "
            "exported from the vector database. Used to evaluate the generator in isolation from "
            "the retriever (DeepEval faithfulness and answer relevancy)."
        ),
        cases=cases,
    )
    FAITHFULNESS_DATASET.write_text(dataset.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(cases)} cases to {FAITHFULNESS_DATASET}")


if __name__ == "__main__":
    main()
