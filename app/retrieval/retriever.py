"""Knowledge-base retriever: dense or hybrid (vector + keyword) search.

Per question:
1. Mask PII, embed the question (one embeddings call).
2. One SQL query returns vector candidates and (hybrid) keyword candidates.
3. Gate: if no candidate reaches the similarity threshold, return nothing. Otherwise keep
   candidates above the threshold, plus (hybrid) the top `keyword_max_rank` keyword matches.
4. Order: hybrid -> Reciprocal Rank Fusion; dense -> similarity.
5. Return the top K as LangChain Documents carrying full metadata.
"""

import logging
import time
from typing import Any, Literal

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from pydantic import Field
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings
from app.core.policy import INDEXABLE_STATUSES
from app.core.security import mask_pii
from app.db import repository
from app.db.repository import SearchCandidate
from app.retrieval.hybrid_search import fuse

logger = logging.getLogger(__name__)

MAX_QUERY_CHARS = 2000


class KnowledgeBaseRetriever(BaseRetriever):
    session_factory: sessionmaker[Session]
    embeddings: Embeddings
    mode: Literal["dense", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    similarity_threshold: float = Field(default=0.32, ge=0.0, le=1.0)
    keyword_max_rank: int = Field(default=2, ge=0, le=50)
    candidate_pool: int = Field(default=20, ge=1, le=200)
    rrf_k: int = Field(default=60, ge=1)

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        query = query.strip()
        if not query:
            return []
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query longer than {MAX_QUERY_CHARS} characters")

        # PII must not leave our boundary: the embeddings API is an external service.
        masked = mask_pii(query)
        timings: dict[str, float] = {}

        started = time.perf_counter()
        query_vector = self.embeddings.embed_query(masked)
        timings["embed_ms"] = _ms_since(started)

        started = time.perf_counter()
        with self.session_factory() as session:
            candidates = repository.search_candidates(
                session,
                query_embedding=query_vector,
                query_text=masked,
                pool_size=self.candidate_pool,
                use_keyword=self.mode == "hybrid",
                allowed_statuses=INDEXABLE_STATUSES,
            )
        timings["search_ms"] = _ms_since(started)

        documents = [
            _to_document(candidate, score) for candidate, score in self._rank(candidates)[: self.top_k]
        ]

        # Log identifiers, scores and timings only; never the question or document text.
        logger.info(
            "retrieval_completed",
            extra={
                "mode": self.mode,
                "query_chars": len(query),
                "candidates": len(candidates),
                "hits": [
                    {"chunk_id": d.metadata["chunk_id"], "similarity": round(d.metadata["similarity"], 4)}
                    for d in documents
                ],
                **timings,
            },
        )
        return documents

    def _rank(self, candidates: list[SearchCandidate]) -> list[tuple[SearchCandidate, float]]:
        """Gate, drop weak candidates, then order them (RRF for hybrid, similarity for dense)."""
        # A keyword match alone never opens the gate: sharing a word is not evidence that
        # the knowledge base covers the question.
        if max((c.similarity for c in candidates), default=0.0) < self.similarity_threshold:
            return []
        kept = [
            c for c in candidates
            if c.similarity >= self.similarity_threshold
            or (c.keyword_rank is not None and c.keyword_rank <= self.keyword_max_rank)
        ]
        if self.mode == "hybrid":
            return fuse(kept, self.rrf_k)
        return [(c, c.similarity) for c in sorted(kept, key=lambda c: c.dense_rank or 0)]


def build_retriever(
    settings: Settings, session_factory: sessionmaker[Session], embeddings: Embeddings, **overrides: Any
) -> KnowledgeBaseRetriever:
    """Retriever configured from settings; `overrides` lets evaluations compare variants."""
    options: dict[str, Any] = {
        "mode": settings.retrieval_mode,
        "top_k": settings.retrieval_top_k,
        "similarity_threshold": settings.similarity_threshold,
        "keyword_max_rank": settings.keyword_max_rank,
        "candidate_pool": settings.retrieval_candidate_pool,
        "rrf_k": settings.rrf_k,
    } | overrides
    return KnowledgeBaseRetriever(session_factory=session_factory, embeddings=embeddings, **options)


def _to_document(candidate: SearchCandidate, fused_score: float) -> Document:
    return Document(
        page_content=candidate.content,
        metadata={
            "chunk_id": candidate.chunk_id,
            "doc_id": candidate.doc_id,
            "title": candidate.title,
            "section": candidate.section,
            "status": candidate.status,
            "effective_date": candidate.effective_date.isoformat() if candidate.effective_date else None,
            "similarity": candidate.similarity,
            "dense_rank": candidate.dense_rank,
            "keyword_rank": candidate.keyword_rank,
            "fused_score": fused_score,
        },
    )


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
