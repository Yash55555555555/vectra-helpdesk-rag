"""Reciprocal Rank Fusion (RRF): merge rankings from different searches.

Each search contributes 1 / (k + rank) for every chunk it found. Ranks are used instead of
raw scores because cosine similarity and full-text rank are on incomparable scales.
A chunk ranked well by either search rises; one ranked well by both rises most.
"""

from collections.abc import Sequence

from app.db.repository import SearchCandidate


def rrf_score(ranks: Sequence[int | None], k: int) -> float:
    return sum(1.0 / (k + rank) for rank in ranks if rank is not None)


def fuse(candidates: Sequence[SearchCandidate], k: int) -> list[tuple[SearchCandidate, float]]:
    """Candidates ordered by fused score (best first), each paired with its score."""
    scored = [(c, rrf_score([c.dense_rank, c.keyword_rank], k)) for c in candidates]
    return sorted(scored, key=lambda item: (-item[1], item[0].chunk_id))
