"""Deterministic retrieval metrics (no LLM, free, identical on every run).

All metrics work at ARTICLE level: retrieved chunks are mapped to their doc_id and
de-duplicated in rank order, so results stay comparable across chunking strategies.
"""

from collections.abc import Sequence
from statistics import fmean


def doc_ids_at_k(chunk_doc_ids: Sequence[str], k: int) -> list[str]:
    """Distinct articles among the first k retrieved chunks, in rank order."""
    return list(dict.fromkeys(chunk_doc_ids[:k]))


def precision_at_k(chunk_doc_ids: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the retrieved articles (within the top k chunks) that are relevant.
    Divides by what was actually returned, because the threshold makes result counts vary."""
    retrieved = doc_ids_at_k(chunk_doc_ids, k)
    return len(relevant.intersection(retrieved)) / len(retrieved) if retrieved else 0.0


def recall_at_k(chunk_doc_ids: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the relevant articles found within the top k chunks."""
    return len(relevant.intersection(doc_ids_at_k(chunk_doc_ids, k))) / len(relevant)


def reciprocal_rank(chunk_doc_ids: Sequence[str], relevant: set[str]) -> float:
    """1 / position of the first relevant article (1.0 = first), 0 if none was found."""
    for position, doc_id in enumerate(dict.fromkeys(chunk_doc_ids), start=1):
        if doc_id in relevant:
            return 1.0 / position
    return 0.0


def fact_recall(retrieved_texts: Sequence[str], facts: Sequence[str]) -> float:
    """Share of required facts that literally appear in the retrieved text
    (case-insensitive; Markdown bold markers ignored)."""
    haystack = _normalise(" ".join(retrieved_texts))
    return sum(_normalise(fact) in haystack for fact in facts) / len(facts)


def mean(values: Sequence[float]) -> float:
    return round(fmean(values), 4) if values else 0.0


def percentile(values: Sequence[float], pct: float) -> float:
    """Nearest-rank percentile; enough for latency reporting."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round(pct / 100 * len(ordered)) - 1))
    return round(ordered[index], 1)


def _normalise(text: str) -> str:
    return text.replace("**", "").casefold()
