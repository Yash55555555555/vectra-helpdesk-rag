"""Retrieval evaluation: compare retriever variants on the golden dataset.

    uv run python -m evals.run_retrieval_eval                  # dense vs hybrid
    uv run python -m evals.run_retrieval_eval --contextual     # + DeepEval judge (EVAL_JUDGE_MODEL)

Needs the ingested database and OPENAI_API_KEY. Each question is embedded once and the
vector is reused by every variant, so variants differ only in search and fusion.
Writes a JSON report to evals/results/.
"""

import argparse
import json
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings
from app.core.llm import build_embeddings
from app.core.logging import configure_logging
from app.core.policy import exclusion_reason
from app.core.security import mask_pii
from app.db.session import get_session_factory
from app.ingestion.parser import parse_markdown_file
from app.retrieval.retriever import build_retriever
from evals import metrics
from evals.dataset import DEFAULT_DATASET, GoldenCase, load_dataset
from evals.settings import EvalSettings

KS = (1, 3, 5)
RESULTS_DIR = Path(__file__).resolve().parent / "results"


class CachedEmbeddings(Embeddings):
    """Embeds each distinct question once and records how long the real calls took."""

    def __init__(self, inner: Embeddings) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}
        self.call_ms: list[float] = []

    def embed_query(self, text: str) -> list[float]:
        if text not in self._cache:
            started = time.perf_counter()
            self._cache[text] = self._inner.embed_query(text)
            self.call_ms.append((time.perf_counter() - started) * 1000)
        return self._cache[text]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)


@dataclass
class CaseRun:
    case: GoldenCase
    chunk_doc_ids: list[str]
    texts: list[str]
    latency_ms: float  # retrieval time excluding the (cached) question embedding
    contextual: dict[str, float] | None = None


def run_variant(retriever: Any, cases: list[GoldenCase]) -> list[CaseRun]:
    runs = []
    for case in cases:
        started = time.perf_counter()
        documents = retriever.invoke(case.question)
        latency = (time.perf_counter() - started) * 1000
        runs.append(
            CaseRun(
                case=case,
                chunk_doc_ids=[d.metadata["doc_id"] for d in documents],
                texts=[d.page_content for d in documents],
                latency_ms=latency,
            )
        )
    return runs


def summarise(runs: list[CaseRun], excluded_doc_ids: set[str]) -> dict[str, Any]:
    answerable = [r for r in runs if r.case.category == "answerable"]
    out_of_scope = [r for r in runs if r.case.category == "out_of_scope"]
    top_k = max(KS)

    summary: dict[str, Any] = {}
    for k in KS:
        summary[f"precision@{k}"] = metrics.mean(
            [metrics.precision_at_k(r.chunk_doc_ids, set(r.case.relevant_doc_ids), k) for r in answerable]
        )
        summary[f"recall@{k}"] = metrics.mean(
            [metrics.recall_at_k(r.chunk_doc_ids, set(r.case.relevant_doc_ids), k) for r in answerable]
        )
    summary["mrr"] = metrics.mean([metrics.reciprocal_rank(r.chunk_doc_ids, set(r.case.relevant_doc_ids)) for r in answerable])
    summary[f"fact_recall@{top_k}"] = metrics.mean(
        [metrics.fact_recall(r.texts[:top_k], r.case.required_facts) for r in answerable]
    )
    summary["out_of_scope_rejection"] = metrics.mean([float(not r.chunk_doc_ids) for r in out_of_scope])
    summary["excluded_doc_leaks"] = sum(bool(excluded_doc_ids.intersection(r.chunk_doc_ids)) for r in runs)
    summary["latency_p50_ms"] = metrics.percentile([r.latency_ms for r in runs], 50)
    summary["latency_p95_ms"] = metrics.percentile([r.latency_ms for r in runs], 95)
    if any(r.contextual for r in answerable):
        summary["contextual_precision"] = metrics.mean([r.contextual["precision"] for r in answerable if r.contextual])
        summary["contextual_recall"] = metrics.mean([r.contextual["recall"] for r in answerable if r.contextual])

    summary["failures"] = [
        {"id": r.case.id, "missing": sorted(set(r.case.relevant_doc_ids) - set(metrics.doc_ids_at_k(r.chunk_doc_ids, top_k)))}
        for r in answerable
        if metrics.recall_at_k(r.chunk_doc_ids, set(r.case.relevant_doc_ids), top_k) < 1
    ] + [
        {"id": r.case.id, "should_be_empty_but_returned": metrics.doc_ids_at_k(r.chunk_doc_ids, top_k)}
        for r in out_of_scope
        if r.chunk_doc_ids
    ]
    return summary


def calibrate_threshold(
    settings: Settings, session_factory: sessionmaker[Session], embeddings: Embeddings, cases: list[GoldenCase]
) -> dict[str, Any]:
    """Best cosine similarity per question, split by answerable / out-of-scope, and the
    threshold that separates them best. Shows whether similarity alone can gate answers."""
    probe = build_retriever(
        settings, session_factory, embeddings, mode="dense", top_k=1, similarity_threshold=0.0
    )
    best = {}
    for case in cases:
        top = probe.invoke(case.question)
        best[case.id] = top[0].metadata["similarity"] if top else 0.0
    answerable = [best[c.id] for c in cases if c.category == "answerable"]
    out_of_scope = [best[c.id] for c in cases if c.category == "out_of_scope"]

    def correct(threshold: float) -> int:
        return sum(s >= threshold for s in answerable) + sum(s < threshold for s in out_of_scope)

    best_threshold = max(sorted(set(answerable + out_of_scope)), key=correct)
    separable = min(answerable) > max(out_of_scope)
    return {
        "answerable_best_similarity": {"min": round(min(answerable), 4), "max": round(max(answerable), 4)},
        "out_of_scope_best_similarity": {"min": round(min(out_of_scope), 4), "max": round(max(out_of_scope), 4)},
        "cleanly_separable": separable,
        "best_threshold": round(best_threshold, 4),
        # Midway between the classes when they separate: the widest margin on both sides.
        "suggested_threshold": round((min(answerable) + max(out_of_scope)) / 2, 3) if separable else round(best_threshold, 3),
        "best_threshold_accuracy": round(correct(best_threshold) / len(cases), 4),
        "per_case": {case_id: round(score, 4) for case_id, score in best.items()},
    }


def excluded_doc_ids(settings: Settings) -> set[str]:
    docs = [parse_markdown_file(p) for p in sorted(settings.knowledge_base_dir.glob("*.md"))]
    return {d.doc_id for d in docs if exclusion_reason(d, date.today()) is not None}


def print_report(summaries: dict[str, dict[str, Any]], calibration: dict[str, Any], embed_ms: list[float]) -> None:
    metric_names = [name for name in next(iter(summaries.values())) if name != "failures"]
    variants = list(summaries)
    print("\n| metric | " + " | ".join(variants) + " |")
    print("|---|" + "---|" * len(variants))
    for name in metric_names:
        print(f"| {name} | " + " | ".join(str(summaries[v].get(name, "-")) for v in variants) + " |")
    print(f"\nQuestion embedding (shared by all variants): p50 {metrics.percentile(embed_ms, 50)} ms, "
          f"p95 {metrics.percentile(embed_ms, 95)} ms")
    print("\nThreshold calibration:", json.dumps({k: v for k, v in calibration.items() if k != "per_case"}))
    for variant, summary in summaries.items():
        print(f"\nFailures [{variant}]: {json.dumps(summary['failures']) if summary['failures'] else 'none'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--contextual", action="store_true", help="add DeepEval scores (needs EVAL_JUDGE_MODEL)")
    parser.add_argument(
        "--use-calibrated-threshold", action="store_true",
        help="evaluate at the threshold calibrated on this dataset (after changing the embedding model); "
             "in-sample, so set it in SIMILARITY_THRESHOLD only after review",
    )
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING")
    eval_settings = EvalSettings()
    if args.contextual and not eval_settings.eval_judge_model:
        parser.error("--contextual needs EVAL_JUDGE_MODEL to be set")

    cases = load_dataset(args.dataset).cases
    session_factory = get_session_factory()
    embeddings = CachedEmbeddings(build_embeddings(settings))

    variants: dict[str, dict[str, Any]] = {"dense": {"mode": "dense"}, "hybrid": {"mode": "hybrid"}}

    judge = None
    if args.contextual:
        from evals.judge import CONTEXTUAL_METRICS, DeepEvalJudge, build_judge_model  # heavy: imported only when used

        judge = DeepEvalJudge(
            build_judge_model(eval_settings, settings), CONTEXTUAL_METRICS, eval_settings.eval_judge_concurrency
        )

    # Embed every question up front so variant latencies measure search only.
    for case in cases:
        embeddings.embed_query(mask_pii(case.question))

    calibration = calibrate_threshold(settings, session_factory, embeddings, cases)
    threshold = calibration["suggested_threshold"] if args.use_calibrated_threshold else settings.similarity_threshold

    exclusions = excluded_doc_ids(settings)
    summaries: dict[str, dict[str, Any]] = {}
    for name, overrides in variants.items():
        retriever = build_retriever(
            settings, session_factory, embeddings, top_k=max(KS), similarity_threshold=threshold, **overrides
        )
        runs = run_variant(retriever, cases)
        if judge is not None:
            answerable = [r for r in runs if r.case.category == "answerable"]
            for run in answerable:  # nothing retrieved: nothing relevant, nothing recalled
                run.contextual = {"precision": 0.0, "recall": 0.0}
            scored = [r for r in answerable if r.texts]
            # Questions are PII-masked before going to the judge, like everywhere else.
            scores = judge.score_all([
                {"input": mask_pii(r.case.question), "expected_output": r.case.expected_output, "retrieval_context": r.texts}
                for r in scored
            ])
            for run, score in zip(scored, scores, strict=True):
                run.contextual = {
                    "precision": score["contextual_precision"].score,
                    "recall": score["contextual_recall"].score,
                }
        summaries[name] = summarise(runs, exclusions)
    if judge is not None:
        judge.close()

    print_report(summaries, calibration, embeddings.call_ms)

    RESULTS_DIR.mkdir(exist_ok=True)
    report_path = RESULTS_DIR / f"retrieval-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    report = {
        "dataset": str(args.dataset.name),
        "cases": len(cases),
        "settings": {
            "embedding": f"{settings.embedding_provider}:{settings.embedding_model}",
            "similarity_threshold": threshold,
            "keyword_max_rank": settings.keyword_max_rank,
            "candidate_pool": settings.retrieval_candidate_pool,
            "rrf_k": settings.rrf_k,
            "judge": f"{eval_settings.eval_judge_provider}:{eval_settings.eval_judge_model}" if args.contextual else None,
        },
        "variants": summaries,
        "threshold_calibration": calibration,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
