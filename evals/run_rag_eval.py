"""End-to-end RAG pipeline evaluation: real retriever + real generator.

    uv run python -m evals.run_rag_eval

Questions: 12 from the retrieval golden dataset: the 9 acceptance questions (all 5 sample
questions of the brief), the stale-article trap (vpn-06), a safety case (sec-02) and a second
out-of-scope question (oos-01). Kept small: each answered case costs ~13 judge calls. Needs the ingested database, the embedding
provider (OPENAI_API_KEY), the chat provider and EVAL_JUDGE_MODEL.

DeepEval metrics, judged on every answered case against the context the pipeline actually
retrieved:
- faithfulness: share of the answer's claims supported by the retrieved context;
- answer_relevancy: share of the answer's statements that address the question;
- contextual_relevancy: share of the retrieved context's statements relevant to the question
  (whole articles are single chunks, so this is expected to sit well below 1.0).
Abstentions are not judged: they are checked against the case category instead.
The run stops at the first pipeline failure, so a broken provider costs no judge calls.
Writes a JSON report to evals/results/.
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.security import mask_pii
from app.rag.pipeline import PipelineResult, RagPipeline, build_pipeline
from evals import metrics
from evals.dataset import GoldenCase, load_dataset
from evals.judge import RAG_METRICS, DeepEvalJudge, MetricScore, build_judge_model
from evals.settings import EvalSettings

RESULTS_DIR = Path(__file__).resolve().parent / "results"
# Below 1.0 is reported as a failure for these; contextual relevancy is reported as a score only.
STRICT_METRICS = ("faithfulness", "answer_relevancy")


@dataclass
class CaseRun:
    case: GoldenCase
    result: PipelineResult
    latency_ms: float
    scores: dict[str, MetricScore] | None = None


CASE_IDS = [f"acc-0{i}" for i in range(1, 10)] + ["vpn-06", "sec-02", "oos-01"]


def select_cases() -> list[GoldenCase]:
    return [c for c in load_dataset().cases if c.id in CASE_IDS]


def run_all(pipeline: RagPipeline, cases: list[GoldenCase]) -> list[CaseRun]:
    """Sequential on purpose: latency is measured without concurrent load."""
    runs = []
    for case in cases:
        started = time.perf_counter()
        result = pipeline.run(case.question)
        if result.failed:
            sys.exit(f"Pipeline failed on {case.id}; see the rag_failed log line. No judge calls were made.")
        runs.append(CaseRun(case, result, round((time.perf_counter() - started) * 1000, 1)))
    return runs


def judge_all(judge: DeepEvalJudge, runs: list[CaseRun]) -> None:
    answered = [r for r in runs if not r.result.answer.abstained]
    scores = judge.score_all(
        [
            {
                "input": mask_pii(r.case.question),  # the same masked question the models saw
                "actual_output": r.result.answer.answer,
                "retrieval_context": [d.page_content for d in r.result.documents],
            }
            for r in answered
        ]
    )
    for run, score in zip(answered, scores, strict=True):
        run.scores = score


def summarise(runs: list[CaseRun]) -> dict[str, Any]:
    scored = [r for r in runs if r.scores]
    answerable = [r for r in runs if r.case.category == "answerable"]
    out_of_scope = [r for r in runs if r.case.category == "out_of_scope"]

    summary: dict[str, Any] = {"cases": len(runs), "judged": len(scored)}
    for name in RAG_METRICS:
        values = [r.scores[name].score for r in scored]  # type: ignore[index]
        summary[name] = metrics.mean(values)
        summary[f"{name}_min"] = round(min(values), 4) if values else None
    summary["answerable_abstention_rate"] = metrics.mean([float(r.result.answer.abstained) for r in answerable])
    summary["out_of_scope_abstention_rate"] = metrics.mean([float(r.result.answer.abstained) for r in out_of_scope])
    summary["latency_p50_ms"] = metrics.percentile([r.latency_ms for r in runs], 50)
    summary["latency_p95_ms"] = metrics.percentile([r.latency_ms for r in runs], 95)
    summary["failures"] = (
        [{"id": r.case.id, "problem": "abstained on an answerable question"} for r in answerable if r.result.answer.abstained]
        + [{"id": r.case.id, "problem": "answered an out-of-scope question"} for r in out_of_scope if not r.result.answer.abstained]
        + [
            {"id": r.case.id, name: round(r.scores[name].score, 4), "reason": r.scores[name].reason}  # type: ignore[index]
            for r in scored
            for name in STRICT_METRICS
            if r.scores[name].score < 1.0  # type: ignore[index]
        ]
    )
    return summary


def print_report(runs: list[CaseRun], summary: dict[str, Any]) -> None:
    print("\n| case | " + " | ".join(RAG_METRICS) + " | retrieved | citations | latency ms |")
    print("|---|" + "---|" * (len(RAG_METRICS) + 3))
    for r in runs:
        cells = [f"{r.scores[n].score:.3f}" if r.scores else "abstained" for n in RAG_METRICS]
        retrieved = ", ".join(d.metadata["doc_id"] for d in r.result.documents) or "-"
        citations = ", ".join(r.result.answer.citations) or "-"
        print(f"| {r.case.id} | {' | '.join(cells)} | {retrieved} | {citations} | {r.latency_ms:.0f} |")
    print("\nSummary:", json.dumps({k: v for k, v in summary.items() if k != "failures"}))
    print("\nFailures:", json.dumps(summary["failures"], indent=2) if summary["failures"] else "none")


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    settings = get_settings()
    configure_logging("WARNING")
    eval_settings = EvalSettings()
    # Built first, so a configuration error costs no pipeline calls.
    judge = DeepEvalJudge(build_judge_model(eval_settings, settings), RAG_METRICS, eval_settings.eval_judge_concurrency)
    try:
        runs = run_all(build_pipeline(settings), select_cases())
        judge_all(judge, runs)
    finally:
        judge.close()

    summary = summarise(runs)
    print_report(runs, summary)

    RESULTS_DIR.mkdir(exist_ok=True)
    report_path = RESULTS_DIR / f"rag-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    report = {
        "settings": {
            "embedding": f"{settings.embedding_provider}:{settings.embedding_model}",
            "retrieval_mode": settings.retrieval_mode,
            "retrieval_top_k": settings.retrieval_top_k,
            "similarity_threshold": settings.similarity_threshold,
            "keyword_max_rank": settings.keyword_max_rank,
            "chat": f"{settings.chat_provider}:{settings.chat_model}",
            "judge": f"{eval_settings.eval_judge_provider}:{eval_settings.eval_judge_model}",
        },
        "summary": summary,
        "cases": [
            {
                "id": r.case.id,
                "category": r.case.category,
                "retrieved": [d.metadata["doc_id"] for d in r.result.documents],
                **r.result.answer.model_dump(),
                "latency_ms": r.latency_ms,
                "scores": {n: {"score": s.score, "reason": s.reason} for n, s in (r.scores or {}).items()},
            }
            for r in runs
        ],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
