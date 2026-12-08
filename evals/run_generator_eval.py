"""Generator evaluation, in isolation from the retriever.

    uv run python -m evals.run_generator_eval

Each case's golden context (chunks exported from the vector database, see
build_faithfulness_dataset.py) is passed straight to the generator, so the scores measure
answer writing only: retrieval quality cannot help or hurt them. No database connection.

Metrics (DeepEval, judged by EVAL_JUDGE_MODEL):
- faithfulness: share of the answer's claims supported by the golden context;
- answer_relevancy: share of the answer's statements that address the question.
Every case is answerable from its context, so an abstention is counted as a failure and
is not sent to the judge. Writes a JSON report to evals/results/.
"""

import argparse
import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.core.config import get_settings
from app.core.llm import build_chat_model
from app.core.logging import configure_logging
from app.core.security import mask_pii
from app.generation.generator import AnswerGenerator, RagAnswer
from evals import metrics
from evals.dataset import FAITHFULNESS_DATASET, FaithfulnessCase, load_faithfulness_dataset
from evals.judge import GENERATION_METRICS, DeepEvalJudge, MetricScore, build_judge_model
from evals.settings import EvalSettings

RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass
class CaseRun:
    case: FaithfulnessCase
    result: RagAnswer
    latency_ms: float
    scores: dict[str, MetricScore] | None = None


def to_documents(case: FaithfulnessCase) -> list[Document]:
    """Golden context in the same shape the retriever produces."""
    return [
        Document(
            page_content=chunk.content,
            metadata={
                "chunk_id": chunk.chunk_id,
                "doc_id": chunk.doc_id,
                "title": chunk.title,
                "effective_date": chunk.effective_date,
                "status": "current",  # the dataset holds only indexed (current) chunks
            },
        )
        for chunk in case.golden_context
    ]


def generate_all(generator: AnswerGenerator, cases: list[FaithfulnessCase]) -> list[CaseRun]:
    """Sequential on purpose: latency is measured without concurrent load."""
    runs = []
    for case in cases:
        started = time.perf_counter()
        result = generator.generate(case.question, to_documents(case))
        runs.append(CaseRun(case, result, round((time.perf_counter() - started) * 1000, 1)))
    return runs


def judge_all(judge: DeepEvalJudge, runs: list[CaseRun]) -> None:
    answered = [r for r in runs if not r.result.abstained]
    scores = judge.score_all(
        [
            {
                # The judge sees the same masked question the generator saw.
                "input": mask_pii(r.case.question),
                "actual_output": r.result.answer,
                "retrieval_context": [chunk.content for chunk in r.case.golden_context],
            }
            for r in answered
        ]
    )
    for run, score in zip(answered, scores, strict=True):
        run.scores = score


def summarise(runs: list[CaseRun]) -> dict[str, Any]:
    scored = [r for r in runs if r.scores]
    summary: dict[str, Any] = {"cases": len(runs), "answered": len(scored)}
    for name in GENERATION_METRICS:
        values = [r.scores[name].score for r in scored]  # type: ignore[index]
        summary[name] = metrics.mean(values)
        summary[f"{name}_min"] = round(min(values), 4) if values else None
    summary["abstention_rate"] = metrics.mean([float(r.result.abstained) for r in runs])
    summary["latency_p50_ms"] = metrics.percentile([r.latency_ms for r in runs], 50)
    summary["latency_p95_ms"] = metrics.percentile([r.latency_ms for r in runs], 95)
    summary["failures"] = [{"id": r.case.id, "abstained": True} for r in runs if r.result.abstained] + [
        {"id": r.case.id, name: round(s.score, 4), "reason": s.reason}
        for r in scored
        for name, s in r.scores.items()  # type: ignore[union-attr]
        if s.score < 1.0
    ]
    return summary


def print_report(runs: list[CaseRun], summary: dict[str, Any]) -> None:
    print("\n| case | faithfulness | answer_relevancy | citations | latency ms |")
    print("|---|---|---|---|---|")
    for r in runs:
        cells = [f"{r.scores[n].score:.3f}" if r.scores else "abstained" for n in GENERATION_METRICS]
        print(f"| {r.case.id} | {' | '.join(cells)} | {', '.join(r.result.citations) or '-'} | {r.latency_ms:.0f} |")
    print("\nSummary:", json.dumps({k: v for k, v in summary.items() if k != "failures"}))
    print("\nFailures:", json.dumps(summary["failures"], indent=2) if summary["failures"] else "none")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=FAITHFULNESS_DATASET)
    args = parser.parse_args()

    settings = get_settings()
    configure_logging("WARNING")
    eval_settings = EvalSettings()
    # Built before generating, so a configuration error costs no generation calls.
    judge = DeepEvalJudge(
        build_judge_model(eval_settings, settings), GENERATION_METRICS, eval_settings.eval_judge_concurrency
    )

    cases = load_faithfulness_dataset(args.dataset).cases
    runs = generate_all(AnswerGenerator(build_chat_model(settings)), cases)

    try:
        judge_all(judge, runs)
    finally:
        judge.close()

    summary = summarise(runs)
    print_report(runs, summary)

    RESULTS_DIR.mkdir(exist_ok=True)
    report_path = RESULTS_DIR / f"generator-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    report = {
        "dataset": args.dataset.name,
        "settings": {
            "chat": f"{settings.chat_provider}:{settings.chat_model}",
            "chat_reasoning_effort": settings.chat_reasoning_effort,
            "judge": f"{eval_settings.eval_judge_provider}:{eval_settings.eval_judge_model}",
        },
        "summary": summary,
        "cases": [
            {
                "id": r.case.id,
                "context_doc_ids": [c.doc_id for c in r.case.golden_context],
                **r.result.model_dump(),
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
