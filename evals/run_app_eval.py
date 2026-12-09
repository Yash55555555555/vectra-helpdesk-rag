"""Application-level evaluation: answer quality of the full pipeline (G-Eval).

    uv run python -m evals.run_app_eval

Runs the same 12 questions as run_rag_eval through answer_question's pipeline (real
retriever + generator) and grades each answered case against the golden expected_output:
- correctness (rubric, threshold 0.7): no claim contradicts the expected answer;
- completeness (rubric): every key fact and required action is present;
- style: direct, plain, structured, professional.
Three judge calls per answered case (fixed evaluation steps, no step generation).
Abstention is checked without a judge: answerable questions must be answered and
out-of-scope questions must abstain. Writes a JSON report to evals/results/.
"""

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.core.security import mask_pii
from app.rag.pipeline import build_pipeline
from evals import metrics
from evals.app_metrics import APP_METRICS, THRESHOLDS
from evals.judge import DeepEvalJudge, build_judge_model
from evals.run_rag_eval import CaseRun, run_all, select_cases
from evals.settings import EvalSettings

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def judge_all(judge: DeepEvalJudge, runs: list[CaseRun]) -> None:
    answered = [r for r in runs if not r.result.answer.abstained]
    scores = judge.score_all(
        [
            {
                "input": mask_pii(r.case.question),  # the same masked question the models saw
                "actual_output": r.result.answer.answer,
                "expected_output": r.case.expected_output,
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

    summary: dict[str, Any] = {"cases": len(runs), "judged": len(scored), "thresholds": THRESHOLDS}
    for name, threshold in THRESHOLDS.items():
        values = [r.scores[name].score for r in scored]  # type: ignore[index]
        summary[name] = metrics.mean(values)
        summary[f"{name}_min"] = round(min(values), 4) if values else None
        summary[f"{name}_pass_rate"] = metrics.mean([float(v >= threshold) for v in values])
    summary["answerable_answered"] = f"{sum(not r.result.answer.abstained for r in answerable)}/{len(answerable)}"
    summary["out_of_scope_abstained"] = f"{sum(r.result.answer.abstained for r in out_of_scope)}/{len(out_of_scope)}"
    summary["failures"] = (
        [{"id": r.case.id, "problem": "abstained on an answerable question"} for r in answerable if r.result.answer.abstained]
        + [{"id": r.case.id, "problem": "answered an out-of-scope question"} for r in out_of_scope if not r.result.answer.abstained]
        + [
            {"id": r.case.id, name: round(r.scores[name].score, 2), "reason": r.scores[name].reason}  # type: ignore[index]
            for r in scored
            for name, threshold in THRESHOLDS.items()
            if r.scores[name].score < threshold  # type: ignore[index]
        ]
    )
    return summary


def print_report(runs: list[CaseRun], summary: dict[str, Any]) -> None:
    print("\n| case | " + " | ".join(APP_METRICS) + " | citations |")
    print("|---|" + "---|" * (len(APP_METRICS) + 1))
    for r in runs:
        cells = [f"{r.scores[n].score:.2f}" if r.scores else "abstained" for n in APP_METRICS]
        print(f"| {r.case.id} | {' | '.join(cells)} | {', '.join(r.result.answer.citations) or '-'} |")
    print("\nSummary:", json.dumps({k: v for k, v in summary.items() if k != "failures"}))
    print("\nFailures:", json.dumps(summary["failures"], indent=2) if summary["failures"] else "none")


def main() -> None:
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    settings = get_settings()
    configure_logging("WARNING")
    eval_settings = EvalSettings()
    # Built first, so a configuration error costs no pipeline calls.
    judge = DeepEvalJudge(build_judge_model(eval_settings, settings), APP_METRICS, eval_settings.eval_judge_concurrency)
    try:
        runs = run_all(build_pipeline(settings), select_cases())
        judge_all(judge, runs)
    finally:
        judge.close()

    summary = summarise(runs)
    print_report(runs, summary)

    RESULTS_DIR.mkdir(exist_ok=True)
    report_path = RESULTS_DIR / f"app-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    report = {
        "settings": {
            "embedding": f"{settings.embedding_provider}:{settings.embedding_model}",
            "similarity_threshold": settings.similarity_threshold,
            "chat": f"{settings.chat_provider}:{settings.chat_model}",
            "judge": f"{eval_settings.eval_judge_provider}:{eval_settings.eval_judge_model}",
        },
        "summary": summary,
        "cases": [
            {
                "id": r.case.id,
                "category": r.case.category,
                "expected_output": r.case.expected_output,
                **r.result.answer.model_dump(),
                "scores": {n: {"score": s.score, "reason": s.reason} for n, s in (r.scores or {}).items()},
            }
            for r in runs
        ],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
