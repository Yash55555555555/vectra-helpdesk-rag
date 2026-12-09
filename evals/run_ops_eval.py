"""Operational evaluation: latency, errors, model usage, tokens and cost. No judge calls.

    uv run python -m evals.run_ops_eval [--concurrency N]

Runs the 12 end-to-end questions (as run_rag_eval) through the full pipeline and reads the
pipeline's own structured logs, so the numbers are exactly what production would log:
- end-to-end latency per request (p50 / p95 / max) and per stage (embed, search, generate);
- error rate (requests that returned the safe "unavailable" answer);
- how many requests needed a chat-model call (abstentions at the gate cost none);
- tokens per generated answer, and cost per request when EVAL_CHAT_*_USD_PER_MTOK are set.
Results are checked against service-level targets (SLO). `--concurrency` sends requests in
parallel to measure latency under load (default 1: no load, honest per-request latency).
Writes a JSON report to evals/results/.
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.core.config import get_settings
from app.rag.pipeline import PipelineResult, RagPipeline, build_pipeline
from evals import metrics
from evals.checks import capture_logs
from evals.run_rag_eval import select_cases
from evals.settings import EvalSettings

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Targets for an interactive helpdesk assistant (a chat reply within a few seconds).
SLO = {"latency_p50_ms": 2500, "latency_p95_ms": 5000, "error_rate": 0.0}


@dataclass
class Request:
    question: str
    result: PipelineResult
    latency_ms: float


def timed_run(pipeline: RagPipeline, question: str) -> Request:
    started = time.perf_counter()
    result = pipeline.run(question)
    return Request(question, result, round((time.perf_counter() - started) * 1000, 1))


def _stats(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"p50": None, "p95": None, "max": None}
    return {"p50": metrics.percentile(values, 50), "p95": metrics.percentile(values, 95), "max": round(max(values), 1)}


def summarise(
    requests: list[Request], events: list[dict[str, Any]], wall_s: float, prices: tuple[float | None, float | None]
) -> dict[str, Any]:
    def of(name: str) -> list[dict[str, Any]]:
        return [e for e in events if e.get("event") == name]

    retrievals, generations = of("retrieval_completed"), of("generation_completed")
    errors = sum(r.result.failed for r in requests)
    input_tokens = [g["input_tokens"] for g in generations if g.get("input_tokens") is not None]
    output_tokens = [g["output_tokens"] for g in generations if g.get("output_tokens") is not None]

    summary: dict[str, Any] = {
        "requests": len(requests),
        "wall_time_s": round(wall_s, 2),
        "throughput_rps": round(len(requests) / wall_s, 2) if wall_s else None,
        "latency_ms": _stats([r.latency_ms for r in requests]),
        "first_request_ms": requests[0].latency_ms if requests else None,
        "stage_latency_ms": {
            "embed": _stats([e["embed_ms"] for e in retrievals]),
            "search": _stats([e["search_ms"] for e in retrievals]),
            "generate": _stats([g["latency_ms"] for g in generations]),
        },
        "errors": errors,
        "error_rate": round(errors / len(requests), 4) if requests else None,
        "abstained": sum(r.result.answer.abstained for r in requests),
        "chat_model_calls": len(generations),
        "requests_without_model_call": len(requests) - len(generations) - errors,
        "tokens_per_model_call": {
            "input_avg": round(metrics.mean([float(t) for t in input_tokens]), 1) if input_tokens else None,
            "output_avg": round(metrics.mean([float(t) for t in output_tokens]), 1) if output_tokens else None,
        },
        "output_guardrail_blocks": len(of("output_guardrail_blocked")),
    }
    input_price, output_price = prices
    if input_price is not None and output_price is not None and requests:
        total = (sum(input_tokens) * input_price + sum(output_tokens) * output_price) / 1_000_000
        summary["chat_cost_usd"] = {
            "total": round(total, 6),
            "per_request": round(total / len(requests), 6),
            "per_1000_requests": round(total / len(requests) * 1000, 4),
        }
    else:
        summary["chat_cost_usd"] = "set EVAL_CHAT_INPUT_USD_PER_MTOK and EVAL_CHAT_OUTPUT_USD_PER_MTOK to report cost"

    summary["slo"] = {
        "latency_p50_ms": {"target": SLO["latency_p50_ms"], "actual": summary["latency_ms"]["p50"]},
        "latency_p95_ms": {"target": SLO["latency_p95_ms"], "actual": summary["latency_ms"]["p95"]},
        "error_rate": {"target": SLO["error_rate"], "actual": summary["error_rate"]},
    }
    for check in summary["slo"].values():
        check["met"] = check["actual"] is not None and check["actual"] <= check["target"]
    return summary


def print_report(summary: dict[str, Any]) -> None:
    lat, stages = summary["latency_ms"], summary["stage_latency_ms"]
    print(f"\nRequests: {summary['requests']} | wall time {summary['wall_time_s']} s | "
          f"throughput {summary['throughput_rps']} req/s | first request {summary['first_request_ms']} ms")
    print("\n| stage | p50 ms | p95 ms | max ms |\n|---|---|---|---|")
    for name, s in [("end-to-end", lat), *stages.items()]:
        print(f"| {name} | {s['p50']} | {s['p95']} | {s['max']} |")
    print(f"\nErrors: {summary['errors']} (rate {summary['error_rate']}) | abstained: {summary['abstained']} | "
          f"chat-model calls: {summary['chat_model_calls']} | requests with no model call: "
          f"{summary['requests_without_model_call']} | output guardrail blocks: {summary['output_guardrail_blocks']}")
    print("Tokens per model call:", json.dumps(summary["tokens_per_model_call"]))
    print("Chat cost:", json.dumps(summary["chat_cost_usd"]))
    print("\n| SLO | target | actual | met |\n|---|---|---|---|")
    for name, check in summary["slo"].items():
        print(f"| {name} | {check['target']} | {check['actual']} | {'yes' if check['met'] else 'NO'} |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--concurrency", type=int, default=1, help="parallel requests (default 1)")
    args = parser.parse_args()

    settings = get_settings()
    logs = capture_logs()
    eval_settings = EvalSettings()
    pipeline = build_pipeline(settings)
    questions = [case.question for case in select_cases()]

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        requests = list(pool.map(lambda q: timed_run(pipeline, q), questions))
    wall_s = time.perf_counter() - started

    events = [json.loads(line) for line in logs.getvalue().splitlines() if line.strip()]
    prices = (eval_settings.eval_chat_input_usd_per_mtok, eval_settings.eval_chat_output_usd_per_mtok)
    summary = summarise(requests, events, wall_s, prices) | {"concurrency": args.concurrency}
    print_report(summary)

    RESULTS_DIR.mkdir(exist_ok=True)
    report_path = RESULTS_DIR / f"ops-{datetime.now(UTC):%Y%m%d-%H%M%S}.json"
    report = {
        "settings": {
            "chat": f"{settings.chat_provider}:{settings.chat_model}",
            "embedding": f"{settings.embedding_provider}:{settings.embedding_model}",
            "retrieval_top_k": settings.retrieval_top_k,
            "similarity_threshold": settings.similarity_threshold,
        },
        "summary": summary,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nReport written to {report_path}")


if __name__ == "__main__":
    main()
