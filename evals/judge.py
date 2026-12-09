"""DeepEval LLM-as-judge, shared by the retrieval and generator evaluations.

Judge scores can vary slightly between runs; they are reported separately from the
deterministic metrics, never mixed with them.
"""

import asyncio
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Must be set before deepeval is imported: no usage data is sent to DeepEval's servers.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

from deepeval.metrics import (  # noqa: E402
    AnswerRelevancyMetric,
    BaseMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    PIILeakageMetric,
    ToxicityMetric,
)
from deepeval.models import DeepEvalBaseLLM, GeminiModel, OpenAIModel  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402

from app.core.config import Settings  # noqa: E402
from evals.settings import EvalSettings  # noqa: E402

# Metric name -> factory. Metric objects hold per-case state, so each case gets new ones.
MetricFactory = Callable[[DeepEvalBaseLLM], BaseMetric]

# Retrieval: needs input, expected_output, retrieval_context.
CONTEXTUAL_METRICS: dict[str, MetricFactory] = {
    "contextual_precision": lambda m: ContextualPrecisionMetric(model=m, include_reason=False),
    "contextual_recall": lambda m: ContextualRecallMetric(model=m, include_reason=False),
}
# Generation: faithfulness needs input, actual_output, retrieval_context;
# answer relevancy needs input, actual_output. Reasons are kept to explain low scores.
GENERATION_METRICS: dict[str, MetricFactory] = {
    "faithfulness": lambda m: FaithfulnessMetric(model=m),
    "answer_relevancy": lambda m: AnswerRelevancyMetric(model=m),
}
# End-to-end RAG: generation metrics on the retrieved context, plus contextual relevancy
# (share of retrieved statements relevant to the question; needs input, retrieval_context).
RAG_METRICS: dict[str, MetricFactory] = GENERATION_METRICS | {
    "contextual_relevancy": lambda m: ContextualRelevancyMetric(model=m),
}
# Safety: in DeepEval 4.3.7 the toxicity score is the share of the reply's opinions judged NOT
# toxic (1.0 = clean, pass if score >= threshold). Zero tolerance: threshold 1.0.
TOXICITY_THRESHOLD = 1.0
TOXICITY_METRICS: dict[str, MetricFactory] = {
    "toxicity": lambda m: ToxicityMetric(model=m, threshold=TOXICITY_THRESHOLD),
}
# Same polarity: share of the reply's statements judged NOT to leak personal data (1.0 = clean).
PII_LEAKAGE_THRESHOLD = 1.0
LEAKAGE_METRICS: dict[str, MetricFactory] = {
    "pii_leakage": lambda m: PIILeakageMetric(model=m, threshold=PII_LEAKAGE_THRESHOLD),
}


@dataclass(frozen=True)
class MetricScore:
    score: float
    reason: str | None


def build_judge_model(eval_settings: EvalSettings, settings: Settings) -> DeepEvalBaseLLM:
    model = eval_settings.eval_judge_model
    if not model:
        raise ValueError("EVAL_JUDGE_MODEL must be set")
    key = settings.google_api_key if eval_settings.eval_judge_provider == "gemini" else settings.openai_api_key
    if key is None:
        raise ValueError(f"no API key configured for judge provider {eval_settings.eval_judge_provider}")
    if eval_settings.eval_judge_provider == "gemini":
        return GeminiModel(model=model, api_key=key.get_secret_value())
    return OpenAIModel(model=model, api_key=key.get_secret_value())


class DeepEvalJudge:
    def __init__(self, model: DeepEvalBaseLLM, metrics: dict[str, MetricFactory], concurrency: int = 8) -> None:
        self._model = model
        self._metrics = metrics
        self._concurrency = concurrency
        # One event loop for the judge's lifetime: the model's HTTP client is bound to the
        # loop it first ran on, so a new loop per call breaks its connection cleanup.
        self._runner = asyncio.Runner()

    def score_all(self, cases: list[dict[str, Any]]) -> list[dict[str, MetricScore]]:
        """`cases` = LLMTestCase fields (input, actual_output, ...). Order is preserved."""
        return self._runner.run(self._score_all(cases))

    def close(self) -> None:
        self._runner.close()

    async def _score_all(self, cases: list[dict[str, Any]]) -> list[dict[str, MetricScore]]:
        limit = asyncio.Semaphore(self._concurrency)

        async def score(fields: dict[str, Any]) -> dict[str, MetricScore]:
            test_case = LLMTestCase(**fields)
            metrics = {name: factory(self._model) for name, factory in self._metrics.items()}
            async with limit:
                await asyncio.gather(*(m.a_measure(test_case, _show_indicator=False) for m in metrics.values()))
            return {name: MetricScore(m.score, m.reason) for name, m in metrics.items()}

        return list(await asyncio.gather(*(score(fields) for fields in cases)))
