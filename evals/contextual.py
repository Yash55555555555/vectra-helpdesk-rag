"""DeepEval contextual precision / recall (LLM-as-judge).

These scores come from a judge model and can vary slightly between runs; they are
reported separately from the deterministic metrics, never mixed with them.
"""

import asyncio
import os
from dataclasses import dataclass

# Must be set before deepeval is imported: no usage data is sent to DeepEval's servers.
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

from deepeval.metrics import ContextualPrecisionMetric, ContextualRecallMetric  # noqa: E402
from deepeval.models import OpenAIModel  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402

MAX_CONCURRENT_CASES = 8


@dataclass(frozen=True)
class ContextualScores:
    precision: float
    recall: float


class ContextualJudge:
    def __init__(self, model: str, api_key: str) -> None:
        self._model = OpenAIModel(model=model, api_key=api_key)
        # One event loop for the judge's lifetime: the model's HTTP client is bound to the
        # loop it first ran on, so a new loop per call breaks its connection cleanup.
        self._runner = asyncio.Runner()

    def score_all(
        self, cases: list[tuple[str, str, list[str]]]
    ) -> list[ContextualScores]:
        """`cases` = (question, expected_output, retrieved_texts). Order is preserved."""
        return self._runner.run(self._score_all(cases))

    def close(self) -> None:
        self._runner.close()

    async def _score_all(self, cases: list[tuple[str, str, list[str]]]) -> list[ContextualScores]:
        limit = asyncio.Semaphore(MAX_CONCURRENT_CASES)

        async def score(question: str, expected: str, context: list[str]) -> ContextualScores:
            if not context:  # nothing retrieved: nothing relevant, nothing recalled
                return ContextualScores(precision=0.0, recall=0.0)
            test_case = LLMTestCase(input=question, expected_output=expected, retrieval_context=context)
            precision = ContextualPrecisionMetric(model=self._model, include_reason=False)
            recall = ContextualRecallMetric(model=self._model, include_reason=False)
            async with limit:
                await asyncio.gather(
                    precision.a_measure(test_case, _show_indicator=False),
                    recall.a_measure(test_case, _show_indicator=False),
                )
            return ContextualScores(precision=precision.score, recall=recall.score)

        return list(await asyncio.gather(*(score(*case) for case in cases)))
