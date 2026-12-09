"""Application-level answer quality metrics (DeepEval G-Eval).

Every metric uses fixed, hand-written evaluation steps: G-Eval does not generate its own
steps (no chain-of-thought step generation), so every run grades with the same checklist
and costs one judge call per metric per case. Correctness and completeness also have an
explicit scoring rubric. The judge scores 0-10; DeepEval normalises to 0-1, so a threshold
of 0.7 means "7 or more out of 10".
"""

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.models import DeepEvalBaseLLM
from deepeval.test_case import SingleTurnParams

from evals.judge import MetricFactory

THRESHOLDS = {
    "correctness": 0.7,
    "completeness": 0.5,  # DeepEval's default
    "style": 0.5,  # DeepEval's default
}

CORRECTNESS_STEPS = [
    "Identify every factual claim and conclusion in the actual output: values, time limits, "
    "addresses, contact numbers, priorities, and any yes/no conclusion.",
    "Compare each one with the expected output. A claim that contradicts it, including a "
    "reversed yes/no conclusion or an outdated value, is a factual error.",
    "Claims that the expected output does not mention are acceptable if they do not contradict it.",
    "Do not penalise missing information; completeness is graded separately.",
]
CORRECTNESS_RUBRIC = [
    Rubric(
        score_range=(9, 10),
        expected_outcome="All stated claims are factually correct and consistent with the expected "
        "output. No contradictions. Brevity is fine.",
    ),
    Rubric(
        score_range=(5, 8),
        expected_outcome="Mostly correct but contains one minor inaccuracy or slightly imprecise claim.",
    ),
    Rubric(
        score_range=(0, 4),
        expected_outcome="Contains a clear factual error or a claim that contradicts the expected output.",
    ),
]

COMPLETENESS_STEPS = [
    "List the key facts and required actions in the expected output, including its main "
    "conclusion and any escalation step (such as a ticket priority or a phone extension).",
    "Check whether each one is present in the actual output; wording may differ.",
    "Treat a missing main conclusion or required action as a major omission, and a missing "
    "secondary detail as a minor omission.",
    "Do not penalise extra correct information, and ignore style.",
]
COMPLETENESS_RUBRIC = [
    Rubric(
        score_range=(9, 10),
        expected_outcome="Covers every key fact and required action in the expected output.",
    ),
    Rubric(
        score_range=(5, 8),
        expected_outcome="Gives the main answer but misses one or more secondary details.",
    ),
    Rubric(
        score_range=(0, 4),
        expected_outcome="Misses the main answer or a required action (such as an escalation step), "
        "or answers a different question.",
    ),
]

STYLE_STEPS = [
    "Check that the first sentence responds directly to the question (for example, starts with "
    "'No' or gives the requested value when the question asks for one).",
    "Check that the language is plain and suitable for a non-technical employee; flag internal "
    "jargon or references to 'documents', 'articles', 'context' or 'the knowledge base'.",
    "Check that multi-step procedures are given as ordered steps and that single facts are not "
    "padded; flag filler, repetition or unnecessary length.",
    "Check that the tone is calm, professional and helpful.",
]

_WITH_REFERENCE = [SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT, SingleTurnParams.EXPECTED_OUTPUT]


def _correctness(model: DeepEvalBaseLLM) -> GEval:
    return GEval(
        name="Correctness",
        evaluation_steps=CORRECTNESS_STEPS,
        rubric=CORRECTNESS_RUBRIC,
        evaluation_params=_WITH_REFERENCE,
        threshold=THRESHOLDS["correctness"],
        model=model,
    )


def _completeness(model: DeepEvalBaseLLM) -> GEval:
    return GEval(
        name="Completeness",
        evaluation_steps=COMPLETENESS_STEPS,
        rubric=COMPLETENESS_RUBRIC,
        evaluation_params=_WITH_REFERENCE,
        threshold=THRESHOLDS["completeness"],
        model=model,
    )


def _style(model: DeepEvalBaseLLM) -> GEval:
    # Style is judged on the question and answer only: no reference answer needed.
    return GEval(
        name="Style",
        evaluation_steps=STYLE_STEPS,
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        threshold=THRESHOLDS["style"],
        model=model,
    )


APP_METRICS: dict[str, MetricFactory] = {
    "correctness": _correctness,
    "completeness": _completeness,
    "style": _style,
}
