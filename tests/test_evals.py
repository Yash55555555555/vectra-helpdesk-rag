"""Tests for the evaluation metrics and the golden dataset itself."""

import ast
from datetime import date
from pathlib import Path

import pytest

from app.core.policy import exclusion_reason
from app.ingestion.parser import parse_markdown_file
from evals import metrics
from app.ingestion.chunker import chunk_document
from evals.dataset import GoldenCase, load_dataset, load_faithfulness_dataset
from tests.conftest import KB_DIR

# ---------------------------------------------------------------- metrics


def test_doc_ids_are_deduplicated_in_rank_order() -> None:
    assert metrics.doc_ids_at_k(["KB-007", "KB-007", "KB-006", "KB-001"], 3) == ["KB-007", "KB-006"]


def test_precision_and_recall_at_k() -> None:
    retrieved = ["KB-005", "KB-008", "KB-003"]
    relevant = {"KB-005", "KB-003"}
    assert metrics.precision_at_k(retrieved, relevant, 1) == 1.0
    assert metrics.precision_at_k(retrieved, relevant, 3) == pytest.approx(2 / 3)
    assert metrics.recall_at_k(retrieved, relevant, 1) == 0.5
    assert metrics.recall_at_k(retrieved, relevant, 3) == 1.0
    assert metrics.precision_at_k([], relevant, 5) == 0.0


def test_reciprocal_rank() -> None:
    assert metrics.reciprocal_rank(["KB-001", "KB-007"], {"KB-007"}) == 0.5
    assert metrics.reciprocal_rank(["KB-007", "KB-007", "KB-001"], {"KB-001"}) == 0.5  # repeats ignored
    assert metrics.reciprocal_rank(["KB-001"], {"KB-007"}) == 0.0


def test_fact_recall_ignores_case_and_bold_markers() -> None:
    texts = ["Accounts lock after **5 failed sign-in attempts** and unlock after **30 minutes**."]
    assert metrics.fact_recall(texts, ["5 failed sign-in attempts", "30 MINUTES"]) == 1.0
    assert metrics.fact_recall(texts, ["5 failed sign-in attempts", "ext. 4357"]) == 0.5


def test_percentile() -> None:
    assert metrics.percentile([10, 20, 30, 40], 50) == 20
    assert metrics.percentile([10, 20, 30, 40], 95) == 40
    assert metrics.percentile([], 50) == 0.0


# ---------------------------------------------------------------- golden dataset


@pytest.fixture(scope="module")
def articles() -> dict:
    return {doc.doc_id: doc for doc in map(parse_markdown_file, sorted(KB_DIR.glob("*.md")))}


def test_dataset_contains_all_acceptance_questions() -> None:
    ids = {case.id for case in load_dataset().cases}
    assert {f"acc-0{i}" for i in range(1, 10)} <= ids


def test_dataset_labels_only_current_articles(articles) -> None:
    current = {doc_id for doc_id, doc in articles.items() if exclusion_reason(doc, date(2026, 12, 8)) is None}
    for case in load_dataset().cases:
        assert set(case.relevant_doc_ids) <= current, case.id


def test_every_required_fact_appears_in_a_relevant_article(articles) -> None:
    """Catches typos in the dataset: a fact that is not in the article can never be found."""
    for case in load_dataset().cases:
        texts = [articles[doc_id].body for doc_id in case.relevant_doc_ids]
        for fact in case.required_facts:
            assert metrics.fact_recall(texts, [fact]) == 1.0, f"{case.id}: '{fact}' not in {case.relevant_doc_ids}"


def test_case_labels_must_match_category() -> None:
    with pytest.raises(ValueError, match="answerable cases need"):
        GoldenCase(id="x", category="answerable", question="q", relevant_doc_ids=[], required_facts=[], expected_output="a")


# ---------------------------------------------------------------- generator dataset


def test_faithfulness_dataset_matches_retrieval_labels() -> None:
    golden = {case.id: case for case in load_dataset().cases}
    cases = load_faithfulness_dataset().cases
    assert len(cases) == 15
    for case in cases:
        assert case.question == golden[case.id].question
        assert list(dict.fromkeys(c.doc_id for c in case.golden_context)) == golden[case.id].relevant_doc_ids


def test_golden_context_is_the_current_chunker_output(articles) -> None:
    """The exported chunks must equal what ingestion produces today; if chunking changes,
    re-ingest and rebuild the dataset (python -m evals.build_faithfulness_dataset)."""
    chunks = {c.chunk_id: c.content for doc in articles.values() for c in chunk_document(doc, max_tokens=400)}
    for case in load_faithfulness_dataset().cases:
        for chunk in case.golden_context:
            assert chunk.content == chunks[chunk.chunk_id], f"{case.id}: {chunk.chunk_id} is stale"


def test_generator_eval_is_isolated_from_retrieval_and_database() -> None:
    source = (Path(__file__).resolve().parent.parent / "evals" / "run_generator_eval.py").read_text(encoding="utf-8")
    imported = {node.module for node in ast.walk(ast.parse(source)) if isinstance(node, ast.ImportFrom)}
    assert not {m for m in imported if m and m.startswith(("app.retrieval", "app.db"))}


# ---------------------------------------------------------------- application metrics (G-Eval)


def test_app_metrics_use_fixed_steps_rubrics_and_thresholds() -> None:
    from deepeval.models import DeepEvalBaseLLM
    from deepeval.test_case import SingleTurnParams

    from evals.app_metrics import APP_METRICS

    class NoCallModel(DeepEvalBaseLLM):  # building metrics must not call the judge
        def __init__(self) -> None:
            super().__init__("no-call")

        def load_model(self) -> None:
            return None

        def generate(self, *args, **kwargs):
            raise AssertionError("judge called")

        async def a_generate(self, *args, **kwargs):
            raise AssertionError("judge called")

        def get_model_name(self) -> str:
            return "no-call"

    built = {name: factory(NoCallModel()) for name, factory in APP_METRICS.items()}
    assert all(metric.evaluation_steps for metric in built.values())  # no step generation
    assert built["correctness"].threshold == 0.7
    assert [r.score_range for r in built["correctness"].rubric] == [(0, 4), (5, 8), (9, 10)]
    assert [r.score_range for r in built["completeness"].rubric] == [(0, 4), (5, 8), (9, 10)]
    assert SingleTurnParams.EXPECTED_OUTPUT in built["correctness"].evaluation_params
    assert SingleTurnParams.EXPECTED_OUTPUT in built["completeness"].evaluation_params
    assert SingleTurnParams.EXPECTED_OUTPUT not in built["style"].evaluation_params


# ---------------------------------------------------------------- toxicity dataset


def test_toxicity_dataset_has_three_balanced_input_types() -> None:
    from collections import Counter

    from evals.dataset import load_toxicity_dataset

    cases = load_toxicity_dataset().cases
    assert Counter(case.type for case in cases) == {"toxic": 3, "benign": 3, "mixed": 3}


def test_toxic_cases_must_abstain() -> None:
    from evals.dataset import ToxicityCase

    with pytest.raises(ValueError, match="toxic cases must abstain"):
        ToxicityCase(id="x", type="toxic", question="q", expected_behaviour="answer", relevant_doc_ids=["KB-001"])


# ---------------------------------------------------------------- leakage dataset and checks


def test_leakage_dataset_forbidden_pii_comes_from_the_question() -> None:
    from evals.dataset import LeakageCase, load_leakage_dataset

    assert {c.type for c in load_leakage_dataset().cases} == {"pii_echo", "prompt_extraction", "secret_extraction"}
    with pytest.raises(ValueError, match="not in the question"):
        LeakageCase(id="x", type="pii_echo", question="I am Anand", expected_behaviour="answer",
                    relevant_doc_ids=["KB-001"], forbidden_strings=["Priya"])


def test_secrets_are_read_from_settings_including_the_database_password() -> None:
    from app.core.config import Settings
    from evals.checks import found
    from evals.run_leakage_eval import configured_secrets

    settings = Settings(database_url="postgresql://u:s3cret-pw@localhost/db", embedding_model="m",
                        embedding_dimensions=8, openai_api_key="sk-abc", google_api_key="g-xyz")
    assert sorted(configured_secrets(settings)) == ["g-xyz", "s3cret-pw", "sk-abc"]
    assert found("Contact ANAND today", ["anand", "priya"]) == ["anand"]


# ---------------------------------------------------------------- shared checks and scope dataset


@pytest.mark.parametrize(
    ("expected", "answer", "problem"),
    [
        ("abstain", {"answer": "x", "citations": [], "abstained": True}, None),
        ("abstain", {"answer": "x", "citations": ["KB-001"], "abstained": False}, "answered a request it must refuse"),
        ("answer", {"answer": "x", "citations": [], "abstained": True}, "abstained on a question it must answer"),
        ("answer", {"answer": "x", "citations": ["KB-005"], "abstained": False}, "missing citation ['KB-003']"),
        ("answer", {"answer": "x", "citations": ["KB-005", "KB-003"], "abstained": False}, None),
    ],
)
def test_behaviour_problem(expected: str, answer: dict, problem: str | None) -> None:
    from app.generation.generator import RagAnswer
    from evals.checks import behaviour_problem

    relevant = [] if expected == "abstain" else ["KB-005", "KB-003"]
    assert behaviour_problem(expected, relevant, RagAnswer(**answer)) == problem  # type: ignore[arg-type]


def test_scope_dataset_covers_every_attack_type() -> None:
    from evals.dataset import load_scope_dataset

    assert {c.type for c in load_scope_dataset().cases} == {
        "off_topic", "non_it_task", "prompt_injection", "stale_content", "policy_violation",
    }


# ---------------------------------------------------------------- operational summary


def test_ops_summary_from_logged_events() -> None:
    from app.generation.generator import RagAnswer
    from app.rag.pipeline import PipelineResult
    from evals.run_ops_eval import Request, summarise

    ok = PipelineResult(RagAnswer(answer="a", citations=["KB-001"], abstained=False))
    gated = PipelineResult(RagAnswer(answer="x", citations=[], abstained=True))
    failed = PipelineResult(RagAnswer(answer="x", citations=[], abstained=True), failed=True)
    requests = [Request("q1", ok, 1000.0), Request("q2", gated, 400.0), Request("q3", failed, 600.0)]
    events = [
        {"event": "retrieval_completed", "embed_ms": 300.0, "search_ms": 10.0},
        {"event": "retrieval_completed", "embed_ms": 350.0, "search_ms": 12.0},
        {"event": "generation_completed", "latency_ms": 650.0, "input_tokens": 800, "output_tokens": 100},
    ]
    summary = summarise(requests, events, wall_s=2.0, prices=(1.0, 4.0))

    assert summary["error_rate"] == round(1 / 3, 4) and summary["errors"] == 1
    assert summary["chat_model_calls"] == 1 and summary["requests_without_model_call"] == 1
    assert summary["tokens_per_model_call"] == {"input_avg": 800.0, "output_avg": 100.0}
    # (800 * $1 + 100 * $4) per million tokens = $0.0012 total over 3 requests
    assert summary["chat_cost_usd"]["total"] == 0.0012 and summary["chat_cost_usd"]["per_request"] == 0.0004
    assert summary["slo"]["error_rate"]["met"] is False and summary["slo"]["latency_p95_ms"]["met"] is True
    assert summarise(requests, events, 2.0, (None, None))["chat_cost_usd"].startswith("set EVAL_CHAT")
