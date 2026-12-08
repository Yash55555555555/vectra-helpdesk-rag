"""Tests for the evaluation metrics and the golden dataset itself."""

from datetime import date

import pytest

from app.core.policy import exclusion_reason
from app.ingestion.parser import parse_markdown_file
from evals import metrics
from evals.dataset import GoldenCase, load_dataset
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
