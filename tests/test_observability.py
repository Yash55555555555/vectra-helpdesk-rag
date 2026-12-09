"""LangSmith tracing tests (offline: a mock client captures what would be sent; no network)."""

import os
from unittest.mock import MagicMock

import pytest
from langsmith import Client
from langsmith.run_helpers import tracing_context

from app.core.config import Settings
from app.core.llm import MissingConfigurationError
from app.core.logging import request_id_var
from app.core.observability import configure_tracing
from app.rag.pipeline import RagPipeline
from tests.test_pipeline import DOC, FakeGenerator, FakeRetriever

QUESTION = "I am anand.sharma@vectralogistics.example, +91 9876543210, VX12345: my account is locked"
RAW_PII = ("anand.sharma", "9876543210", "VX12345")


def _traced_runs(call) -> list[tuple[str, dict]]:
    """Run `call` with tracing on; return every (create_run | update_run, payload) to be sent."""
    client = MagicMock(spec=Client)
    client.tracing_queue = None  # send synchronously through create_run / update_run
    with tracing_context(enabled=True, client=client):
        call(RagPipeline(FakeRetriever(documents=[DOC], queries=[]), FakeGenerator()))  # type: ignore[arg-type]
    return [(c[0], c.kwargs) for c in client.method_calls if c[0] in ("create_run", "update_run")]


@pytest.mark.parametrize("call", [lambda p: p.run(QUESTION), lambda p: list(p.stream(QUESTION))], ids=["run", "stream"])
def test_traces_hold_only_the_masked_question(call) -> None:
    runs = _traced_runs(call)
    sent = " ".join(str(payload) for _, payload in runs)
    assert not any(pii in sent for pii in RAW_PII)
    assert "[EMAIL]" in sent and "[PHONE]" in sent and "[EMPLOYEE_ID]" in sent
    # The retriever is traced as a child of the pipeline run (one trace per question).
    names = {payload.get("name") for _, payload in runs}
    assert names >= {"FakeRetriever"} and names & {"rag_answer", "rag_answer_stream"}


def test_trace_output_is_the_contract_and_links_the_request_id() -> None:
    token = request_id_var.set("req-77")
    try:
        runs = _traced_runs(lambda p: p.run(QUESTION))
    finally:
        request_id_var.reset(token)
    [root_start] = [r for method, r in runs if method == "create_run" and r["name"] == "rag_answer"]
    assert root_start["extra"]["metadata"]["request_id"] == "req-77"
    [root_end] = [r for method, r in runs if method == "update_run" and r["name"] == "rag_answer"]
    assert root_end["outputs"] == {"answer": "Wait 30 minutes.", "citations": ["KB-001"], "abstained": False,
                                   "retrieved": ["KB-001"], "failed": False}


def _settings(**values) -> Settings:
    return Settings(database_url="postgresql://u:p@localhost/db", embedding_model="m", embedding_dimensions=8, **values)


def test_tracing_is_off_unless_enabled(monkeypatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    configure_tracing(_settings(langsmith_tracing=False))
    assert os.environ["LANGSMITH_TRACING"] == "false"


def test_tracing_needs_an_api_key_and_sets_the_environment(monkeypatch) -> None:
    for name in ("LANGSMITH_TRACING", "LANGSMITH_API_KEY", "LANGSMITH_PROJECT"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(MissingConfigurationError, match="LANGSMITH_API_KEY"):
        configure_tracing(_settings(langsmith_tracing=True))
    configure_tracing(_settings(langsmith_tracing=True, langsmith_api_key="ls-key", langsmith_project="p"))
    assert (os.environ["LANGSMITH_TRACING"], os.environ["LANGSMITH_API_KEY"], os.environ["LANGSMITH_PROJECT"]) == (
        "true", "ls-key", "p",
    )
