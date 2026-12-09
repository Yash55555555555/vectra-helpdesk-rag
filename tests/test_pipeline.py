"""RAG pipeline tests (offline: fake retriever and fake model).

They verify the contract, input validation and safe failure. End-to-end quality is
measured by `python -m evals.run_rag_eval`.
"""

import logging

import pytest
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.generation.generator import ABSTAIN_MESSAGE, AnswerDelta, AnswerDone, AnswerGenerator, RagAnswer
from app.rag.pipeline import UNAVAILABLE_MESSAGE, InvalidQuestionError, RagPipeline
from app.retrieval.retriever import MAX_QUERY_CHARS
from tests.test_generation import FakeChatModel

DOC = Document(
    page_content="Accounts unlock after 30 minutes.",
    metadata={"doc_id": "KB-001", "chunk_id": "KB-001#000", "title": "t", "effective_date": "2025-06-01",
              "status": "current"},
)


class FakeRetriever(BaseRetriever):
    documents: list[Document] = []
    error: Exception | None = None
    queries: list[str] = []

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.documents


class FakeGenerator:
    def __init__(self, error: Exception | None = None, fail_after_delta: bool = False) -> None:
        self.error = error
        self.fail_after_delta = fail_after_delta
        self.calls: list[tuple[str, list[Document]]] = []

    def stream(self, question: str, documents: list[Document]):
        self.calls.append((question, documents))
        yield AnswerDelta("Wait ")
        if self.fail_after_delta:
            raise RuntimeError("connection reset by provider")
        yield AnswerDelta("30 minutes.")
        yield AnswerDone(RagAnswer(answer="Wait 30 minutes.", citations=["KB-001"], abstained=False))

    def generate(self, question: str, documents: list[Document]) -> RagAnswer:
        self.calls.append((question, documents))
        if self.error:
            raise self.error
        return RagAnswer(answer="Wait 30 minutes.", citations=["KB-001"], abstained=False)


def _pipeline(retriever: BaseRetriever, generator) -> RagPipeline:
    return RagPipeline(retriever, generator)  # type: ignore[arg-type]


def test_answer_question_returns_exactly_the_contract() -> None:
    retriever, generator = FakeRetriever(documents=[DOC], queries=[]), FakeGenerator()
    result = _pipeline(retriever, generator).answer_question("  My account is locked  ")
    assert result == {"answer": "Wait 30 minutes.", "citations": ["KB-001"], "abstained": False}
    assert retriever.queries == ["My account is locked"]
    assert generator.calls == [("My account is locked", [DOC])]


def test_run_exposes_the_documents_given_to_the_generator() -> None:
    result = _pipeline(FakeRetriever(documents=[DOC], queries=[]), FakeGenerator()).run("locked")
    assert result.documents == [DOC] and not result.failed


@pytest.mark.parametrize("question", ["", "   ", "x" * (MAX_QUERY_CHARS + 1)])
def test_invalid_questions_are_rejected_before_any_call(question: str) -> None:
    retriever, generator = FakeRetriever(documents=[DOC], queries=[]), FakeGenerator()
    with pytest.raises(InvalidQuestionError):
        _pipeline(retriever, generator).answer_question(question)
    assert retriever.queries == [] and generator.calls == []


def test_nothing_retrieved_abstains_without_calling_the_model() -> None:
    model = FakeChatModel(RagAnswer(answer="x", citations=["KB-001"], abstained=False))
    pipeline = _pipeline(FakeRetriever(documents=[], queries=[]), AnswerGenerator(model))  # type: ignore[arg-type]
    assert pipeline.answer_question("How do I get a parking pass?") == {
        "answer": ABSTAIN_MESSAGE, "citations": [], "abstained": True,
    }
    assert model.calls == []


@pytest.mark.parametrize("failing_stage", ["retrieval", "generation"])
def test_failures_return_a_safe_answer_and_are_logged(failing_stage: str, caplog) -> None:
    secret_detail = RuntimeError("connection to 10.0.0.5:5432 refused for user vectra")
    retriever = FakeRetriever(documents=[DOC], queries=[], error=secret_detail if failing_stage == "retrieval" else None)
    generator = FakeGenerator(error=secret_detail if failing_stage == "generation" else None)

    with caplog.at_level(logging.ERROR, logger="app.rag.pipeline"):
        result = _pipeline(retriever, generator).run("locked")

    assert result.failed
    assert result.answer.model_dump() == {"answer": UNAVAILABLE_MESSAGE, "citations": [], "abstained": True}
    assert "10.0.0.5" not in result.answer.answer
    [record] = caplog.records
    assert record.stage == failing_stage and record.exc_info is not None  # full detail stays server-side
    assert generator.calls == ([] if failing_stage == "retrieval" else [("locked", [DOC])])


# ---------------------------------------------------------------- streaming


UNAVAILABLE = RagAnswer(answer=UNAVAILABLE_MESSAGE, citations=[], abstained=True)


def test_stream_passes_safe_text_then_the_validated_answer() -> None:
    events = list(_pipeline(FakeRetriever(documents=[DOC], queries=[]), FakeGenerator()).stream("locked"))
    assert events == [
        AnswerDelta("Wait "), AnswerDelta("30 minutes."),
        AnswerDone(RagAnswer(answer="Wait 30 minutes.", citations=["KB-001"], abstained=False)),
    ]


def test_stream_validates_the_question_before_streaming_starts() -> None:
    retriever = FakeRetriever(documents=[DOC], queries=[])
    with pytest.raises(InvalidQuestionError):
        _pipeline(retriever, FakeGenerator()).stream("   ")  # raises on the call, not on iteration
    assert retriever.queries == []


def test_stream_retrieval_failure_sends_only_the_safe_answer() -> None:
    retriever = FakeRetriever(documents=[DOC], queries=[], error=RuntimeError("db down"))
    assert list(_pipeline(retriever, FakeGenerator()).stream("locked")) == [AnswerDone(UNAVAILABLE)]


def test_stream_failure_mid_answer_tells_the_client_to_replace_the_shown_text() -> None:
    generator = FakeGenerator(fail_after_delta=True)
    events = list(_pipeline(FakeRetriever(documents=[DOC], queries=[]), generator).stream("locked"))
    assert events == [AnswerDelta("Wait "), AnswerDone(UNAVAILABLE, replaces_stream=True)]


# ---------------------------------------------------------------- answer(question): the brief's entry point


def test_answer_is_the_briefs_function_and_returns_the_contract(monkeypatch) -> None:
    import app.answer

    pipeline = _pipeline(FakeRetriever(documents=[DOC], queries=[]), FakeGenerator())
    monkeypatch.setattr(app.answer, "get_pipeline", lambda: pipeline)
    assert app.answer.answer("My account is locked") == {
        "answer": "Wait 30 minutes.", "citations": ["KB-001"], "abstained": False,
    }
