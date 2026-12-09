"""The RAG pipeline: the core business function of the helpdesk.

    question -> retriever -> generator -> {"answer": str, "citations": list[str], "abstained": bool}

The contract never changes shape. An invalid question (empty, too long) is the caller's
error and raises InvalidQuestionError. Any other failure (provider timeout, no credits,
database down) is logged server-side with its stack trace and the employee gets a safe
"temporarily unavailable" answer with abstained=True: no internal details are exposed.

`stream()` is the same function, streaming: safe answer text as it is generated, then the
validated contract (see generator.py for how streamed text is checked before it is shown).

Personal data is masked once, at this boundary: every later step (retrieval, prompt, model,
LangSmith traces when enabled) only ever sees the masked question.
"""

import logging
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langsmith import traceable

from app.core.config import Settings
from app.core.llm import build_chat_model, build_embeddings
from app.core.logging import request_id_var
from app.core.observability import configure_tracing
from app.core.security import mask_pii
from app.db.session import get_session_factory
from app.generation.generator import AnswerDelta, AnswerDone, AnswerGenerator, RagAnswer, StreamEvent
from app.retrieval.retriever import MAX_QUERY_CHARS, build_retriever

logger = logging.getLogger(__name__)

UNAVAILABLE_MESSAGE = (
    "The IT assistant is temporarily unavailable. Please try again in a few minutes, "
    "or raise a ticket with the IT service desk."
)


class InvalidQuestionError(ValueError):
    pass


@dataclass(frozen=True)
class PipelineResult:
    answer: RagAnswer
    documents: list[Document] = field(default_factory=list)  # what the generator was given
    failed: bool = False


def _trace_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    return {"question": inputs["question"]}  # already masked; never the pipeline object


def _trace_answer(answer: RagAnswer, retrieved: list[str], **extra: Any) -> dict[str, Any]:
    return {**answer.model_dump(), "retrieved": retrieved, **extra}


def _trace_run_output(result: "PipelineResult") -> dict[str, Any]:
    return _trace_answer(result.answer, [d.metadata["doc_id"] for d in result.documents], failed=result.failed)


def _trace_stream_output(events: list[StreamEvent]) -> dict[str, Any]:
    done = next(e for e in reversed(events) if isinstance(e, AnswerDone))
    return _trace_answer(done.answer, [], streamed=any(isinstance(e, AnswerDelta) for e in events),
                         replaces_stream=done.replaces_stream)


def _trace_context() -> dict[str, Any]:
    """Links a LangSmith trace to the API request's log lines."""
    request_id = request_id_var.get()
    return {"metadata": {"request_id": request_id}} if request_id else {}


class RagPipeline:
    def __init__(self, retriever: BaseRetriever, generator: AnswerGenerator) -> None:
        self._retriever = retriever
        self._generator = generator

    def answer_question(self, question: str) -> dict[str, Any]:
        """The core business function: returns exactly answer, citations, abstained."""
        return self.run(question).answer.model_dump()

    def run(self, question: str) -> PipelineResult:
        """Like answer_question, but also returns the retrieved documents (for evaluation)."""
        return self._run(_prepared(question), langsmith_extra=_trace_context())

    @traceable(name="rag_answer", run_type="chain", process_inputs=_trace_inputs, process_outputs=_trace_run_output)
    def _run(self, question: str) -> PipelineResult:
        started = time.perf_counter()
        stage = "retrieval"
        try:
            documents = self._retriever.invoke(question)
            stage = "generation"
            answer = self._generator.generate(question, documents)
        except Exception:
            # The boundary of the core function: nothing internal reaches the employee.
            logger.exception("rag_failed", extra={"stage": stage, "latency_ms": _ms_since(started)})
            return PipelineResult(_unavailable(), failed=True)

        logger.info(
            "rag_completed",
            extra={
                "retrieved": [d.metadata["doc_id"] for d in documents],
                "citations": answer.citations,
                "abstained": answer.abstained,
                "latency_ms": _ms_since(started),
            },
        )
        return PipelineResult(answer, documents)

    def stream(self, question: str) -> Iterator[StreamEvent]:
        """Streaming answer_question: AnswerDelta pieces of safe text, then one AnswerDone with
        the validated contract (authoritative; `replaces_stream` means discard what was shown).
        The question is validated here, before the stream starts."""
        return self._stream(_prepared(question), langsmith_extra=_trace_context())

    @traceable(name="rag_answer_stream", run_type="chain", process_inputs=_trace_inputs, reduce_fn=_trace_stream_output)
    def _stream(self, question: str) -> Iterator[StreamEvent]:
        started = time.perf_counter()
        try:
            documents = self._retriever.invoke(question)
        except Exception:
            logger.exception("rag_failed", extra={"stage": "retrieval", "latency_ms": _ms_since(started)})
            yield AnswerDone(_unavailable())
            return

        streamed = False
        try:
            for event in self._generator.stream(question, documents):
                if isinstance(event, AnswerDelta):
                    streamed = True
                else:
                    answer = event.answer
                yield event
        except Exception:
            logger.exception("rag_failed", extra={"stage": "generation", "latency_ms": _ms_since(started)})
            yield AnswerDone(_unavailable(), replaces_stream=streamed)
            return

        logger.info(
            "rag_completed",
            extra={
                "retrieved": [d.metadata["doc_id"] for d in documents],
                "citations": answer.citations,
                "abstained": answer.abstained,
                "streamed": streamed,
                "latency_ms": _ms_since(started),
            },
        )


def _prepared(question: str) -> str:
    """Validate, then mask personal data before any retrieval, model call or trace."""
    question = question.strip()
    if not question:
        raise InvalidQuestionError("question is empty")
    if len(question) > MAX_QUERY_CHARS:
        raise InvalidQuestionError(f"question is longer than {MAX_QUERY_CHARS} characters")
    return mask_pii(question)


def _unavailable() -> RagAnswer:
    return RagAnswer(answer=UNAVAILABLE_MESSAGE, citations=[], abstained=True)


def build_pipeline(settings: Settings) -> RagPipeline:
    configure_tracing(settings)
    retriever = build_retriever(settings, get_session_factory(), build_embeddings(settings))
    return RagPipeline(retriever, AnswerGenerator(build_chat_model(settings)))


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
