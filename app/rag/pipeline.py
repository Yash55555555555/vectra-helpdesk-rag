"""The RAG pipeline: the core business function of the helpdesk.

    question -> retriever -> generator -> {"answer": str, "citations": list[str], "abstained": bool}

The contract never changes shape. An invalid question (empty, too long) is the caller's
error and raises InvalidQuestionError. Any other failure (provider timeout, no credits,
database down) is logged server-side with its stack trace and the employee gets a safe
"temporarily unavailable" answer with abstained=True: no internal details are exposed.
"""

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from app.core.config import Settings
from app.core.llm import build_chat_model, build_embeddings
from app.db.session import get_session_factory
from app.generation.generator import AnswerGenerator, RagAnswer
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


class RagPipeline:
    def __init__(self, retriever: BaseRetriever, generator: AnswerGenerator) -> None:
        self._retriever = retriever
        self._generator = generator

    def answer_question(self, question: str) -> dict[str, Any]:
        """The core business function: returns exactly answer, citations, abstained."""
        return self.run(question).answer.model_dump()

    def run(self, question: str) -> PipelineResult:
        """Like answer_question, but also returns the retrieved documents (for evaluation)."""
        question = question.strip()
        if not question:
            raise InvalidQuestionError("question is empty")
        if len(question) > MAX_QUERY_CHARS:
            raise InvalidQuestionError(f"question is longer than {MAX_QUERY_CHARS} characters")

        started = time.perf_counter()
        stage = "retrieval"
        try:
            documents = self._retriever.invoke(question)
            stage = "generation"
            answer = self._generator.generate(question, documents)
        except Exception:
            # The boundary of the core function: nothing internal reaches the employee.
            logger.exception("rag_failed", extra={"stage": stage, "latency_ms": _ms_since(started)})
            return PipelineResult(
                RagAnswer(answer=UNAVAILABLE_MESSAGE, citations=[], abstained=True), failed=True
            )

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


def build_pipeline(settings: Settings) -> RagPipeline:
    retriever = build_retriever(settings, get_session_factory(), build_embeddings(settings))
    return RagPipeline(retriever, AnswerGenerator(build_chat_model(settings)))


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
