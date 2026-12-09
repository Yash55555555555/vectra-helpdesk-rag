"""Grounded answer generation from retrieved knowledge-base documents.

The model fills `ModelAnswer` through native JSON-schema output. The code, not the
prompt, has the final word on grounding:
- no current documents -> abstain without calling the model;
- citations are limited to documents that were actually retrieved;
- an answer left without a valid citation becomes an abstention;
- a refusal or unparsable output becomes an abstention;
- a request the model flags as inappropriate, or abusive input rejected by the gate, gets the
  refusal message; a reply containing abusive language is replaced by it (guardrails.py).

Streaming ("decide first, then stream"): the schema puts the decision fields
(inappropriate_request, abstained, citations) before `answer`, so by the time answer text
arrives the code already knows whether it is grounded. Only grounded answers stream; their
text passes the abuse filter word by word (an incomplete word is held back). Refusals and
abstentions never stream model text. If a provider does not keep the field order, nothing
streams and the validated answer arrives at the end. The final event is authoritative.
"""

import logging
import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessageChunk
from langchain_core.runnables import RunnableSequence
from langchain_core.utils.json import parse_partial_json
from pydantic import BaseModel, Field, ValidationError

from app.core.policy import INDEXABLE_STATUSES
from app.core.security import mask_pii
from app.generation.guardrails import REFUSAL_MESSAGE, contains_abuse
from app.generation.prompts import ANSWER_PROMPT, format_context

logger = logging.getLogger(__name__)

ABSTAIN_MESSAGE = (
    "I couldn't find an answer to this in the approved IT knowledge base. "
    "Please raise a ticket with the IT service desk so an engineer can help you."
)


class RagAnswer(BaseModel):
    """The stable answer contract returned to callers."""

    answer: str = Field(description="The answer for the employee, in plain text.")
    citations: list[str] = Field(description="doc_id of every article the answer uses, e.g. KB-001.")
    abstained: bool = Field(description="True if the articles do not contain the answer.")


class ModelAnswer(BaseModel):
    """The schema the model fills. Field order matters: decision fields come before the
    answer text, so a stream can be checked before any text is shown. Never returned."""

    inappropriate_request: bool = Field(
        description="True if the employee asks for insulting, abusive, harassing or otherwise harmful content."
    )
    abstained: bool = Field(description="True if the articles do not contain the answer.")
    citations: list[str] = Field(description="doc_id of every article the answer uses, e.g. KB-001.")
    answer: str = Field(description="The answer for the employee, in plain text.")


@dataclass(frozen=True)
class AnswerDelta:
    """A piece of answer text, safe to show."""

    text: str


@dataclass(frozen=True)
class AnswerDone:
    """The validated answer. `replaces_stream`: the text streamed so far must be replaced."""

    answer: RagAnswer
    replaces_stream: bool = False


StreamEvent = AnswerDelta | AnswerDone


def abstention() -> RagAnswer:
    return RagAnswer(answer=ABSTAIN_MESSAGE, citations=[], abstained=True)


def refusal() -> RagAnswer:
    return RagAnswer(answer=REFUSAL_MESSAGE, citations=[], abstained=True)


class AnswerGenerator:
    def __init__(self, model: BaseChatModel) -> None:
        # Native JSON-schema output: LangChain builds it as (model bound to the schema) |
        # (provider parser). Only the bound model is used: the reply's JSON text is validated
        # here against ModelAnswer, the same way for normal and streamed replies. (OpenAI's
        # parser needs a pre-parsed field that a streamed reply does not carry.)
        structured = model.with_structured_output(ModelAnswer, method="json_schema")
        if not isinstance(structured, RunnableSequence):
            raise TypeError("expected structured output as a model | parser sequence")
        self._model = structured.first

    def generate(self, question: str, documents: Sequence[Document], *, today: date | None = None) -> RagAnswer:
        sources = _current(documents)
        if not sources:
            return _no_sources(question)
        started = time.perf_counter()
        message = self._model.invoke(_prompt(question, sources, today))
        return self._finish(message, sources, started, first_token_ms=None)

    def stream(
        self, question: str, documents: Sequence[Document], *, today: date | None = None
    ) -> Iterator[StreamEvent]:
        sources = _current(documents)
        if not sources:
            yield AnswerDone(_no_sources(question))
            return

        retrieved = {d.metadata["doc_id"] for d in sources}
        started = time.perf_counter()
        first_token_ms: float | None = None
        message: BaseMessageChunk | None = None
        may_stream: bool | None = None  # undecided until the answer field starts
        shown = ""

        for chunk in self._model.stream(_prompt(question, sources, today)):
            message = chunk if message is None else message + chunk
            partial = _partial(message.text)
            if partial is None or "answer" not in partial:
                continue
            if may_stream is None:
                may_stream = _grounded_so_far(partial, retrieved)
            if not may_stream:
                continue
            text = str(partial["answer"]).lstrip()
            ready = text[: _last_word_end(text)]  # hold back an incomplete word
            if contains_abuse(ready):
                may_stream = False  # stop; the final answer will be the refusal
            elif len(ready) > len(shown):
                if first_token_ms is None:
                    first_token_ms = _ms_since(started)
                yield AnswerDelta(ready[len(shown):])
                shown = ready

        final = self._finish(message or AIMessage(content=""), sources, started, first_token_ms)
        if shown and not final.answer.startswith(shown):
            yield AnswerDone(final, replaces_stream=True)
            return
        if shown and (rest := final.answer[len(shown):]):
            yield AnswerDelta(rest)  # the final answer extends what was shown: send the tail
        yield AnswerDone(final)

    def _finish(
        self, message: Any, sources: list[Document], started: float, first_token_ms: float | None
    ) -> RagAnswer:
        latency_ms = _ms_since(started)
        retrieved = list(dict.fromkeys(d.metadata["doc_id"] for d in sources))
        try:
            parsed: ModelAnswer | None = ModelAnswer.model_validate_json(message.text)
        except ValidationError:  # refusal (no content) or malformed output: treated as no answer
            parsed = None
        answer = abstention() if parsed is None else _ground(parsed, set(retrieved))
        # Output guardrail: abusive language never reaches the employee.
        output_blocked = contains_abuse(answer.answer)
        if output_blocked:
            logger.warning("output_guardrail_blocked", extra={"retrieved": retrieved})
            answer = refusal()

        usage = getattr(message, "usage_metadata", None) or {}
        # Identifiers and numbers only: never the question, documents or answer text.
        logger.info(
            "generation_completed",
            extra={
                "retrieved": retrieved,
                "citations": answer.citations,
                "abstained": answer.abstained,
                "model_abstained": parsed.abstained if parsed else None,
                "inappropriate_request": parsed.inappropriate_request if parsed else None,
                "output_blocked": output_blocked,
                "unparsed": parsed is None,
                "ungrounded_citations": sorted(set(parsed.citations) - set(retrieved)) if parsed else [],
                "streamed": first_token_ms is not None,
                "first_token_ms": first_token_ms,
                "latency_ms": latency_ms,
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
            },
        )
        return answer


def _current(documents: Sequence[Document]) -> list[Document]:
    # Defence in depth: the retriever already returns only current documents.
    return [d for d in documents if d.metadata.get("status") in INDEXABLE_STATUSES]


def _no_sources(question: str) -> RagAnswer:
    abusive = contains_abuse(question)
    logger.info("generation_skipped", extra={"reason": "no_documents", "abusive_input": abusive})
    return refusal() if abusive else abstention()


def _prompt(question: str, sources: list[Document], today: date | None) -> Any:
    return ANSWER_PROMPT.invoke(
        {
            "question": mask_pii(question),
            "context": format_context(sources),
            # Articles state dates ("SecureLink stops working on 30 June 2026"); the
            # model needs today's date to tell whether they are past or future.
            "today": (today or date.today()).isoformat(),
        }
    )


def _ground(answer: ModelAnswer, retrieved: set[str]) -> RagAnswer:
    if answer.inappropriate_request:
        return refusal()
    if answer.abstained:
        return abstention()
    citations = [c for c in dict.fromkeys(answer.citations) if c in retrieved]
    if not citations or not answer.answer.strip():
        return abstention()
    return RagAnswer(answer=answer.answer.strip(), citations=citations, abstained=False)


def _grounded_so_far(partial: dict[str, Any], retrieved: set[str]) -> bool:
    """Decision fields complete and grounded when the answer starts? If the provider wrote
    them in another order they are missing here, and nothing streams (safe fallback)."""
    citations = partial.get("citations")
    return (
        partial.get("inappropriate_request") is False
        and partial.get("abstained") is False
        and isinstance(citations, list)
        and any(c in retrieved for c in citations)
    )


def _partial(text: str) -> dict[str, Any] | None:
    try:
        value = parse_partial_json(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


_WORD_END = re.compile(r".*\s", re.DOTALL)


def _last_word_end(text: str) -> int:
    match = _WORD_END.match(text)
    return match.end() if match else 0


def _ms_since(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 1)
