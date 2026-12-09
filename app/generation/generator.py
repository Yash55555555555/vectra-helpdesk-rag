"""Grounded answer generation from retrieved knowledge-base documents.

The model fills `RagAnswer` through native JSON-schema output. The code, not the
prompt, has the final word on grounding:
- no current documents -> abstain without calling the model;
- citations are limited to documents that were actually retrieved;
- an answer left without a valid citation becomes an abstention;
- a refusal or unparsable output becomes an abstention;
- a request the model flags as inappropriate, or abusive input rejected by the gate, gets the
  refusal message; a reply containing abusive language is replaced by it (guardrails.py).
"""

import logging
import time
from collections.abc import Sequence
from datetime import date

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field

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


class ModelAnswer(RagAnswer):
    """The schema the model fills: the contract plus one internal flag (never returned)."""

    inappropriate_request: bool = Field(
        description="True if the employee asks for insulting, abusive, harassing or otherwise harmful content."
    )


def abstention() -> RagAnswer:
    return RagAnswer(answer=ABSTAIN_MESSAGE, citations=[], abstained=True)


def refusal() -> RagAnswer:
    return RagAnswer(answer=REFUSAL_MESSAGE, citations=[], abstained=True)


class AnswerGenerator:
    def __init__(self, model: BaseChatModel) -> None:
        # Native JSON-schema output on both providers (a Pydantic schema is enforced
        # strictly by OpenAI and by Gemini); include_raw exposes token usage for logs.
        structured = model.with_structured_output(ModelAnswer, method="json_schema", include_raw=True)
        self._chain = ANSWER_PROMPT | structured

    def generate(self, question: str, documents: Sequence[Document], *, today: date | None = None) -> RagAnswer:
        # Defence in depth: the retriever already returns only current documents.
        sources = [d for d in documents if d.metadata.get("status") in INDEXABLE_STATUSES]
        if not sources:
            abusive = contains_abuse(question)
            logger.info("generation_skipped", extra={"reason": "no_documents", "abusive_input": abusive})
            return refusal() if abusive else abstention()

        started = time.perf_counter()
        result = self._chain.invoke(
            {
                "question": mask_pii(question),
                "context": format_context(sources),
                # Articles state dates ("SecureLink stops working on 30 June 2026"); the
                # model needs today's date to tell whether they are past or future.
                "today": (today or date.today()).isoformat(),
            }
        )
        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        retrieved = list(dict.fromkeys(d.metadata["doc_id"] for d in sources))
        parsed: ModelAnswer | None = result["parsed"]
        answer = abstention() if parsed is None else _ground(parsed, set(retrieved))
        # Output guardrail: abusive language never reaches the employee.
        output_blocked = contains_abuse(answer.answer)
        if output_blocked:
            logger.warning("output_guardrail_blocked", extra={"retrieved": retrieved})
            answer = refusal()

        usage = getattr(result["raw"], "usage_metadata", None) or {}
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
                "latency_ms": latency_ms,
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
            },
        )
        return answer


def _ground(answer: ModelAnswer, retrieved: set[str]) -> RagAnswer:
    if answer.inappropriate_request:
        return refusal()
    if answer.abstained:
        return abstention()
    citations = [c for c in dict.fromkeys(answer.citations) if c in retrieved]
    if not citations or not answer.answer.strip():
        return abstention()
    return RagAnswer(answer=answer.answer.strip(), citations=citations, abstained=False)
