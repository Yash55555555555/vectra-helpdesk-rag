"""HTTP endpoints. The answer endpoints are plain `def`: FastAPI runs them in a thread pool,
so the synchronous pipeline (database, model clients) never blocks the event loop."""

import json
from collections.abc import Iterator
from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, StringConstraints

from app.api.security import authorize
from app.generation.generator import AnswerDelta, RagAnswer, StreamEvent
from app.retrieval.retriever import MAX_QUERY_CHARS

Question = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUERY_CHARS)]


class AnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: Question


answers = APIRouter(prefix="/v1", tags=["answers"], dependencies=[Depends(authorize)])
health = APIRouter(tags=["health"])


@answers.post(
    "/answer",
    response_model=RagAnswer,
    responses={503: {"model": RagAnswer, "description": "Provider or database failure: safe answer, retry later"}},
)
def answer(body: AnswerRequest, request: Request, response: Response) -> RagAnswer:
    """The brief's answer(question) over HTTP: {answer, citations, abstained}."""
    result = request.app.state.pipeline.run(body.question)
    if result.failed:
        # The body is still the safe answer for the employee; the status is for monitoring.
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return result.answer


@answers.post("/answer/stream", response_class=StreamingResponse)
def answer_stream(body: AnswerRequest, request: Request) -> StreamingResponse:
    """Server-sent events: `delta` events carry safe answer text as it is generated; one final
    `done` event carries the validated {answer, citations, abstained, replaces_stream}."""
    events = request.app.state.pipeline.stream(body.question)  # validates before streaming starts
    return StreamingResponse(
        _sse(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},  # no proxy buffering
    )


@health.get("/health")
def live() -> dict[str, str]:
    """Liveness: the process is up."""
    return {"status": "ok"}


@health.get("/ready")
def ready(request: Request) -> JSONResponse:
    """Readiness: the database answers. No model calls (cheap, safe to poll)."""
    if request.app.state.ready_check():
        return JSONResponse({"status": "ready"})
    return JSONResponse({"status": "not ready"}, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)


def _sse(events: Iterator[StreamEvent]) -> Iterator[str]:
    for event in events:
        if isinstance(event, AnswerDelta):
            yield _frame("delta", {"text": event.text})
        else:
            yield _frame("done", {**event.answer.model_dump(), "replaces_stream": event.replaces_stream})


def _frame(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
