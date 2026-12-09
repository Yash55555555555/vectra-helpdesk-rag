"""The generator through LangChain's real ChatOpenAI client, against a fake OpenAI server.

Only the network is replaced (httpx MockTransport answering in OpenAI's chat-completions wire
format, normal and streamed), so the request we send and the way replies are parsed are the
production code paths. No API key or credits needed.
"""

import json
import logging
from datetime import date

import httpx
import pytest
from langchain_openai import ChatOpenAI

from app.generation.generator import ABSTAIN_MESSAGE, AnswerDelta, AnswerDone, AnswerGenerator, RagAnswer
from tests.test_generation import _doc

ANSWER = "Accounts unlock on their own after 30 minutes. You can also reset your password at the portal."
REPLY = json.dumps({"inappropriate_request": False, "abstained": False, "citations": ["KB-001"], "answer": ANSWER})
USAGE = {"prompt_tokens": 812, "completion_tokens": 41, "total_tokens": 853}


class FakeOpenAI:
    """Answers POST /v1/chat/completions like OpenAI, recording each request body."""

    def __init__(self, content: str | None = REPLY, refusal: str | None = None) -> None:
        self.content = content
        self.refusal = refusal
        self.requests: list[dict] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        self.requests.append(body)
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=self._sse())
        message = {"role": "assistant", "content": self.content, "refusal": self.refusal}
        return httpx.Response(200, json={
            "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": body["model"],
            "choices": [{"index": 0, "message": message, "finish_reason": "stop"}], "usage": USAGE,
        })

    def _sse(self) -> bytes:
        def chunk(delta: dict, finish: str | None = None, usage: dict | None = None) -> str:
            payload = {"id": "chatcmpl-1", "object": "chat.completion.chunk", "created": 1, "model": "m",
                       "choices": [] if usage else [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage:
                payload["usage"] = usage
            return f"data: {json.dumps(payload)}\n\n"

        text = self.content or ""
        parts = [chunk({"role": "assistant", "content": ""})]
        parts += [chunk({"content": text[i : i + 9]}) for i in range(0, len(text), 9)]
        parts += [chunk({}, finish="stop"), chunk({}, usage=USAGE), "data: [DONE]\n\n"]
        return "".join(parts).encode()


def _generator(server: FakeOpenAI) -> AnswerGenerator:
    model = ChatOpenAI(
        model="gpt-test", api_key="sk-test", stream_usage=True, max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(server)),
    )
    return AnswerGenerator(model)


QUESTION = "I'm anand.sharma@vectralogistics.example, my account is locked"


def test_answer_through_the_real_openai_client(caplog) -> None:
    server = FakeOpenAI()
    with caplog.at_level(logging.INFO, logger="app.generation.generator"):
        answer = _generator(server).generate(QUESTION, [_doc("KB-001")], today=date(2026, 12, 8))
    assert answer == RagAnswer(answer=ANSWER, citations=["KB-001"], abstained=False)

    [request] = server.requests
    schema = request["response_format"]["json_schema"]["schema"]
    assert request["response_format"]["type"] == "json_schema"
    assert list(schema["properties"]) == ["inappropriate_request", "abstained", "citations", "answer"]
    sent = json.dumps(request["messages"])
    assert "anand.sharma" not in sent and "[EMAIL]" in sent  # masked before it leaves
    [record] = [r for r in caplog.records if r.getMessage() == "generation_completed"]
    assert (record.input_tokens, record.output_tokens) == (812, 41)


@pytest.mark.filterwarnings("ignore::UserWarning")  # serializer noise inside the openai SDK's stream helper
def test_streamed_answer_through_the_real_openai_client(caplog) -> None:
    server = FakeOpenAI()
    with caplog.at_level(logging.INFO, logger="app.generation.generator"):
        events = list(_generator(server).stream(QUESTION, [_doc("KB-001")], today=date(2026, 12, 8)))
    deltas = [e.text for e in events if isinstance(e, AnswerDelta)]
    assert len(deltas) > 3 and "".join(deltas) == ANSWER  # text arrived in pieces, all of it
    assert events[-1] == AnswerDone(RagAnswer(answer=ANSWER, citations=["KB-001"], abstained=False))
    assert server.requests[0]["stream"] is True and server.requests[0]["stream_options"] == {"include_usage": True}
    [record] = [r for r in caplog.records if r.getMessage() == "generation_completed"]
    assert record.streamed and record.input_tokens == 812


@pytest.mark.parametrize("mode", ["generate", "stream"])
@pytest.mark.filterwarnings("ignore::UserWarning")  # serializer noise inside the openai SDK's stream helper
def test_openai_refusal_becomes_a_safe_abstention(mode: str) -> None:
    generator = _generator(FakeOpenAI(content=None, refusal="I can't help with that."))
    if mode == "generate":
        answer = generator.generate("question", [_doc("KB-001")])
    else:
        events = list(generator.stream("question", [_doc("KB-001")]))
        assert not any(isinstance(e, AnswerDelta) for e in events)
        answer = events[-1].answer
    assert answer.abstained and answer.answer == ABSTAIN_MESSAGE
