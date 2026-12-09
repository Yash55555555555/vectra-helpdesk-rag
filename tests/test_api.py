"""API tests (offline: fake retriever and generator behind the real pipeline and app)."""

import json

import pytest
from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.security import RateLimiter
from app.core.config import Settings
from app.core.llm import MissingConfigurationError
from app.rag.pipeline import UNAVAILABLE_MESSAGE, RagPipeline
from app.retrieval.retriever import MAX_QUERY_CHARS
from tests.test_pipeline import DOC, FakeGenerator, FakeRetriever

API_KEY = "test-api-key-0123456789"
AUTH = {"X-API-Key": API_KEY}
CONTRACT = {"answer": "Wait 30 minutes.", "citations": ["KB-001"], "abstained": False}
UNAVAILABLE = {"answer": UNAVAILABLE_MESSAGE, "citations": [], "abstained": True}


def _settings(**values) -> Settings:
    defaults = {"database_url": "postgresql://u:p@localhost/db", "embedding_model": "m",
                "embedding_dimensions": 8, "api_key": API_KEY}
    return Settings(**(defaults | values))


def _client(pipeline=None, *, ready: bool = True, rate_limit: int = 120) -> TestClient:
    pipeline = pipeline or RagPipeline(FakeRetriever(documents=[DOC], queries=[]), FakeGenerator())  # type: ignore[arg-type]
    app = create_app(_settings(api_rate_limit_per_minute=rate_limit), pipeline=pipeline, ready_check=lambda: ready)
    return TestClient(app, raise_server_exceptions=False)


def _events(body: str) -> list[tuple[str, dict]]:
    frames = [f for f in body.split("\n\n") if f.strip()]
    parsed = []
    for frame in frames:
        lines = dict(line.split(": ", 1) for line in frame.splitlines())
        parsed.append((lines["event"], json.loads(lines["data"])))
    return parsed


# ---------------------------------------------------------------- answer


def test_answer_returns_exactly_the_contract_with_a_request_id() -> None:
    response = _client().post("/v1/answer", json={"question": "  My account is locked  "}, headers=AUTH)
    assert response.status_code == 200 and response.json() == CONTRACT
    assert response.headers["X-Request-ID"]


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong-key"}])
def test_answer_endpoints_need_the_api_key(headers: dict) -> None:
    client = _client()
    for path in ("/v1/answer", "/v1/answer/stream"):
        response = client.post(path, json={"question": "locked"}, headers=headers)
        assert response.status_code == 401 and response.headers["WWW-Authenticate"] == "ApiKey"


@pytest.mark.parametrize(
    "body",
    [
        {"question": "   "},
        {"question": "x" * (MAX_QUERY_CHARS + 1)},
        {},
        {"question": "Mail broken, I am anand.sharma@vectralogistics.example", "debug": True},  # unknown field
    ],
)
def test_invalid_requests_get_422_without_echoing_the_input(body: dict) -> None:
    for path in ("/v1/answer", "/v1/answer/stream"):
        response = _client().post(path, json=body, headers=AUTH)
        assert response.status_code == 422
        assert "anand" not in response.text and "xxxxxxxx" not in response.text  # input never echoed


def test_provider_or_database_failure_returns_503_with_the_safe_answer() -> None:
    retriever = FakeRetriever(documents=[DOC], queries=[], error=RuntimeError("connection to 10.0.0.5 refused"))
    pipeline = RagPipeline(retriever, FakeGenerator())  # type: ignore[arg-type]
    response = _client(pipeline).post("/v1/answer", json={"question": "locked"}, headers=AUTH)
    assert response.status_code == 503 and response.json() == UNAVAILABLE
    assert "10.0.0.5" not in response.text


def test_unexpected_errors_return_a_generic_500_with_the_request_id() -> None:
    class BrokenPipeline:
        def run(self, question: str):
            raise RuntimeError("password=hunter2 in a stack trace")

    response = _client(BrokenPipeline()).post(  # type: ignore[arg-type]
        "/v1/answer", json={"question": "locked"}, headers=AUTH | {"X-Request-ID": "req-42"}
    )
    assert response.status_code == 500 and "hunter2" not in response.text
    assert response.json()["request_id"] == "req-42" == response.headers["X-Request-ID"]


def test_unsafe_request_ids_are_replaced() -> None:
    response = _client().get("/health", headers={"X-Request-ID": "bad id\ninjected: log"})
    assert response.headers["X-Request-ID"] != "bad id\ninjected: log"
    assert len(response.headers["X-Request-ID"]) == 32  # a generated uuid4 hex


# ---------------------------------------------------------------- streaming


def test_stream_sends_safe_text_then_the_validated_answer() -> None:
    response = _client().post("/v1/answer/stream", json={"question": "locked"}, headers=AUTH)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert _events(response.text) == [
        ("delta", {"text": "Wait "}),
        ("delta", {"text": "30 minutes."}),
        ("done", CONTRACT | {"replaces_stream": False}),
    ]


def test_stream_failure_mid_answer_tells_the_client_to_replace_the_text() -> None:
    pipeline = RagPipeline(FakeRetriever(documents=[DOC], queries=[]), FakeGenerator(fail_after_delta=True))  # type: ignore[arg-type]
    response = _client(pipeline).post("/v1/answer/stream", json={"question": "locked"}, headers=AUTH)
    assert _events(response.text) == [
        ("delta", {"text": "Wait "}),
        ("done", UNAVAILABLE | {"replaces_stream": True}),
    ]


# ---------------------------------------------------------------- rate limiting, health, startup


def test_rate_limit_returns_429_with_retry_after() -> None:
    client = _client(rate_limit=2)
    statuses = [client.post("/v1/answer", json={"question": "locked"}, headers=AUTH).status_code for _ in range(3)]
    assert statuses == [200, 200, 429]
    response = client.post("/v1/answer", json={"question": "locked"}, headers=AUTH)
    assert 1 <= int(response.headers["Retry-After"]) <= 60


def test_rate_limiter_window_slides() -> None:
    now = [0.0]
    limiter = RateLimiter(limit=2, window_s=60, clock=lambda: now[0])
    assert limiter.check("k") == 0 and limiter.check("k") == 0
    assert limiter.check("k") == 60
    now[0] = 61.0
    assert limiter.check("k") == 0


@pytest.mark.parametrize(("ready", "code", "body"), [(True, 200, "ready"), (False, 503, "not ready")])
def test_health_and_readiness_need_no_api_key(ready: bool, code: int, body: str) -> None:
    client = _client(ready=ready)
    assert client.get("/health").json() == {"status": "ok"}
    response = client.get("/ready")
    assert response.status_code == code and response.json() == {"status": body}


def test_the_api_refuses_to_start_without_an_api_key() -> None:
    with pytest.raises(MissingConfigurationError, match="API_KEY"):
        create_app(_settings(api_key=None))
