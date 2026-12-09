"""UI API-client tests, against the real FastAPI app (fake pipeline, no network)."""

import pytest

from tests.test_api import API_KEY, _client
from ui.api_client import ApiError, Delta, Final, is_ready, stream_answer


def test_stream_answer_yields_text_then_the_final_answer() -> None:
    events = list(stream_answer(_client(), API_KEY, "My account is locked"))
    assert events == [
        Delta("Wait "),
        Delta("30 minutes."),
        Final(answer="Wait 30 minutes.", citations=["KB-001"], abstained=False, replaces_stream=False),
    ]


@pytest.mark.parametrize(
    ("api_key", "question", "status", "message"),
    [
        ("wrong-key", "locked", 401, "not configured correctly"),
        (API_KEY, "   ", 422, "up to 2,000 characters"),
    ],
)
def test_api_errors_become_friendly_messages(api_key: str, question: str, status: int, message: str) -> None:
    with pytest.raises(ApiError) as error:
        list(stream_answer(_client(), api_key, question))
    assert error.value.status == status and message in error.value.message


def test_rate_limit_message() -> None:
    client = _client(rate_limit=1)
    list(stream_answer(client, API_KEY, "locked"))
    with pytest.raises(ApiError, match="wait a moment"):
        list(stream_answer(client, API_KEY, "locked"))


# The UI's short per-request timeout (a dead API must not hang the page) is real-server
# behaviour that Starlette's TestClient only warns about.
@pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument")
@pytest.mark.parametrize("ready", [True, False])
def test_readiness(ready: bool) -> None:
    assert is_ready(_client(ready=ready)) is ready
