"""Client for the helpdesk API's streaming endpoint (used by the Streamlit UI).

Kept free of Streamlit so it can be tested against the real FastAPI app. The API key stays on
the server that runs the UI; it is never sent to the employee's browser.
"""

import json
from collections.abc import Iterator
from dataclasses import dataclass

import httpx
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class UISettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    ui_api_url: str = "http://127.0.0.1:8000"
    api_key: SecretStr | None = None


@dataclass(frozen=True)
class Delta:
    """A piece of answer text, safe to show while the answer is being written."""

    text: str


@dataclass(frozen=True)
class Final:
    """The validated answer: always last, and always what should finally be displayed."""

    answer: str
    citations: list[str]
    abstained: bool
    replaces_stream: bool


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


# What the employee sees for each API error (never the raw error body).
_MESSAGES = {
    401: "The assistant is not configured correctly. Please contact IT.",
    422: "Please enter a question of up to 2,000 characters.",
    429: "Too many questions right now. Please wait a moment and try again.",
}
_UNAVAILABLE = "The assistant is unavailable right now. Please try again, or raise a ticket with the IT service desk."


def stream_answer(client: httpx.Client, api_key: str, question: str) -> Iterator[Delta | Final]:
    """POST /v1/answer/stream and yield its server-sent events."""
    with client.stream(
        "POST", "/v1/answer/stream", json={"question": question}, headers={"X-API-Key": api_key}
    ) as response:
        if response.status_code != 200:
            raise ApiError(response.status_code, _MESSAGES.get(response.status_code, _UNAVAILABLE))
        event = None
        for line in response.iter_lines():
            if line.startswith("event: "):
                event = line.removeprefix("event: ")
            elif line.startswith("data: "):
                data = json.loads(line.removeprefix("data: "))
                yield Delta(data["text"]) if event == "delta" else Final(**data)


def is_ready(client: httpx.Client) -> bool:
    try:
        return client.get("/ready", timeout=3).status_code == 200
    except httpx.HTTPError:
        return False
