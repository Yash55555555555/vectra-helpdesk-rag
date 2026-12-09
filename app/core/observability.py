"""LangSmith tracing (opt-in): one trace per question, nesting retrieval, prompt and model call.

LangSmith reads its configuration from environment variables, but locally `.env` is loaded
by pydantic-settings, not into the environment; this bridges the two. Privacy: the pipeline
masks personal data before the first traced step, so traces only ever hold the masked question.
"""

import os

from app.core.config import Settings
from app.core.llm import MissingConfigurationError


def configure_tracing(settings: Settings) -> None:
    if not settings.langsmith_tracing:
        os.environ["LANGSMITH_TRACING"] = "false"  # explicit: never trace by accident
        return
    if settings.langsmith_api_key is None:
        raise MissingConfigurationError("LANGSMITH_TRACING is on but LANGSMITH_API_KEY is not set")
    os.environ["LANGSMITH_TRACING"] = "true"
    os.environ["LANGSMITH_API_KEY"] = settings.langsmith_api_key.get_secret_value()
    os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project
