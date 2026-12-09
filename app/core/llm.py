"""Factories for the OpenAI clients (via LangChain), configured with timeouts and retries."""

import openai
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from pydantic import SecretStr

from app.core.config import Settings


class MissingConfigurationError(RuntimeError):
    pass


# Errors that will fail identically for every request (bad key, no access, unknown model).
# Retrying or moving on to the next document only wastes time and floods the logs.
_FATAL_PROVIDER_ERRORS = (
    openai.AuthenticationError,
    openai.PermissionDeniedError,
    openai.NotFoundError,
)


def is_fatal_provider_error(exc: BaseException) -> bool:
    return isinstance(exc, _FATAL_PROVIDER_ERRORS)


def _require_api_key(settings: Settings) -> SecretStr:
    if settings.openai_api_key is None:
        raise MissingConfigurationError("OPENAI_API_KEY is not set")
    return settings.openai_api_key


def build_embeddings(settings: Settings) -> Embeddings:
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,  # must match the vector column size
        api_key=_require_api_key(settings),
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,  # exponential backoff on 429/5xx/timeouts
    )


def build_chat_model(settings: Settings) -> BaseChatModel:
    if not settings.chat_model:
        raise MissingConfigurationError("CHAT_MODEL is not set")
    return ChatOpenAI(
        model=settings.chat_model,
        reasoning_effort=settings.chat_reasoning_effort,  # None -> not sent
        stream_usage=True,  # token usage is reported when streaming too
        api_key=_require_api_key(settings),
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
