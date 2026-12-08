"""Factories for model clients (via LangChain), configured with timeouts and retries.

Embeddings: OpenAI. Chat: OpenAI or Google Gemini, chosen by CHAT_PROVIDER."""

import openai
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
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
    _require_api_key(settings)
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,  # must match the vector column size
        api_key=settings.openai_api_key,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,  # exponential backoff on 429/5xx/timeouts
    )


def build_chat_model(settings: Settings) -> BaseChatModel:
    if not settings.chat_model:
        raise MissingConfigurationError("CHAT_MODEL is not set")
    if settings.chat_provider == "google_genai":
        if settings.google_api_key is None:
            raise MissingConfigurationError("GOOGLE_API_KEY is not set")
        return ChatGoogleGenerativeAI(
            model=settings.chat_model,
            api_key=settings.google_api_key,
            request_timeout=settings.llm_timeout_seconds,
            retries=settings.llm_max_retries,
        )
    return ChatOpenAI(
        model=settings.chat_model,
        reasoning_effort=settings.chat_reasoning_effort,  # None -> not sent
        api_key=_require_api_key(settings),
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )
