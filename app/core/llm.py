"""Factories for OpenAI clients (via LangChain), configured with timeouts and retries."""

import openai
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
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
        timeout=settings.openai_timeout_seconds,
        max_retries=settings.openai_max_retries,  # exponential backoff on 429/5xx/timeouts
    )
