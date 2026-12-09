"""Application settings, loaded from environment variables (and `.env` in development).

Secrets are typed as `SecretStr` so they are never printed by accident
(`repr(settings)` shows `**********`).
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Required: there is no safe default for where the data lives.
    # Typed as SecretStr because the URL contains the database password.
    database_url: SecretStr

    # Optional at load time so offline work (parsing, dry-run, unit tests) does not need it;
    # anything that calls OpenAI fails fast with a clear error if it is missing.
    openai_api_key: SecretStr | None = None

    # Required, no defaults: the model and its vector size are deployment decisions.
    # EMBEDDING_DIMENSIONS must match the vector column created by the migration.
    # Changing the model re-embeds every article on the next ingestion (the index
    # fingerprint includes the model) and needs SIMILARITY_THRESHOLD recalibrated.
    embedding_model: str = Field(min_length=1)
    embedding_dimensions: int = Field(gt=0, le=16000)
    # Deliberately no default: the chat model is a production decision. Optional at load
    # time (ingestion does not need it); build_chat_model fails fast if it is missing.
    chat_model: str | None = None
    # Reasoning models only (e.g. "low"); None = the model's own default.
    chat_reasoning_effort: str | None = None

    # --- Retrieval (tuning values; see evals/ for how they were chosen) ---
    retrieval_mode: Literal["dense", "hybrid"] = "hybrid"
    retrieval_top_k: int = Field(default=5, ge=1, le=50)
    # Gate: if no chunk reaches this cosine similarity, nothing is returned (the knowledge
    # base does not cover the question). The scale depends on the embedding model, so it is
    # recalibrated whenever the model changes (evals/run_retrieval_eval.py). Calibrated for
    # text-embedding-3-small: answerable best-scores >= 0.333, out-of-scope <= 0.308.
    similarity_threshold: float = Field(default=0.32, ge=0.0, le=1.0)
    # Hybrid only: a chunk below the threshold may still be kept if it is among the top N
    # keyword matches (rescues articles linked by an exact term, e.g. "dispatch"). 0 = off.
    keyword_max_rank: int = Field(default=2, ge=0, le=50)
    # How many candidates each search (vector, keyword) contributes before fusion.
    retrieval_candidate_pool: int = Field(default=20, ge=1, le=200)
    # Reciprocal Rank Fusion constant; 60 is the value from the original RRF paper.
    rrf_k: int = Field(default=60, ge=1)

    chunk_max_tokens: int = Field(default=400, ge=50, le=8000)
    knowledge_base_dir: Path = Path("data")

    llm_timeout_seconds: float = Field(default=20.0, gt=0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    db_pool_size: int = Field(default=5, ge=1)
    db_max_overflow: int = Field(default=5, ge=0)
    db_connect_timeout_seconds: int = Field(default=5, ge=1)
    db_statement_timeout_ms: int = Field(default=5000, ge=100)

    log_level: str = "INFO"

    # --- API ---
    # Shared secret callers send in the X-API-Key header; the API refuses to start without it.
    api_key: SecretStr | None = None
    # Requests per minute per API key. In memory, so per process: use Redis when scaled out.
    api_rate_limit_per_minute: int = Field(default=120, ge=1)

    # --- Observability: LangSmith tracing (opt-in) ---
    # Sends one trace per question (masked question, retrieved articles, prompt, model output,
    # timings) to LangSmith, a third-party service: needs approval before production use.
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "vectra-helpdesk"

    @field_validator("database_url")
    @classmethod
    def _use_psycopg3_driver(cls, value: SecretStr) -> SecretStr:
        """Accept plain `postgresql://` URLs but always use the psycopg 3 driver."""
        url = value.get_secret_value()
        if url.startswith("postgresql://"):
            url = "postgresql+psycopg://" + url.removeprefix("postgresql://")
        if not url.startswith("postgresql+psycopg://"):
            raise ValueError("DATABASE_URL must be a PostgreSQL URL (postgresql+psycopg://...)")
        return SecretStr(url)

    @field_validator("log_level")
    @classmethod
    def _valid_log_level(cls, value: str) -> str:
        level = value.upper()
        if level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError(f"invalid LOG_LEVEL: {value}")
        return level


@lru_cache
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]  # values come from the environment
