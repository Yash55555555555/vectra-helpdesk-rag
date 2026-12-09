"""Evaluation-only settings (not part of the application's configuration)."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class EvalSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    # DeepEval judge. Ideally stronger than, and different from, the chat model it grades.
    # Its API key is the application's OPENAI_API_KEY or GOOGLE_API_KEY.
    eval_judge_provider: Literal["openai", "gemini"] = "openai"
    eval_judge_model: str | None = None
    # Cases judged in parallel; lower it if the provider rate-limits (429).
    eval_judge_concurrency: int = 8
    # Operational eval: chat model prices in USD per million tokens, from the provider's
    # pricing page. Optional: without them the report gives tokens, not cost.
    eval_chat_input_usd_per_mtok: float | None = None
    eval_chat_output_usd_per_mtok: float | None = None
