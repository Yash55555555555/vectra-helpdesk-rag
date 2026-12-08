"""Shared fixtures.

Integration tests use TEST_DATABASE_URL (a separate database whose tables are wiped).
If it is not configured or not reachable, integration tests are SKIPPED with a reason,
never silently passed.
"""

import hashlib
import math
import random
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from langchain_core.embeddings import Embeddings
from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_DIR = PROJECT_ROOT / "data"


class TestEnvironment(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")
    test_database_url: SecretStr | None = None


TEST_ENV = TestEnvironment()


def fake_vector(text: str) -> list[float]:
    """Same text -> same unit vector; different texts -> unrelated vectors.
    Seeded from SHA-256 (not hash()) so results are identical across processes."""
    rng = random.Random(hashlib.sha256(text.encode("utf-8")).digest())
    vector = [rng.gauss(0.0, 1.0) for _ in range(get_settings().embedding_dimensions)]
    norm = math.sqrt(sum(value * value for value in vector))
    return [value / norm for value in vector]


class CountingEmbeddings(Embeddings):
    """Deterministic fake embeddings that count calls, so tests can prove that
    re-ingestion does not call the (paid) embedding API."""

    def __init__(self) -> None:
        self.document_calls = 0
        self.query_calls = 0
        self.texts_embedded: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.document_calls += 1
        self.texts_embedded.extend(texts)
        return [fake_vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        self.texts_embedded.append(text)
        return fake_vector(text)


@pytest.fixture
def kb_dir() -> Path:
    return KB_DIR


@pytest.fixture
def kb_copy(tmp_path: Path) -> Path:
    """A writable copy of the knowledge base for tests that modify files."""
    target = tmp_path / "kb"
    shutil.copytree(KB_DIR, target)
    return target


@pytest.fixture
def fake_embeddings() -> CountingEmbeddings:
    return CountingEmbeddings()


@pytest.fixture(scope="session")
def test_engine() -> Iterator[Engine]:
    if TEST_ENV.test_database_url is None:
        pytest.skip("TEST_DATABASE_URL is not set")
    url = TEST_ENV.test_database_url.get_secret_value()
    url = url.replace("postgresql://", "postgresql+psycopg://", 1) if url.startswith("postgresql://") else url
    engine = create_engine(url, connect_args={"connect_timeout": 3})
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
    except OperationalError:
        engine.dispose()
        pytest.skip("test database is not reachable (is `docker compose up -d` running?)")

    # Build the schema with the real migrations, so the migrations themselves are tested.
    config = Config(str(PROJECT_ROOT / "alembic.ini"))
    config.cmd_opts = type("Opts", (), {"x": [f"database_url={url}"]})()
    command.downgrade(config, "base")
    command.upgrade(config, "head")
    yield engine
    engine.dispose()


@pytest.fixture
def session_factory(test_engine: Engine) -> Iterator[sessionmaker[Session]]:
    with test_engine.begin() as connection:
        connection.execute(text("TRUNCATE chunks, documents, ingestion_runs RESTART IDENTITY CASCADE"))
    yield sessionmaker(bind=test_engine, expire_on_commit=False)
