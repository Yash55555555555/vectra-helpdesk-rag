"""Engine and session factory with connection pooling and timeouts."""

from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings


def create_db_engine(database_url: str, settings: Settings) -> Engine:
    return create_engine(
        database_url,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_pre_ping=True,  # detect connections dropped by the server or network
        pool_recycle=1800,  # replace connections older than 30 minutes
        pool_timeout=10,  # fail fast instead of queueing forever when the pool is exhausted
        connect_args={
            "connect_timeout": settings.db_connect_timeout_seconds,
            # Server-side cap so one bad query cannot hold a connection indefinitely.
            "options": f"-c statement_timeout={settings.db_statement_timeout_ms}",
        },
        hide_parameters=True,  # never put bound values (questions, vectors) in error messages
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=engine, expire_on_commit=False)


@lru_cache
def get_session_factory() -> sessionmaker[Session]:
    settings = get_settings()
    engine = create_db_engine(settings.database_url.get_secret_value(), settings)
    return create_session_factory(engine)
