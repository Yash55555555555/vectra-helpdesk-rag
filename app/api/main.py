"""FastAPI application for the IT helpdesk assistant.

    uv run uvicorn app.api.main:create_app --factory --host 127.0.0.1 --port 8000

Endpoints: POST /v1/answer, POST /v1/answer/stream (server-sent events), GET /health,
GET /ready. Answer endpoints need the X-API-Key header and are rate limited.
Errors never expose internals: 422 for an invalid question (without echoing it back: it may
contain personal data), a generic 500 with a request ID for anything unexpected.
"""

import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from sqlalchemy import text

from app.api.routes import answers, health
from app.api.security import RateLimiter
from app.core.config import Settings, get_settings
from app.core.llm import MissingConfigurationError
from app.core.logging import configure_logging, request_id_var
from app.db.session import get_session_factory
from app.rag.pipeline import InvalidQuestionError, RagPipeline, build_pipeline

logger = logging.getLogger(__name__)

# A caller-supplied X-Request-ID is reused only if it is short and plain (no log injection).
_SAFE_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def create_app(
    settings: Settings | None = None,
    pipeline: RagPipeline | None = None,
    ready_check: Callable[[], bool] | None = None,
) -> FastAPI:
    """Build the app. Tests inject a pipeline and readiness check; in production both are
    built from settings (the pipeline once, at startup)."""
    settings = settings or get_settings()
    if settings.api_key is None:
        raise MissingConfigurationError("API_KEY is not set")

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level)
        if app.state.pipeline is None:
            app.state.pipeline = build_pipeline(settings)
        logger.info("api_started")
        yield

    app = FastAPI(title="Vectra IT Helpdesk Assistant", version="1.0.0", lifespan=lifespan)
    app.state.pipeline = pipeline
    app.state.api_key = settings.api_key.get_secret_value()
    app.state.rate_limiter = RateLimiter(settings.api_rate_limit_per_minute)
    app.state.ready_check = ready_check or _database_ready
    app.include_router(answers)
    app.include_router(health)

    @app.middleware("http")
    async def request_context(request: Request, call_next: Callable) -> Response:
        supplied = request.headers.get("X-Request-ID", "")
        request_id = supplied if _SAFE_REQUEST_ID.match(supplied) else uuid.uuid4().hex
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            # Full detail goes to the server log only; the caller gets a generic message.
            logger.exception("request_failed", extra={"method": request.method, "path": request.url.path})
            response = JSONResponse(
                {"detail": "Internal error. Please try again or raise a ticket.", "request_id": request_id},
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )
        response.headers["X-Request-ID"] = request_id
        # Method, path, status and timing only: never the body (it holds the question).
        logger.info(
            "request_completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": round((time.perf_counter() - started) * 1000, 1),
            },
        )
        request_id_var.reset(token)
        return response

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default 422 body echoes the submitted input back; a question may contain
        # personal data, so only the location and message are returned.
        errors = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": errors}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)

    @app.exception_handler(InvalidQuestionError)
    async def invalid_question(_: Request, exc: InvalidQuestionError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=status.HTTP_422_UNPROCESSABLE_CONTENT)

    return app


def _database_ready() -> bool:
    try:
        with get_session_factory()() as session:
            session.execute(text("SELECT 1"))
        return True
    except Exception:
        logger.warning("readiness_check_failed", exc_info=True)
        return False
