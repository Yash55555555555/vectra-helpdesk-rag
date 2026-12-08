"""Structured (JSON lines) logging with PII masking.

Usage:
    logger = logging.getLogger(__name__)
    logger.info("retrieval_completed", extra={"doc_ids": [...], "latency_ms": 12.3})

Every string that reaches the output passes through `mask_pii`. That is a safety net,
not permission to log sensitive data: callers should log IDs, counts and timings,
never raw questions, documents, keys or passwords.
"""

import json
import logging
import sys
from datetime import UTC, datetime
from typing import Any

from app.core.security import mask_pii

# Attributes every LogRecord has; anything else was passed through `extra=`.
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}


def _mask(value: Any) -> Any:
    if isinstance(value, str):
        return mask_pii(value)
    if isinstance(value, dict):
        return {key: _mask(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_mask(item) for item in value]
    return value


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "event": mask_pii(record.getMessage()),
        }
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRS:
                payload[key] = _mask(value)
        if record.exc_info:
            # Stack traces go to the server log only, never to employees.
            payload["exception"] = mask_pii(self.formatException(record.exc_info))
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO") -> None:
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level)
    # Third-party HTTP clients log full URLs and headers at DEBUG; keep them quiet.
    for noisy in ("httpx", "httpx2", "httpcore", "openai", "google_genai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
