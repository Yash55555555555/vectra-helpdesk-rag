"""API key authentication and per-key rate limiting."""

import hmac
import math
import time
from collections import defaultdict, deque
from collections.abc import Callable

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


class RateLimiter:
    """Sliding window: at most `limit` requests per `window_s` seconds per key.

    In memory, so limits apply per process; a multi-instance deployment needs a shared
    store (e.g. Redis). Used only from the event loop (async dependency), so no lock.
    """

    def __init__(self, limit: int, window_s: float = 60.0, clock: Callable[[], float] = time.monotonic) -> None:
        self._limit = limit
        self._window_s = window_s
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str) -> float:
        """Record a request. Returns 0 if allowed, else the seconds until a slot frees up."""
        now = self._clock()
        hits = self._hits[key]
        while hits and hits[0] <= now - self._window_s:
            hits.popleft()
        if len(hits) >= self._limit:
            return hits[0] + self._window_s - now
        hits.append(now)
        return 0.0


async def authorize(request: Request, api_key: str | None = Security(_api_key_header)) -> None:
    """Reject requests without the right X-API-Key (401) or over the rate limit (429)."""
    expected: str = request.app.state.api_key
    # Constant-time comparison: response time does not reveal how much of the key matched.
    if api_key is None or not hmac.compare_digest(api_key.encode(), expected.encode()):
        raise HTTPException(
            status.HTTP_401_UNAUTHORIZED, "Invalid or missing API key.", headers={"WWW-Authenticate": "ApiKey"}
        )
    # One shared key today, so one bucket; per-caller keys would each get their own.
    retry_after = request.app.state.rate_limiter.check("api-key")
    if retry_after:
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS,
            "Too many requests. Please try again shortly.",
            headers={"Retry-After": str(math.ceil(retry_after))},
        )
