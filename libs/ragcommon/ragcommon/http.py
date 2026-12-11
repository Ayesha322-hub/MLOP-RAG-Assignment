"""Resilient service-to-service HTTP calls.

Every call has an explicit timeout and a bounded number of retries with
exponential backoff and jitter. Only transient failures are retried
(connection errors, timeouts, 502/503/504), so a bad request fails fast.
The current request ID is forwarded so one query can be followed across
services in Loki.
"""
from __future__ import annotations

import logging
from typing import Any

import httpx
from tenacity import (
    AsyncRetrying,
    RetryError,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

from .logging_setup import request_id_var

log = logging.getLogger("ragcommon.http")

TRANSIENT_STATUS = {502, 503, 504}


class UpstreamError(Exception):
    """A downstream service failed after all retries."""

    def __init__(self, service: str, message: str, status: int = 503) -> None:
        super().__init__(f"{service}: {message}")
        self.service = service
        self.status = status


def _is_transient(exc: BaseException) -> bool:
    if isinstance(exc, (httpx.TimeoutException, httpx.TransportError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in TRANSIENT_STATUS
    return False


def make_client(timeout_s: float, max_connections: int = 100) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(timeout_s, connect=min(3.0, timeout_s)),
        limits=httpx.Limits(max_connections=max_connections, max_keepalive_connections=20),
    )


async def post_json(
    client: httpx.AsyncClient,
    service: str,
    url: str,
    payload: dict[str, Any],
    attempts: int = 3,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    headers = {"X-Request-ID": request_id_var.get()}
    try:
        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(attempts),
            wait=wait_exponential_jitter(initial=0.2, max=2.0),
            retry=retry_if_exception(_is_transient),
            reraise=False,
        ):
            with attempt:
                if attempt.retry_state.attempt_number > 1:
                    log.warning(
                        "retrying upstream call",
                        extra={"upstream": service, "attempt": attempt.retry_state.attempt_number},
                    )
                response = await client.post(url, json=payload, headers=headers, timeout=timeout_s)
                response.raise_for_status()
                return response.json()
    except RetryError as exc:
        last = exc.last_attempt.exception()
        raise UpstreamError(service, f"unavailable after {attempts} attempts: {last!r}") from last
    except httpx.HTTPStatusError as exc:
        # non-transient (4xx/500): pass the status through
        detail = exc.response.text[:300]
        raise UpstreamError(service, f"HTTP {exc.response.status_code}: {detail}", exc.response.status_code) from exc
    raise UpstreamError(service, "no response")
