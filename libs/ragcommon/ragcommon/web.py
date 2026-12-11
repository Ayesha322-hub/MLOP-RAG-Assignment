"""FastAPI app factory with the cross-cutting behaviour every service needs:
request IDs, request logging, Prometheus metrics, /health and /metrics."""
from __future__ import annotations

import logging
import time
import uuid
from typing import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from .logging_setup import request_id_var, setup_logging
from .metrics import HTTP_INFLIGHT, HTTP_LATENCY, HTTP_REQUESTS

ReadyCheck = Callable[[], Awaitable[dict]]


def create_app(service: str, ready_check: ReadyCheck | None = None, **kwargs) -> FastAPI:
    log = setup_logging(service)
    app = FastAPI(title=f"RAGOps {service}", **kwargs)
    app.state.service = service
    app.state.log = log

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        # label by route template (/jobs/{job_id}), never by raw path, to keep cardinality low
        endpoint = request.url.path
        start = time.perf_counter()
        status = 500
        HTTP_INFLIGHT.labels(service).inc()
        try:
            response = await call_next(request)
            status = response.status_code
            route = request.scope.get("route")
            endpoint = getattr(route, "path", endpoint)
            response.headers["X-Request-ID"] = request_id
            return response
        except Exception:
            log.exception("unhandled error", extra={"path": request.url.path})
            return JSONResponse({"detail": "internal error", "request_id": request_id}, status_code=500)
        finally:
            elapsed = time.perf_counter() - start
            HTTP_INFLIGHT.labels(service).dec()
            if endpoint not in ("/metrics", "/health", "/ready"):
                HTTP_REQUESTS.labels(service, endpoint, request.method, str(status)).inc()
                HTTP_LATENCY.labels(service, endpoint).observe(elapsed)
                log.info(
                    "request",
                    extra={
                        "method": request.method,
                        "path": endpoint,
                        "status": status,
                        "duration_ms": round(elapsed * 1000, 2),
                    },
                )
            request_id_var.reset(token)

    @app.get("/health", include_in_schema=False)
    async def health() -> dict:
        """Liveness: the process is up."""
        return {"status": "ok", "service": service}

    @app.get("/ready", include_in_schema=False)
    async def ready():
        """Readiness: dependencies are reachable."""
        if ready_check is None:
            return {"status": "ready"}
        try:
            details = await ready_check()
            return {"status": "ready", **details}
        except Exception as exc:  # report, never crash
            logging.getLogger(service).warning("not ready", extra={"reason": str(exc)})
            return JSONResponse({"status": "not_ready", "reason": str(exc)}, status_code=503)

    @app.get("/metrics", include_in_schema=False)
    async def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
