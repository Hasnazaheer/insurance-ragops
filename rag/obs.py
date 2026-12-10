"""Structured JSON logging, request IDs and Prometheus instrumentation."""
import json
import logging
import os
import socket
import sys
import time
import uuid
from contextvars import ContextVar
from datetime import datetime, timezone

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5, 8, 13, 20, 30, 60)

HTTP_REQUESTS = Counter("http_requests_total", "HTTP requests", ["service", "path", "method", "status"])
HTTP_LATENCY = Histogram("http_request_duration_seconds", "HTTP latency", ["service", "path"], buckets=LATENCY_BUCKETS)
STAGE_LATENCY = Histogram("rag_stage_duration_seconds", "Latency of one pipeline stage", ["stage"], buckets=LATENCY_BUCKETS)
UPSTREAM_ERRORS = Counter("rag_upstream_errors_total", "Failed calls to a dependency", ["dependency", "reason"])

_SECRET_HINTS = ("key", "token_secret", "password", "authorization", "secret")


class JsonFormatter(logging.Formatter):
    def __init__(self, service: str):
        super().__init__()
        self.service = service
        self.instance = socket.gethostname()

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "service": self.service,
            "instance": self.instance,
            "request_id": request_id_var.get(),
            "message": record.getMessage(),
        }
        for key, value in getattr(record, "fields", {}).items():
            entry[key] = "[redacted]" if any(h in key.lower() for h in _SECRET_HINTS) else value
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def setup_logging(service: str) -> logging.Logger:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter(service))
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(os.getenv("LOG_LEVEL", "INFO"))
    for noisy in ("httpx", "httpcore", "uvicorn.access"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return logging.getLogger(service)


def log(logger: logging.Logger, message: str, level: int = logging.INFO, **fields) -> None:
    logger.log(level, message, extra={"fields": fields})


def instrument(app, service: str) -> logging.Logger:
    """Add request-ID propagation, access logs, metrics, /metrics and /health to a FastAPI app."""
    from fastapi import Request, Response
    from fastapi.responses import JSONResponse

    logger = setup_logging(service)

    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        token = request_id_var.set(request_id[:64])
        started = time.perf_counter()
        status = 500
        try:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception("unhandled error")
                response = JSONResponse({"error": "internal_error", "request_id": request_id}, status_code=500)
            status = response.status_code
            response.headers["x-request-id"] = request_id
            return response
        finally:
            route = request.scope.get("route")
            path = getattr(route, "path", "unmatched")
            elapsed = time.perf_counter() - started
            if path not in ("/metrics", "/health", "/ready"):
                HTTP_REQUESTS.labels(service, path, request.method, str(status)).inc()
                HTTP_LATENCY.labels(service, path).observe(elapsed)
                log(logger, "request completed", path=path, method=request.method, status=status,
                    duration_ms=round(elapsed * 1000, 1))
            request_id_var.reset(token)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.get("/health", tags=["ops"])
    def health():
        return {"status": "ok", "service": service}

    return logger
