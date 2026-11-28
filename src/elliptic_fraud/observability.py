"""Prometheus metrics, structured request logs and request IDs for the service."""

import json
import logging
import re
import sys
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

LOGGER_NAME = "elliptic_fraud.service"
REQUEST_ID_HEADER = "X-Request-ID"
# Accept a caller's correlation ID only if it is short and plain.
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
SCORE_BUCKETS = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


class ServiceMetrics:
    """One registry per app, so repeated app creation never collides."""

    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "elliptic_http_requests",
            "HTTP requests by route template, method and status code.",
            ["route", "method", "status"],
            registry=self.registry,
        )
        self.latency = Histogram(
            "elliptic_http_request_duration_seconds",
            "Request handling time by route template and method.",
            ["route", "method"],
            buckets=LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.scores = Histogram(
            "elliptic_model_scores",
            "Illicit-class scores produced by each endpoint (uncalibrated).",
            ["endpoint"],
            buckets=SCORE_BUCKETS,
            registry=self.registry,
        )
        self.scored = Counter(
            "elliptic_transactions_scored",
            "Transactions scored by each endpoint.",
            ["endpoint"],
            registry=self.registry,
        )
        self.models = Gauge(
            "elliptic_model_info",
            "Frozen models loaded at startup (value 1).",
            ["scenario", "model_sha256"],
            registry=self.registry,
        )

    def observe_scores(self, endpoint: str, scores: Iterable[float]) -> None:
        """Record the score distribution, which a drift dashboard can watch."""
        histogram = self.scores.labels(endpoint)
        count = 0
        for score in scores:
            histogram.observe(float(score))
            count += 1
        self.scored.labels(endpoint).inc(count)

    def exposition(self) -> Response:
        return Response(generate_latest(self.registry), media_type=CONTENT_TYPE_LATEST)


def service_logger() -> logging.Logger:
    """Return the JSON-lines logger, adding one stdout handler only once."""
    logger = logging.getLogger(LOGGER_NAME)
    if not any(getattr(handler, "_elliptic", False) for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        handler._elliptic = True  # type: ignore[attr-defined]
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def log_event(logger: logging.Logger, event: str, **fields: object) -> None:
    """Write one JSON object per line. Callers never pass payload content."""
    logger.info(json.dumps({"event": event, **fields}, sort_keys=True))


def install_observability(
    app: FastAPI, metrics: ServiceMetrics, logger: logging.Logger
) -> None:
    """Time, count and log every request, and echo a request ID header."""

    @app.middleware("http")
    async def observe(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        supplied = request.headers.get(REQUEST_ID_HEADER, "")
        request_id = supplied if _REQUEST_ID.fullmatch(supplied) else uuid.uuid4().hex
        start = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
        finally:
            elapsed = time.perf_counter() - start
            # Label by route template, never by the raw path or payload.
            route = getattr(request.scope.get("route"), "path", "unmatched")
            if route != "/metrics":
                metrics.requests.labels(route, request.method, str(status)).inc()
                metrics.latency.labels(route, request.method).observe(elapsed)
            log_event(
                logger,
                "http_request",
                request_id=request_id,
                method=request.method,
                route=route,
                status=status,
                duration_ms=round(elapsed * 1000, 3),
            )
        response.headers[REQUEST_ID_HEADER] = request_id
        return response
