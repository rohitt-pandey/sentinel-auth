"""Structured JSON logging, request_id correlation middleware, and latency metrics."""

from __future__ import annotations

import logging
import sys
import uuid
from collections import deque
from threading import Lock
from typing import Any

import numpy as np
import structlog
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response


def configure_logging(log_level: str = "INFO") -> None:
    """Configure structlog for JSON output with request_id contextvar merging."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=level,
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        context_class=dict,
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Attach a correlation `request_id` to every log line and response header."""

    async def dispatch(
        self, request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        structlog.contextvars.clear_contextvars()
        structlog.contextvars.bind_contextvars(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
        )
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        return response


class MetricsRecorder:
    """Thread-safe in-memory counters and bounded latency histogram (p50/p95/p99)."""

    def __init__(self, max_samples: int = 10_000) -> None:
        self._lock = Lock()
        self._latencies: deque[float] = deque(maxlen=max_samples)
        self.total_requests: int = 0
        self.decision_counts: dict[str, int] = {
            "ALLOW": 0,
            "CHALLENGE": 0,
            "BLOCK": 0,
        }
        self.rate_limit_hits: int = 0
        self.anomaly_count: int = 0

    def record(
        self,
        decision: str,
        latency_ms: float,
        rate_limited: bool = False,
        is_anomaly: bool = False,
    ) -> None:
        """Record a single verification outcome and its latency."""
        with self._lock:
            self.total_requests += 1
            if decision in self.decision_counts:
                self.decision_counts[decision] += 1
            if rate_limited:
                self.rate_limit_hits += 1
            if is_anomaly:
                self.anomaly_count += 1
            self._latencies.append(latency_ms)

    def snapshot(self) -> dict[str, Any]:
        """Return aggregated metrics including p50, p95, and p99 latency in ms."""
        with self._lock:
            total = self.total_requests
            anomaly_rate = (self.anomaly_count / total * 100.0) if total > 0 else 0.0
            if self._latencies:
                arr = np.asarray(self._latencies, dtype=np.float64)
                p50, p95, p99 = np.percentile(arr, [50, 95, 99])
            else:
                p50 = p95 = p99 = 0.0

            return {
                "total_requests": total,
                "decisions": dict(self.decision_counts),
                "rate_limit_hits": self.rate_limit_hits,
                "anomaly_rate_percent": round(anomaly_rate, 2),
                "latency_ms": {
                    "p50": round(float(p50), 3),
                    "p95": round(float(p95), 3),
                    "p99": round(float(p99), 3),
                },
            }
