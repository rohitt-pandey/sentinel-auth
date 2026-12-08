"""Pydantic v2 request and response schemas for SentinelAuth v1 API."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class GeoLocation(BaseModel):
    """WGS84 geographic coordinates."""

    lat: float = Field(..., ge=-90.0, le=90.0, description="Latitude in decimal degrees")
    lon: float = Field(..., ge=-180.0, le=180.0, description="Longitude in decimal degrees")


class AuthVerifyRequest(BaseModel):
    """Signed authentication telemetry payload."""

    user_id: str = Field(..., min_length=1, max_length=256)
    device_fingerprint: str = Field(..., min_length=1, max_length=256)
    ip_address: str = Field(..., min_length=3, max_length=64)
    geo: GeoLocation
    timestamp: datetime
    auth_success: bool
    signature: str = Field(..., min_length=1, description="ES256/RS256 JWT or base64 signature")


class AuthVerifyResponse(BaseModel):
    """Risk decision returned by SentinelAuth."""

    decision: Literal["ALLOW", "CHALLENGE", "BLOCK"]
    risk_score: float = Field(..., ge=0.0, le=1.0)
    reasons: list[str]
    latency_ms: float = Field(..., ge=0.0)


class LatencyPercentiles(BaseModel):
    """Latency percentiles in milliseconds."""

    p50: float
    p95: float
    p99: float


class MetricsResponse(BaseModel):
    """Aggregated service observability metrics."""

    total_requests: int
    decisions: dict[str, int]
    rate_limit_hits: int
    anomaly_rate_percent: float
    latency_ms: LatencyPercentiles


class HealthDependencies(BaseModel):
    """Readiness state of downstream dependencies."""

    postgres: Literal["up", "down"]
    redis: Literal["up", "down"]
    onnx_model: Literal["loaded", "unloaded"]


class HealthResponse(BaseModel):
    """Service readiness response."""

    status: Literal["healthy", "degraded"]
    dependencies: HealthDependencies
