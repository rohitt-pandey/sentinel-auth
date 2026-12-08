"""FastAPI v1 route handlers for /api/v1/auth/verify, /api/v1/metrics, and /health."""

from __future__ import annotations

import time

import structlog
from fastapi import APIRouter, BackgroundTasks, HTTPException, Request, Response, status
from fastapi.responses import JSONResponse

from app.api.v1.schemas import (
    AuthVerifyRequest,
    AuthVerifyResponse,
    HealthDependencies,
    HealthResponse,
    MetricsResponse,
)
from app.core.security import (
    SignatureVerificationError,
    anonymize_identifier,
    verify_request_signature,
    verify_timestamp_freshness,
)
from app.db.audit import AuditEvent, persist_audit_event

logger = structlog.get_logger(__name__)

router = APIRouter()


@router.post(
    "/api/v1/auth/verify",
    response_model=AuthVerifyResponse,
    summary="Verify signed auth request and score behavioral risk",
)
async def verify_auth_request(
    payload: AuthVerifyRequest,
    request: Request,
    background_tasks: BackgroundTasks,
) -> AuthVerifyResponse | JSONResponse:
    """Validate signature, enforce rate limit, extract features, and score risk via ONNX."""
    t0 = time.perf_counter()
    state = request.app.state
    settings = state.settings
    request_id = structlog.contextvars.get_contextvars().get("request_id", "unknown")

    # 1. Verify timestamp freshness & cryptographic signature (ES256/RS256)
    try:
        verify_timestamp_freshness(payload.timestamp, settings.timestamp_tolerance_seconds)
        verify_request_signature(
            payload=payload.model_dump(mode="json"),
            signature=payload.signature,
            public_key_pem=state.public_key_bytes,
            algorithm=settings.auth_signature_algorithm,
        )
    except SignatureVerificationError as exc:
        logger.warning("signature_verification_failed", reason=str(exc))
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid signature or timestamp: {exc}",
        ) from exc

    # 2. Immediately anonymize all PII with keyed HMAC-SHA256
    user_hash = anonymize_identifier(payload.user_id, settings.hmac_secret_key)
    ip_hash = anonymize_identifier(payload.ip_address, settings.hmac_secret_key)
    device_hash = anonymize_identifier(payload.device_fingerprint, settings.hmac_secret_key)

    # 3. Distributed Redis sliding-window rate limit
    rl_result = await state.rate_limiter.check(user_hash)
    if not rl_result.allowed:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        state.metrics.record(
            decision="BLOCK",
            latency_ms=latency_ms,
            rate_limited=True,
            is_anomaly=True,
        )
        background_tasks.add_task(
            persist_audit_event,
            state.db,
            AuditEvent(
                request_id=request_id,
                user_hash=user_hash,
                ip_hash=ip_hash,
                device_hash=device_hash,
                decision="BLOCK",
                risk_score=1.0,
                reasons=["rate_limit_exceeded"],
                geo_jump_speed_kmh=0.0,
                req_count_1m=rl_result.current_count,
                latency_ms=latency_ms,
                model_used="rate_limiter",
            ),
        )
        body = AuthVerifyResponse(
            decision="BLOCK",
            risk_score=1.0,
            reasons=["rate_limit_exceeded"],
            latency_ms=latency_ms,
        )
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content=body.model_dump(),
            headers={"Retry-After": str(max(1, int(rl_result.retry_after_seconds)))},
        )

    # 4. Extract real-time behavioral features from Redis state
    features = await state.feature_extractor.extract_and_update(
        user_hash=user_hash,
        device_hash=device_hash,
        lat=payload.geo.lat,
        lon=payload.geo.lon,
        timestamp=payload.timestamp,
        auth_success=payload.auth_success,
    )

    # 5. Run ONNX Runtime anomaly scoring (< 20 ms budget)
    assessment = await state.risk_engine.evaluate(features)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    # 6. Record metrics & queue non-blocking anonymized audit write
    state.metrics.record(
        decision=assessment.decision,
        latency_ms=latency_ms,
        rate_limited=False,
        is_anomaly=(assessment.decision != "ALLOW"),
    )
    background_tasks.add_task(
        persist_audit_event,
        state.db,
        AuditEvent(
            request_id=request_id,
            user_hash=user_hash,
            ip_hash=ip_hash,
            device_hash=device_hash,
            decision=assessment.decision,
            risk_score=assessment.risk_score,
            reasons=assessment.reasons,
            geo_jump_speed_kmh=features.geo_jump_speed_kmh,
            req_count_1m=int(features.req_count_1m),
            latency_ms=latency_ms,
            model_used=assessment.model_used,
        ),
    )

    logger.info(
        "auth_verified",
        user_hash_prefix=user_hash[:12],
        decision=assessment.decision,
        risk_score=assessment.risk_score,
        latency_ms=latency_ms,
        model_used=assessment.model_used,
    )

    return AuthVerifyResponse(
        decision=assessment.decision,
        risk_score=assessment.risk_score,
        reasons=assessment.reasons,
        latency_ms=latency_ms,
    )


@router.get(
    "/api/v1/metrics",
    response_model=MetricsResponse,
    summary="Return request, decision, anomaly, and latency percentile metrics",
)
async def get_metrics(request: Request) -> MetricsResponse:
    """Return real-time observability metrics."""
    snapshot = request.app.state.metrics.snapshot()
    return MetricsResponse(**snapshot)


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Readiness check for PostgreSQL, Redis, and ONNX Runtime",
)
async def health_check(request: Request, response: Response) -> HealthResponse:
    """Verify connectivity to PostgreSQL, Redis, and loaded ONNX model."""
    state = request.app.state

    pg_ok = await state.db.health_check()
    try:
        redis_ok = bool(await state.redis.ping())
    except Exception:
        redis_ok = False
    onnx_ok = bool(state.risk_engine.is_loaded)

    all_healthy = pg_ok and redis_ok and onnx_ok
    if not all_healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return HealthResponse(
        status="healthy" if all_healthy else "degraded",
        dependencies=HealthDependencies(
            postgres="up" if pg_ok else "down",
            redis="up" if redis_ok else "down",
            onnx_model="loaded" if onnx_ok else "unloaded",
        ),
    )
