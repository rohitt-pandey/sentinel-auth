"""Async FastAPI integration tests covering auth verify, rate limit, metrics, and health."""

from __future__ import annotations

from datetime import UTC, datetime

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.api.v1.routes import router as v1_router
from app.core.logging import RequestIDMiddleware
from app.core.security import sign_payload_jwt
from app.db.models import AuthAuditLog


def _build_test_app(wired_app_components: dict) -> FastAPI:
    app = FastAPI()
    app.add_middleware(RequestIDMiddleware)
    app.include_router(v1_router)
    for key, value in wired_app_components.items():
        setattr(app.state, key, value)
    return app


def _signed_request(
    priv_pem: bytes,
    user_id: str = "alice@example.com",
    ip_address: str = "203.0.113.42",
    device: str = "macbook-pro-14",
    lat: float = 37.7749,
    lon: float = -122.4194,
    auth_success: bool = True,
) -> dict:
    payload = {
        "user_id": user_id,
        "device_fingerprint": device,
        "ip_address": ip_address,
        "geo": {"lat": lat, "lon": lon},
        "timestamp": datetime.now(UTC).isoformat(),
        "auth_success": auth_success,
    }
    payload["signature"] = sign_payload_jwt(payload, priv_pem, algorithm="ES256")
    return payload


async def test_health_endpoint_healthy(wired_app_components: dict) -> None:
    app = _build_test_app(wired_app_components)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert data["dependencies"] == {
        "postgres": "up",
        "redis": "up",
        "onnx_model": "loaded",
    }


async def test_verify_auth_allow_and_zero_raw_pii_audit(
    wired_app_components: dict,
    es256_keys: tuple[bytes, bytes],
) -> None:
    priv_pem, _ = es256_keys
    app = _build_test_app(wired_app_components)
    body = _signed_request(priv_pem)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/auth/verify", json=body)
        metrics_resp = await client.get("/api/v1/metrics")

    assert resp.status_code == 200
    assert "X-Request-ID" in resp.headers
    data = resp.json()
    assert data["decision"] == "ALLOW"
    assert 0.0 <= data["risk_score"] < 0.45
    assert data["latency_ms"] >= 0.0

    # Verify audit log persisted without raw PII
    db = wired_app_components["db"]
    async with db.session_factory() as session:
        rows = (await session.execute(select(AuthAuditLog))).scalars().all()
        assert len(rows) == 1
        assert "alice@example.com" not in rows[0].user_hash
        assert "203.0.113.42" not in rows[0].ip_hash
        assert len(rows[0].user_hash) == 64

    metrics = metrics_resp.json()
    assert metrics["total_requests"] == 1
    assert metrics["decisions"]["ALLOW"] == 1


async def test_verify_auth_rejects_invalid_signature(
    wired_app_components: dict,
    es256_keys: tuple[bytes, bytes],
) -> None:
    priv_pem, _ = es256_keys
    app = _build_test_app(wired_app_components)
    body = _signed_request(priv_pem)
    body["user_id"] = "attacker@example.com"  # tamper after signing

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        resp = await client.post("/api/v1/auth/verify", json=body)

    assert resp.status_code == 401


async def test_verify_auth_rate_limit_returns_429(
    wired_app_components: dict,
    es256_keys: tuple[bytes, bytes],
) -> None:
    priv_pem, _ = es256_keys
    app = _build_test_app(wired_app_components)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        for _ in range(5):
            r = await client.post("/api/v1/auth/verify", json=_signed_request(priv_pem))
            assert r.status_code == 200

        r_blocked = await client.post("/api/v1/auth/verify", json=_signed_request(priv_pem))
        assert r_blocked.status_code == 429
        assert r_blocked.json()["decision"] == "BLOCK"
        assert "rate_limit_exceeded" in r_blocked.json()["reasons"]
