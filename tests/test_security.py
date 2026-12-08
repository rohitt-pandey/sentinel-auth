"""Unit tests for ES256/RS256 signature verification and HMAC-SHA256 anonymization."""

from __future__ import annotations

import base64
from datetime import UTC, datetime, timedelta

import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from app.core.security import (
    SignatureVerificationError,
    anonymize_identifier,
    canonical_payload_bytes,
    sign_payload_jwt,
    verify_request_signature,
    verify_timestamp_freshness,
)


def test_anonymize_identifier_deterministic_and_irreversible() -> None:
    secret = "super-secret-hmac-key-123456"
    h1 = anonymize_identifier("user_alice_123", secret)
    h2 = anonymize_identifier("user_alice_123", secret)
    h3 = anonymize_identifier("user_alice_123", "different-secret-key-999")

    assert h1 == h2
    assert len(h1) == 64
    assert h1 != h3
    assert "alice" not in h1


def test_jwt_signature_verification_success(es256_keys: tuple[bytes, bytes]) -> None:
    priv_pem, pub_pem = es256_keys
    payload = {
        "user_id": "u-1001",
        "device_fingerprint": "dev-mac-01",
        "ip_address": "203.0.113.10",
        "geo": {"lat": 37.7749, "lon": -122.4194},
        "timestamp": datetime.now(UTC).isoformat(),
        "auth_success": True,
    }
    token = sign_payload_jwt(payload, priv_pem, algorithm="ES256")
    verify_request_signature(payload, token, pub_pem, algorithm="ES256")


def test_jwt_signature_tampered_payload_rejected(es256_keys: tuple[bytes, bytes]) -> None:
    priv_pem, pub_pem = es256_keys
    payload = {
        "user_id": "u-1001",
        "device_fingerprint": "dev-mac-01",
        "ip_address": "203.0.113.10",
    }
    token = sign_payload_jwt(payload, priv_pem, algorithm="ES256")
    tampered = {**payload, "user_id": "u-9999"}

    with pytest.raises(SignatureVerificationError):
        verify_request_signature(tampered, token, pub_pem, algorithm="ES256")


def test_detached_ecdsa_signature_verification(es256_keys: tuple[bytes, bytes]) -> None:
    priv_pem, pub_pem = es256_keys
    payload = {
        "user_id": "u-2002",
        "device_fingerprint": "dev-linux",
        "ip_address": "198.51.100.4",
    }
    priv_key = serialization.load_pem_private_key(priv_pem, password=None)
    assert isinstance(priv_key, ec.EllipticCurvePrivateKey)
    sig = priv_key.sign(canonical_payload_bytes(payload), ec.ECDSA(hashes.SHA256()))
    sig_b64 = base64.b64encode(sig).decode("ascii")

    verify_request_signature(payload, sig_b64, pub_pem, algorithm="ES256")


def test_timestamp_freshness_rejects_stale_request() -> None:
    stale = datetime.now(UTC) - timedelta(seconds=600)
    with pytest.raises(SignatureVerificationError):
        verify_timestamp_freshness(stale, tolerance_seconds=300)
