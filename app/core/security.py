"""Cryptographic signature verification (ES256/RS256) and HMAC-SHA256 PII anonymization."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from datetime import UTC, datetime
from typing import Any

import jwt
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from jwt import InvalidTokenError


class SignatureVerificationError(Exception):
    """Raised when request signature or timestamp validation fails."""


def anonymize_identifier(raw_value: str, secret_key: str) -> str:
    """Return an irreversible keyed HMAC-SHA256 hex digest for PII (user_id, ip_address)."""
    return hmac.new(
        key=secret_key.encode("utf-8"),
        msg=raw_value.encode("utf-8"),
        digestmod=hashlib.sha256,
    ).hexdigest()


def canonical_payload_bytes(payload: dict[str, Any]) -> bytes:
    """Serialize payload deterministically (excluding `signature`) for detached signing."""
    filtered = {k: v for k, v in payload.items() if k != "signature"}
    return json.dumps(filtered, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")


def sign_payload_jwt(
    payload: dict[str, Any],
    private_key_pem: bytes,
    algorithm: str = "ES256",
) -> str:
    """Create a signed JWT containing the canonical auth payload fields."""
    claims = {k: v for k, v in payload.items() if k != "signature"}
    if isinstance(claims.get("timestamp"), datetime):
        claims["timestamp"] = claims["timestamp"].isoformat()
    return jwt.encode(claims, private_key_pem, algorithm=algorithm)


def verify_timestamp_freshness(timestamp: datetime, tolerance_seconds: int) -> None:
    """Ensure request timestamp is within acceptable clock skew / replay window."""
    ts_utc = (
        timestamp.replace(tzinfo=UTC)
        if timestamp.tzinfo is None
        else timestamp.astimezone(UTC)
    )
    now_utc = datetime.now(UTC)
    delta = abs((now_utc - ts_utc).total_seconds())
    if delta > tolerance_seconds:
        raise SignatureVerificationError(
            f"Request timestamp outside tolerance ({delta:.1f}s > {tolerance_seconds}s)"
        )


def verify_request_signature(
    payload: dict[str, Any],
    signature: str,
    public_key_pem: bytes,
    algorithm: str = "ES256",
) -> None:
    """Verify either a signed JWT (3 dot-separated segments) or a base64 detached signature."""
    if not signature:
        raise SignatureVerificationError("Missing signature")

    # 1. Signed JWT mode
    if signature.count(".") == 2:
        try:
            claims = jwt.decode(
                signature,
                public_key_pem,
                algorithms=[algorithm],
                options={"require": ["user_id"]},
            )
        except InvalidTokenError as exc:
            raise SignatureVerificationError(f"Invalid JWT signature: {exc}") from exc

        for field in ("user_id", "device_fingerprint", "ip_address"):
            if field in claims and str(claims[field]) != str(payload.get(field)):
                raise SignatureVerificationError(f"JWT claim mismatch for '{field}'")
        return

    # 2. Detached base64 signature over canonical JSON
    try:
        sig_bytes = base64.b64decode(signature, validate=True)
    except Exception as exc:
        raise SignatureVerificationError("Malformed base64 signature") from exc

    public_key = serialization.load_pem_public_key(public_key_pem)
    message = canonical_payload_bytes(payload)

    try:
        if algorithm == "ES256":
            if not isinstance(public_key, ec.EllipticCurvePublicKey):
                raise SignatureVerificationError("Public key is not ECDSA for ES256")
            public_key.verify(sig_bytes, message, ec.ECDSA(hashes.SHA256()))
        elif algorithm == "RS256":
            if not isinstance(public_key, rsa.RSAPublicKey):
                raise SignatureVerificationError("Public key is not RSA for RS256")
            public_key.verify(sig_bytes, message, padding.PKCS1v15(), hashes.SHA256())
        else:
            raise SignatureVerificationError(f"Unsupported algorithm: {algorithm}")
    except InvalidSignature as exc:
        raise SignatureVerificationError("Cryptographic signature verification failed") from exc
