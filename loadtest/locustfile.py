"""Locust load test: 80% normal auth traffic + 20% credential-stuffing / geo-jump attacks."""

from __future__ import annotations

import os
import random
from datetime import UTC, datetime
from pathlib import Path

from locust import HttpUser, between, task

from app.core.security import sign_payload_jwt

_PRIVATE_KEY_PATH = Path(os.getenv("AUTH_PRIVATE_KEY_PATH", "keys/private_key.pem"))
_PRIVATE_KEY_PEM = _PRIVATE_KEY_PATH.read_bytes() if _PRIVATE_KEY_PATH.exists() else b""


class SentinelAuthUser(HttpUser):
    """Simulates mixed normal and adversarial authentication traffic."""

    wait_time = between(0.05, 0.25)

    def _post_signed(self, payload: dict) -> None:
        if not _PRIVATE_KEY_PEM:
            raise RuntimeError(
                f"Private key not found at {_PRIVATE_KEY_PATH}. Run `python scripts/gen_keys.py`."
            )
        payload["signature"] = sign_payload_jwt(payload, _PRIVATE_KEY_PEM, algorithm="ES256")
        with self.client.post(
            "/api/v1/auth/verify",
            json=payload,
            catch_response=True,
        ) as resp:
            if resp.status_code in (200, 429):
                resp.success()
            else:
                resp.failure(f"Unexpected status {resp.status_code}: {resp.text}")

    @task(8)
    def normal_login(self) -> None:
        """80% normal user traffic from consistent geo & device."""
        user_idx = random.randint(1, 500)
        payload = {
            "user_id": f"user_{user_idx}@corp.local",
            "device_fingerprint": f"trusted_device_{user_idx % 5}",
            "ip_address": f"10.20.{user_idx % 250}.15",
            "geo": {"lat": 37.7749, "lon": -122.4194},
            "timestamp": datetime.now(UTC).isoformat(),
            "auth_success": True,
        }
        self._post_signed(payload)

    @task(2)
    def attack_traffic(self) -> None:
        """20% credential stuffing & impossible geo-jump attacks."""
        target_user = f"victim_{random.randint(1, 10)}@corp.local"
        payload = {
            "user_id": target_user,
            "device_fingerprint": f"bot_device_{random.randint(1, 10000)}",
            "ip_address": f"198.51.100.{random.randint(1, 254)}",
            "geo": {
                "lat": random.choice([51.5074, 35.6762, -33.8688]),
                "lon": random.choice([-0.1278, 139.6503, 151.2093]),
            },
            "timestamp": datetime.now(UTC).isoformat(),
            "auth_success": False,
        }
        self._post_signed(payload)
