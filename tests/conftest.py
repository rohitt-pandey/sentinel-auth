"""Shared pytest fixtures: ephemeral keys, in-memory Redis fake, and async SQLite DB."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec

from app.core.config import Settings
from app.core.logging import MetricsRecorder
from app.db.session import DatabaseManager
from app.services.feature_extractor import FeatureExtractor
from app.services.rate_limiter import SlidingWindowRateLimiter
from app.services.risk_engine import RiskEngine


class FakePipeline:
    """Minimal async Redis pipeline supporting ZSET and HASH commands for tests."""

    def __init__(self, store: FakeRedis) -> None:
        self._store = store
        self._ops: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    async def __aenter__(self) -> FakePipeline:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def zremrangebyscore(self, key: str, min_score: Any, max_score: Any) -> FakePipeline:
        self._ops.append(("zremrangebyscore", (key, min_score, max_score), {}))
        return self

    def zrangebyscore(
        self, key: str, min_score: Any, max_score: Any, withscores: bool = False
    ) -> FakePipeline:
        self._ops.append(("zrangebyscore", (key, min_score, max_score), {"withscores": withscores}))
        return self

    def hgetall(self, key: str) -> FakePipeline:
        self._ops.append(("hgetall", (key,), {}))
        return self

    def zadd(self, key: str, mapping: dict[str, float]) -> FakePipeline:
        self._ops.append(("zadd", (key, mapping), {}))
        return self

    def expire(self, key: str, seconds: int) -> FakePipeline:
        self._ops.append(("expire", (key, seconds), {}))
        return self

    def hset(self, key: str, mapping: dict[str, str]) -> FakePipeline:
        self._ops.append(("hset", (key, mapping), {}))
        return self

    async def execute(self) -> list[Any]:
        results = []
        for op, args, kwargs in self._ops:
            method = getattr(self._store, f"_sync_{op}")
            results.append(method(*args, **kwargs))
        self._ops.clear()
        return results


class FakeLuaScript:
    """Simulates the atomic sliding-window Lua script against FakeRedis."""

    def __init__(self, store: FakeRedis) -> None:
        self._store = store

    async def __call__(self, keys: list[str], args: list[Any]) -> list[int]:
        key = keys[0]
        now_ms = int(args[0])
        window_ms = int(args[1])
        max_requests = int(args[2])
        member = str(args[3])

        cutoff = now_ms - window_ms
        self._store._sync_zremrangebyscore(key, "-inf", cutoff)
        zset = self._store.zsets[key]
        current = len(zset)
        if current >= max_requests:
            oldest_score = min(zset.values()) if zset else now_ms
            retry_ms = max(0, int(window_ms - (now_ms - oldest_score)))
            return [0, current, 0, retry_ms]

        zset[member] = float(now_ms)
        remaining = max_requests - (current + 1)
        return [1, current + 1, remaining, 0]


class FakeRedis:
    """In-memory async Redis replacement for fast deterministic unit & integration tests."""

    def __init__(self) -> None:
        self.zsets: dict[str, dict[str, float]] = defaultdict(dict)
        self.hashes: dict[str, dict[str, str]] = defaultdict(dict)

    def pipeline(self, transaction: bool = False) -> FakePipeline:
        return FakePipeline(self)

    def register_script(self, script: str) -> FakeLuaScript:
        return FakeLuaScript(self)

    async def ping(self) -> bool:
        return True

    async def aclose(self) -> None:
        return None

    def _parse_bound(self, bound: Any, default: float) -> float:
        if bound == "-inf":
            return float("-inf")
        if bound == "+inf":
            return float("inf")
        return float(bound)

    def _sync_zremrangebyscore(self, key: str, min_score: Any, max_score: Any) -> int:
        lo = self._parse_bound(min_score, float("-inf"))
        hi = self._parse_bound(max_score, float("inf"))
        zset = self.zsets[key]
        to_del = [m for m, s in zset.items() if lo <= s <= hi]
        for m in to_del:
            del zset[m]
        return len(to_del)

    def _sync_zrangebyscore(
        self, key: str, min_score: Any, max_score: Any, withscores: bool = False
    ) -> list[Any]:
        lo = self._parse_bound(min_score, float("-inf"))
        hi = self._parse_bound(max_score, float("inf"))
        items = [(m, s) for m, s in self.zsets[key].items() if lo <= s <= hi]
        items.sort(key=lambda x: x[1])
        if withscores:
            return items
        return [m for m, _ in items]

    def _sync_hgetall(self, key: str) -> dict[str, str]:
        return dict(self.hashes.get(key, {}))

    def _sync_zadd(self, key: str, mapping: dict[str, float]) -> int:
        self.zsets[key].update(mapping)
        return len(mapping)

    def _sync_expire(self, key: str, seconds: int) -> bool:
        return True

    def _sync_hset(self, key: str, mapping: dict[str, str]) -> int:
        self.hashes[key].update(mapping)
        return len(mapping)


@pytest.fixture
def es256_keys() -> tuple[bytes, bytes]:
    """Generate an ephemeral ES256 private/public PEM keypair."""
    private_key = ec.generate_private_key(ec.SECP256R1())
    priv_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    pub_pem = private_key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )
    return priv_pem, pub_pem


@pytest.fixture
def fake_redis() -> FakeRedis:
    """Return a clean in-memory Redis instance."""
    return FakeRedis()


@pytest.fixture
async def sqlite_db() -> DatabaseManager:
    """Create an async in-memory SQLite database with SentinelAuth tables."""
    db = DatabaseManager("sqlite+aiosqlite:///:memory:")
    await db.create_tables()
    yield db
    await db.dispose()


@pytest.fixture
def test_settings(es256_keys: tuple[bytes, bytes]) -> Settings:
    """Return Settings configured for isolated testing."""
    _, pub_pem = es256_keys
    return Settings(
        app_env="test",
        auth_signature_algorithm="ES256",
        auth_public_key_pem=pub_pem.decode("utf-8"),
        hmac_secret_key="test-hmac-secret-key-at-least-32-bytes-long",
        rate_limit_max_requests=5,
        rate_limit_window_seconds=60,
        database_url="sqlite+aiosqlite:///:memory:",
        onnx_model_path=Path("ml/artifacts/isolation_forest.onnx"),
    )


@pytest.fixture
def wired_app_components(
    test_settings: Settings,
    fake_redis: FakeRedis,
    sqlite_db: DatabaseManager,
):
    """Return a dictionary of wired services for API integration tests."""
    risk_engine = RiskEngine(
        model_path=test_settings.onnx_model_path,
        timeout_ms=test_settings.ml_inference_timeout_ms,
        challenge_threshold=test_settings.risk_threshold_challenge,
        block_threshold=test_settings.risk_threshold_block,
    )
    risk_engine.load()
    return {
        "settings": test_settings,
        "redis": fake_redis,
        "db": sqlite_db,
        "rate_limiter": SlidingWindowRateLimiter(
            redis_client=fake_redis,
            max_requests=test_settings.rate_limit_max_requests,
            window_seconds=test_settings.rate_limit_window_seconds,
        ),
        "feature_extractor": FeatureExtractor(redis_client=fake_redis),
        "risk_engine": risk_engine,
        "metrics": MetricsRecorder(),
        "public_key_bytes": test_settings.load_public_key_bytes(),
    }
