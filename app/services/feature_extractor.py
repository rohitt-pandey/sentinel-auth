"""Real-time behavioral feature extraction from Redis state."""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime

import numpy as np
from redis.asyncio import Redis

_EARTH_RADIUS_KM = 6371.0
_MAX_GEO_SPEED_KMH = 20_000.0
_WINDOW_5M_MS = 300_000
_WINDOW_1M_MS = 60_000
_STATE_TTL_SECONDS = 86_400


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in kilometers between two WGS84 coordinates."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)

    a = (
        math.sin(d_phi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2.0) ** 2
    )
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(1.0 - a))
    return _EARTH_RADIUS_KM * c


@dataclass(frozen=True, slots=True)
class FeatureVectorResult:
    """Extracted ML feature tensor alongside interpretable signal values."""

    vector: np.ndarray  # shape (1, 8), dtype float32
    req_count_1m: float
    req_count_5m: float
    failure_ratio_5m: float
    geo_jump_speed_kmh: float
    time_sin: float
    time_cos: float
    device_mismatch: float
    auth_failed: float


class FeatureExtractor:
    """Extracts 8 real-time behavioral features from Redis without storing raw PII."""

    def __init__(self, redis_client: Redis) -> None:
        self._redis = redis_client

    async def extract_and_update(
        self,
        user_hash: str,
        device_hash: str,
        lat: float,
        lon: float,
        timestamp: datetime,
        auth_success: bool,
    ) -> FeatureVectorResult:
        """Read user history, compute features, and update Redis sliding state."""
        ts_utc = (
            timestamp.replace(tzinfo=UTC)
            if timestamp.tzinfo is None
            else timestamp.astimezone(UTC)
        )
        now_ms = int(ts_utc.timestamp() * 1000)
        cutoff_5m_ms = now_ms - _WINDOW_5M_MS
        cutoff_1m_ms = now_ms - _WINDOW_1M_MS

        vel_key = f"sentinel:vel:{user_hash}"
        state_key = f"sentinel:state:{user_hash}"

        # Phase 1: Read prior state & clean expired 5m entries in one pipeline
        async with self._redis.pipeline(transaction=False) as pipe:
            pipe.zremrangebyscore(vel_key, "-inf", cutoff_5m_ms)
            pipe.zrangebyscore(vel_key, cutoff_5m_ms, "+inf", withscores=True)
            pipe.hgetall(state_key)
            _, entries_5m, state = await pipe.execute()

        # Compute 1m and 5m velocity & failure ratio (including current request)
        total_5m = len(entries_5m) + 1
        total_1m = 1
        failures_5m = 0 if auth_success else 1

        for raw_member, score in entries_5m:
            member_str = (
                raw_member.decode("utf-8")
                if isinstance(raw_member, bytes)
                else str(raw_member)
            )
            if float(score) >= cutoff_1m_ms:
                total_1m += 1
            if member_str.endswith(":1"):
                failures_5m += 1

        failure_ratio_5m = failures_5m / total_5m

        # Decode Redis hash state (supports both bytes and str clients)
        decoded_state = {
            (k.decode("utf-8") if isinstance(k, bytes) else k): (
                v.decode("utf-8") if isinstance(v, bytes) else v
            )
            for k, v in state.items()
        }

        geo_jump_speed_kmh = 0.0
        device_mismatch = 0.0

        if decoded_state:
            prev_lat = float(decoded_state["last_lat"])
            prev_lon = float(decoded_state["last_lon"])
            prev_ts_ms = int(decoded_state["last_ts_ms"])
            prev_device = decoded_state["last_device_hash"]

            if prev_device != device_hash:
                device_mismatch = 1.0

            elapsed_ms = max(now_ms - prev_ts_ms, 1_000)  # floor 1s to avoid div-by-zero
            distance_km = haversine_km(prev_lat, prev_lon, lat, lon)
            if distance_km > 1.0:  # ignore GPS jitter < 1 km
                elapsed_hours = elapsed_ms / 3_600_000.0
                geo_jump_speed_kmh = min(distance_km / elapsed_hours, _MAX_GEO_SPEED_KMH)

        # Cyclical time-of-day encoding
        hour_frac = ts_utc.hour + ts_utc.minute / 60.0 + ts_utc.second / 3600.0
        time_sin = math.sin(2.0 * math.pi * hour_frac / 24.0)
        time_cos = math.cos(2.0 * math.pi * hour_frac / 24.0)
        auth_failed = 0.0 if auth_success else 1.0

        # Phase 2: Persist current event to Redis
        fail_flag = "0" if auth_success else "1"
        member = f"{now_ms}:{uuid.uuid4().hex[:10]}:{fail_flag}"
        async with self._redis.pipeline(transaction=False) as pipe:
            pipe.zadd(vel_key, {member: now_ms})
            pipe.expire(vel_key, 300)
            pipe.hset(
                state_key,
                mapping={
                    "last_lat": str(lat),
                    "last_lon": str(lon),
                    "last_ts_ms": str(now_ms),
                    "last_device_hash": device_hash,
                },
            )
            pipe.expire(state_key, _STATE_TTL_SECONDS)
            await pipe.execute()

        vector = np.array(
            [
                [
                    float(total_1m),
                    float(total_5m),
                    float(failure_ratio_5m),
                    float(geo_jump_speed_kmh),
                    float(time_sin),
                    float(time_cos),
                    float(device_mismatch),
                    float(auth_failed),
                ]
            ],
            dtype=np.float32,
        )

        return FeatureVectorResult(
            vector=vector,
            req_count_1m=float(total_1m),
            req_count_5m=float(total_5m),
            failure_ratio_5m=float(failure_ratio_5m),
            geo_jump_speed_kmh=float(geo_jump_speed_kmh),
            time_sin=float(time_sin),
            time_cos=float(time_cos),
            device_mismatch=float(device_mismatch),
            auth_failed=float(auth_failed),
        )
