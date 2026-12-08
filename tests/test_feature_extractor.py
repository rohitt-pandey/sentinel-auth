"""Unit tests for real-time behavioral feature extraction and Haversine geo-jump."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from app.services.feature_extractor import FeatureExtractor, haversine_km


def test_haversine_nyc_to_london() -> None:
    dist = haversine_km(40.7128, -74.0060, 51.5074, -0.1278)
    assert 5500.0 < dist < 5650.0


async def test_feature_extractor_detects_geo_jump_and_device_mismatch(fake_redis) -> None:
    extractor = FeatureExtractor(redis_client=fake_redis)
    t0 = datetime(2026, 12, 6, 12, 0, 0, tzinfo=UTC)

    # First login from New York
    f1 = await extractor.extract_and_update(
        user_hash="hash_u1",
        device_hash="dev_1",
        lat=40.7128,
        lon=-74.0060,
        timestamp=t0,
        auth_success=True,
    )
    assert f1.req_count_1m == 1.0
    assert f1.geo_jump_speed_kmh == 0.0
    assert f1.device_mismatch == 0.0
    assert f1.vector.shape == (1, 8)

    # Second login 3 minutes later from London with a new device and failed auth
    t1 = t0 + timedelta(minutes=3)
    f2 = await extractor.extract_and_update(
        user_hash="hash_u1",
        device_hash="dev_unknown",
        lat=51.5074,
        lon=-0.1278,
        timestamp=t1,
        auth_success=False,
    )
    assert f2.req_count_5m == 2.0
    assert f2.failure_ratio_5m == 0.5
    assert f2.device_mismatch == 1.0
    assert f2.auth_failed == 1.0
    assert f2.geo_jump_speed_kmh > 10_000.0
