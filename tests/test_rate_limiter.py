"""Unit tests for the Redis atomic sliding-window rate limiter."""

from __future__ import annotations

from app.services.rate_limiter import SlidingWindowRateLimiter


async def test_rate_limiter_enforces_limit_and_isolates_subjects(fake_redis) -> None:
    limiter = SlidingWindowRateLimiter(
        redis_client=fake_redis,
        max_requests=3,
        window_seconds=60,
    )

    for i in range(3):
        res = await limiter.check("user_hash_a")
        assert res.allowed is True
        assert res.current_count == i + 1
        assert res.remaining == 3 - (i + 1)

    blocked = await limiter.check("user_hash_a")
    assert blocked.allowed is False
    assert blocked.remaining == 0
    assert blocked.retry_after_seconds >= 0.0

    # Different user hash should have an independent window
    other = await limiter.check("user_hash_b")
    assert other.allowed is True
    assert other.current_count == 1
