"""Atomic Redis Sorted-Set sliding-window rate limiter using Lua scripting."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import structlog
from redis.asyncio import Redis

logger = structlog.get_logger(__name__)

# Atomic sliding-window rate limiter using Redis ZSET.
# KEYS[1] = rate limit key
# ARGV[1] = now_ms
# ARGV[2] = window_ms
# ARGV[3] = max_requests
# ARGV[4] = unique member id
_SLIDING_WINDOW_LUA = """
local key = KEYS[1]
local now_ms = tonumber(ARGV[1])
local window_ms = tonumber(ARGV[2])
local max_requests = tonumber(ARGV[3])
local member = ARGV[4]

local cutoff = now_ms - window_ms
redis.call('ZREMRANGEBYSCORE', key, '-inf', cutoff)

local current = redis.call('ZCARD', key)
if current >= max_requests then
    local oldest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    local retry_ms = window_ms
    if #oldest >= 2 then
        retry_ms = math.max(0, window_ms - (now_ms - tonumber(oldest[2])))
    end
    return {0, current, 0, retry_ms}
end

redis.call('ZADD', key, now_ms, member)
redis.call('PEXPIRE', key, window_ms)
local remaining = max_requests - (current + 1)
return {1, current + 1, remaining, 0}
"""


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    """Outcome of a sliding-window rate limit check."""

    allowed: bool
    current_count: int
    remaining: int
    retry_after_seconds: float


class SlidingWindowRateLimiter:
    """Distributed sliding-window rate limiter backed by Redis Lua execution."""

    def __init__(
        self,
        redis_client: Redis,
        max_requests: int = 30,
        window_seconds: int = 60,
        key_prefix: str = "sentinel:rl",
    ) -> None:
        self._redis = redis_client
        self._max_requests = max_requests
        self._window_ms = window_seconds * 1000
        self._key_prefix = key_prefix
        self._script = self._redis.register_script(_SLIDING_WINDOW_LUA)

    async def check(self, subject_hash: str) -> RateLimitResult:
        """Check and record a request for `subject_hash` atomically."""
        key = f"{self._key_prefix}:{subject_hash}"
        now_ms = int(time.time() * 1000)
        member = f"{now_ms}:{uuid.uuid4().hex[:12]}"

        result = await self._script(
            keys=[key],
            args=[now_ms, self._window_ms, self._max_requests, member],
        )
        allowed = bool(int(result[0]))
        current_count = int(result[1])
        remaining = int(result[2])
        retry_after_seconds = round(int(result[3]) / 1000.0, 2)

        if not allowed:
            logger.warning(
                "rate_limit_exceeded",
                subject_hash=subject_hash[:12],
                current_count=current_count,
                retry_after_seconds=retry_after_seconds,
            )

        return RateLimitResult(
            allowed=allowed,
            current_count=current_count,
            remaining=remaining,
            retry_after_seconds=retry_after_seconds,
        )
