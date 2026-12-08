"""FastAPI application entrypoint and lifespan resource management."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import structlog
from fastapi import FastAPI
from redis.asyncio import Redis

from app.api.v1.routes import router as v1_router
from app.core.config import Settings, get_settings
from app.core.logging import MetricsRecorder, RequestIDMiddleware, configure_logging
from app.db.session import DatabaseManager
from app.services.feature_extractor import FeatureExtractor
from app.services.rate_limiter import SlidingWindowRateLimiter
from app.services.risk_engine import RiskEngine

logger = structlog.get_logger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build and configure the SentinelAuth FastAPI application."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(cfg.log_level)

        app.state.settings = cfg
        app.state.metrics = MetricsRecorder()
        app.state.public_key_bytes = cfg.load_public_key_bytes()

        # Initialize Redis pool
        redis_client = Redis.from_url(cfg.redis_url, decode_responses=False)
        app.state.redis = redis_client
        app.state.rate_limiter = SlidingWindowRateLimiter(
            redis_client=redis_client,
            max_requests=cfg.rate_limit_max_requests,
            window_seconds=cfg.rate_limit_window_seconds,
        )
        app.state.feature_extractor = FeatureExtractor(redis_client=redis_client)

        # Initialize PostgreSQL async engine
        db_manager = DatabaseManager(
            database_url=cfg.database_url,
            pool_size=cfg.db_pool_size,
            max_overflow=cfg.db_max_overflow,
        )
        app.state.db = db_manager

        # Load & warm up ONNX Runtime model
        risk_engine = RiskEngine(
            model_path=cfg.onnx_model_path,
            timeout_ms=cfg.ml_inference_timeout_ms,
            challenge_threshold=cfg.risk_threshold_challenge,
            block_threshold=cfg.risk_threshold_block,
            fail_open_on_error=cfg.fail_open_on_ml_error,
        )
        risk_engine.load()
        app.state.risk_engine = risk_engine

        logger.info("sentinel_auth_started", env=cfg.app_env, onnx_loaded=risk_engine.is_loaded)
        try:
            yield
        finally:
            await redis_client.aclose()
            await db_manager.dispose()
            logger.info("sentinel_auth_stopped")

    application = FastAPI(
        title="SentinelAuth",
        description="Real-Time Authentication & Anomaly Detection Microservice",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.add_middleware(RequestIDMiddleware)
    application.include_router(v1_router)
    return application


app = create_app()
