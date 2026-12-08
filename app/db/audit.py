"""Non-blocking background audit logger for anonymized auth events."""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from app.db.models import AuthAuditLog
from app.db.session import DatabaseManager

logger = structlog.get_logger(__name__)


@dataclass(frozen=True, slots=True)
class AuditEvent:
    """Anonymized audit payload queued for asynchronous PostgreSQL persistence."""

    request_id: str
    user_hash: str
    ip_hash: str
    device_hash: str
    decision: str
    risk_score: float
    reasons: list[str]
    geo_jump_speed_kmh: float
    req_count_1m: int
    latency_ms: float
    model_used: str


async def persist_audit_event(db: DatabaseManager, event: AuditEvent) -> None:
    """Persist an anonymized `AuthAuditLog` row in the background."""
    try:
        async with db.session_factory() as session:
            row = AuthAuditLog(
                request_id=event.request_id,
                user_hash=event.user_hash,
                ip_hash=event.ip_hash,
                device_hash=event.device_hash,
                decision=event.decision,
                risk_score=event.risk_score,
                reasons=event.reasons,
                geo_jump_speed_kmh=event.geo_jump_speed_kmh,
                req_count_1m=event.req_count_1m,
                latency_ms=event.latency_ms,
                model_used=event.model_used,
            )
            session.add(row)
            await session.commit()
    except Exception as exc:
        logger.error(
            "audit_log_persist_failed",
            request_id=event.request_id,
            error=str(exc),
        )
