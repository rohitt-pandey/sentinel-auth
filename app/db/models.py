"""SQLAlchemy 2.0 ORM models for anonymized authentication audit logs."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, Integer, String, func
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """Declarative base for SentinelAuth database models."""


class AuthAuditLog(Base):
    """Anonymized authentication verification audit record (zero raw PII)."""

    __tablename__ = "auth_audit_logs"

    id: Mapped[str] = mapped_column(
        String(36),
        primary_key=True,
        default=lambda: str(uuid.uuid4()),
    )
    request_id: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    user_hash: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    ip_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    device_hash: Mapped[str] = mapped_column(String(64), nullable=False)
    decision: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    risk_score: Mapped[float] = mapped_column(Float, nullable=False)
    reasons: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    geo_jump_speed_kmh: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    req_count_1m: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    latency_ms: Mapped[float] = mapped_column(Float, nullable=False)
    model_used: Mapped[str] = mapped_column(String(32), nullable=False, default="onnx")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(UTC),
        server_default=func.now(),
        index=True,
        nullable=False,
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize audit record for debugging or testing."""
        return {
            "id": self.id,
            "request_id": self.request_id,
            "user_hash": self.user_hash,
            "decision": self.decision,
            "risk_score": self.risk_score,
            "reasons": self.reasons,
            "latency_ms": self.latency_ms,
            "model_used": self.model_used,
        }
