"""Create auth_audit_logs table.

Revision ID: 0001_create_audit_logs
Revises:
Create Date: 2026-12-06
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0001_create_audit_logs"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "auth_audit_logs",
        sa.Column("id", sa.String(length=36), primary_key=True),
        sa.Column("request_id", sa.String(length=64), nullable=False),
        sa.Column("user_hash", sa.String(length=64), nullable=False),
        sa.Column("ip_hash", sa.String(length=64), nullable=False),
        sa.Column("device_hash", sa.String(length=64), nullable=False),
        sa.Column("decision", sa.String(length=16), nullable=False),
        sa.Column("risk_score", sa.Float(), nullable=False),
        sa.Column("reasons", sa.JSON(), nullable=False),
        sa.Column("geo_jump_speed_kmh", sa.Float(), nullable=False),
        sa.Column("req_count_1m", sa.Integer(), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("model_used", sa.String(length=32), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
    )
    op.create_index("ix_auth_audit_logs_request_id", "auth_audit_logs", ["request_id"])
    op.create_index("ix_auth_audit_logs_user_hash", "auth_audit_logs", ["user_hash"])
    op.create_index("ix_auth_audit_logs_decision", "auth_audit_logs", ["decision"])
    op.create_index("ix_auth_audit_logs_created_at", "auth_audit_logs", ["created_at"])


def downgrade() -> None:
    op.drop_index("ix_auth_audit_logs_created_at", table_name="auth_audit_logs")
    op.drop_index("ix_auth_audit_logs_decision", table_name="auth_audit_logs")
    op.drop_index("ix_auth_audit_logs_user_hash", table_name="auth_audit_logs")
    op.drop_index("ix_auth_audit_logs_request_id", table_name="auth_audit_logs")
    op.drop_table("auth_audit_logs")
