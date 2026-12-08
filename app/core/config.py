"""Environment-driven application configuration using pydantic-settings."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "SentinelAuth"
    app_env: Literal["development", "staging", "production", "test"] = "development"
    log_level: str = "INFO"

    # Cryptography
    auth_signature_algorithm: Literal["ES256", "RS256"] = "ES256"
    auth_public_key_path: Path = Path("keys/public_key.pem")
    auth_public_key_pem: str | None = None
    timestamp_tolerance_seconds: int = Field(default=300, ge=1)

    # PII Anonymization
    hmac_secret_key: str = Field(
        default="dev-only-insecure-hmac-secret-change-in-prod",
        min_length=16,
    )

    # Redis & Rate Limiting
    redis_url: str = "redis://localhost:6379/0"
    rate_limit_max_requests: int = Field(default=30, ge=1)
    rate_limit_window_seconds: int = Field(default=60, ge=1)

    # PostgreSQL
    database_url: str = "postgresql+asyncpg://sentinel:sentinel@localhost:5432/sentinel_auth"
    db_pool_size: int = Field(default=10, ge=1)
    db_max_overflow: int = Field(default=20, ge=0)

    # ML Inference & Risk Policy
    onnx_model_path: Path = Path("ml/artifacts/isolation_forest.onnx")
    ml_inference_timeout_ms: float = Field(default=18.0, gt=0.0)
    risk_threshold_challenge: float = Field(default=0.45, ge=0.0, le=1.0)
    risk_threshold_block: float = Field(default=0.75, ge=0.0, le=1.0)
    fail_open_on_ml_error: bool = True

    def load_public_key_bytes(self) -> bytes:
        """Return PEM-encoded public key bytes from inline env or file path."""
        if self.auth_public_key_pem:
            return self.auth_public_key_pem.encode("utf-8")
        return self.auth_public_key_path.read_bytes()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
