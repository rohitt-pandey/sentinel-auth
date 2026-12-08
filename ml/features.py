"""Shared feature schema for ML training and real-time inference."""

FEATURE_NAMES: list[str] = [
    "req_count_1m",
    "req_count_5m",
    "failure_ratio_5m",
    "geo_jump_speed_kmh",
    "time_sin",
    "time_cos",
    "device_mismatch",
    "auth_failed",
]

NUM_FEATURES: int = len(FEATURE_NAMES)
