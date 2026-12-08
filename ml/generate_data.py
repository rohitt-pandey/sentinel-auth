"""Generate synthetic authentication telemetry for IsolationForest training and evaluation."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from ml.features import FEATURE_NAMES


def generate_synthetic_dataset(
    n_samples: int = 20_000,
    anomaly_ratio: float = 0.10,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate labeled synthetic auth feature vectors (0 = normal, 1 = anomaly)."""
    rng = np.random.default_rng(seed)
    n_anom = int(n_samples * anomaly_ratio)
    n_norm = n_samples - n_anom

    # --- Normal authentication traffic ---
    # Low request velocity, low failure ratio, realistic travel speeds, familiar devices
    norm_req_1m = rng.poisson(lam=1.2, size=n_norm).astype(np.float32) + 1.0
    norm_req_5m = norm_req_1m + rng.poisson(lam=1.5, size=n_norm).astype(np.float32)
    norm_fail_ratio = np.clip(rng.beta(a=1.1, b=12.0, size=n_norm), 0.0, 0.35).astype(np.float32)
    # Most logins have 0 geo jump or short commute (< 120 km/h)
    zero_jump_mask = rng.random(n_norm) < 0.75
    norm_geo_speed = np.where(
        zero_jump_mask,
        0.0,
        rng.exponential(scale=35.0, size=n_norm),
    ).astype(np.float32)
    norm_geo_speed = np.clip(norm_geo_speed, 0.0, 250.0)

    # Normal hours centered around daytime (8am - 10pm)
    norm_hours = np.clip(rng.normal(loc=14.0, scale=4.0, size=n_norm), 0.0, 23.99)
    norm_time_sin = np.sin(2.0 * math.pi * norm_hours / 24.0).astype(np.float32)
    norm_time_cos = np.cos(2.0 * math.pi * norm_hours / 24.0).astype(np.float32)

    norm_device_mismatch = (rng.random(n_norm) < 0.04).astype(np.float32)
    norm_auth_failed = (rng.random(n_norm) < 0.05).astype(np.float32)

    normal_df = pd.DataFrame(
        {
            "req_count_1m": norm_req_1m,
            "req_count_5m": norm_req_5m,
            "failure_ratio_5m": norm_fail_ratio,
            "geo_jump_speed_kmh": norm_geo_speed,
            "time_sin": norm_time_sin,
            "time_cos": norm_time_cos,
            "device_mismatch": norm_device_mismatch,
            "auth_failed": norm_auth_failed,
            "is_anomaly": np.zeros(n_norm, dtype=np.int64),
        }
    )

    # --- Anomalous traffic: 50% credential stuffing / brute force, 50% impossible travel ---
    n_stuff = n_anom // 2
    n_travel = n_anom - n_stuff

    # 1. Credential stuffing / velocity spike
    stuff_req_1m = rng.integers(8, 35, size=n_stuff).astype(np.float32)
    stuff_req_5m = stuff_req_1m + rng.integers(10, 60, size=n_stuff).astype(np.float32)
    stuff_fail_ratio = rng.uniform(0.65, 1.0, size=n_stuff).astype(np.float32)
    stuff_geo_speed = rng.uniform(0.0, 500.0, size=n_stuff).astype(np.float32)
    stuff_hours = rng.uniform(0.0, 24.0, size=n_stuff)
    stuff_df = pd.DataFrame(
        {
            "req_count_1m": stuff_req_1m,
            "req_count_5m": stuff_req_5m,
            "failure_ratio_5m": stuff_fail_ratio,
            "geo_jump_speed_kmh": stuff_geo_speed,
            "time_sin": np.sin(2.0 * math.pi * stuff_hours / 24.0).astype(np.float32),
            "time_cos": np.cos(2.0 * math.pi * stuff_hours / 24.0).astype(np.float32),
            "device_mismatch": (rng.random(n_stuff) < 0.80).astype(np.float32),
            "auth_failed": (rng.random(n_stuff) < 0.85).astype(np.float32),
            "is_anomaly": np.ones(n_stuff, dtype=np.int64),
        }
    )

    # 2. Impossible geo-jump / account takeover
    travel_req_1m = rng.integers(2, 10, size=n_travel).astype(np.float32)
    travel_req_5m = travel_req_1m + rng.integers(1, 12, size=n_travel).astype(np.float32)
    travel_fail_ratio = rng.uniform(0.20, 0.85, size=n_travel).astype(np.float32)
    travel_geo_speed = rng.uniform(1200.0, 15000.0, size=n_travel).astype(np.float32)
    travel_hours = rng.uniform(0.0, 24.0, size=n_travel)
    travel_df = pd.DataFrame(
        {
            "req_count_1m": travel_req_1m,
            "req_count_5m": travel_req_5m,
            "failure_ratio_5m": travel_fail_ratio,
            "geo_jump_speed_kmh": travel_geo_speed,
            "time_sin": np.sin(2.0 * math.pi * travel_hours / 24.0).astype(np.float32),
            "time_cos": np.cos(2.0 * math.pi * travel_hours / 24.0).astype(np.float32),
            "device_mismatch": (rng.random(n_travel) < 0.90).astype(np.float32),
            "auth_failed": (rng.random(n_travel) < 0.50).astype(np.float32),
            "is_anomaly": np.ones(n_travel, dtype=np.int64),
        }
    )

    df = pd.concat([normal_df, stuff_df, travel_df], ignore_index=True)
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df[[*FEATURE_NAMES, "is_anomaly"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic auth dataset.")
    parser.add_argument("--samples", type=int, default=20_000, help="Total rows to generate")
    parser.add_argument("--anomaly-ratio", type=float, default=0.10, help="Fraction of anomalies")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("ml/artifacts/synthetic_auth_data.csv"),
        help="Output CSV path",
    )
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_dataset(
        n_samples=args.samples,
        anomaly_ratio=args.anomaly_ratio,
    )
    df.to_csv(args.out, index=False)
    print(f"Generated {len(df)} samples ({df['is_anomaly'].sum()} anomalies) -> {args.out}")


if __name__ == "__main__":
    main()
