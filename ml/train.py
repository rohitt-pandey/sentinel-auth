"""Train IsolationForest pipeline and report Precision, Recall, F1, and ROC-AUC."""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.features import FEATURE_NAMES
from ml.generate_data import generate_synthetic_dataset


def raw_score_to_risk(raw_scores: np.ndarray, k: float = 12.0, offset: float = 0.0) -> np.ndarray:
    """Convert IsolationForest decision_function scores (higher=normal) to [0, 1] risk."""
    return 1.0 / (1.0 + np.exp(k * (raw_scores - offset)))


def train_and_evaluate(
    data_path: Path | None = None,
    artifacts_dir: Path = Path("ml/artifacts"),
    contamination: float = 0.10,
    seed: int = 42,
) -> dict[str, float]:
    """Train StandardScaler + IsolationForest pipeline and persist model + metrics."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    if data_path and data_path.exists():
        df = pd.read_csv(data_path)
    else:
        df = generate_synthetic_dataset(n_samples=20_000, anomaly_ratio=contamination, seed=seed)

    X = df[FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = df["is_anomaly"].to_numpy(dtype=np.int64)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "iforest",
                IsolationForest(
                    n_estimators=120,
                    max_samples=256,
                    contamination=contamination,
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipeline.fit(X_train)

    # IsolationForest: decision_function < 0 => anomaly
    raw_scores = pipeline.decision_function(X_test)
    # Calibrate sigmoid offset at 0.0 (sklearn's native decision boundary)
    risk_scores = raw_score_to_risk(raw_scores, k=12.0, offset=0.0)
    y_pred = (risk_scores >= 0.50).astype(np.int64)

    precision = float(precision_score(y_test, y_pred, zero_division=0))
    recall = float(recall_score(y_test, y_pred, zero_division=0))
    f1 = float(f1_score(y_test, y_pred, zero_division=0))
    roc_auc = float(roc_auc_score(y_test, risk_scores))

    metrics = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "test_samples": int(len(y_test)),
        "test_anomalies": int(y_test.sum()),
    }

    print("=== SentinelAuth IsolationForest Evaluation ===")
    print(classification_report(y_test, y_pred, target_names=["Normal", "Anomaly"]))
    print(f"ROC-AUC: {roc_auc:.4f}")

    model_pkl_path = artifacts_dir / "isolation_forest.pkl"
    with model_pkl_path.open("wb") as f:
        pickle.dump(pipeline, f)

    metadata = {
        "feature_names": FEATURE_NAMES,
        "calibration_k": 12.0,
        "calibration_offset": 0.0,
        "metrics": metrics,
    }
    metadata_path = artifacts_dir / "model_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"Saved trained pipeline -> {model_pkl_path}")
    print(f"Saved model metadata   -> {metadata_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SentinelAuth IsolationForest model.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("ml/artifacts/synthetic_auth_data.csv"),
        help="Input CSV path (generates synthetic data if missing)",
    )
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("ml/artifacts"),
        help="Directory to store model artifacts",
    )
    parser.add_argument("--contamination", type=float, default=0.10)
    args = parser.parse_args()

    train_and_evaluate(
        data_path=args.data,
        artifacts_dir=args.artifacts_dir,
        contamination=args.contamination,
    )


if __name__ == "__main__":
    main()
