"""Unit tests for ONNX RiskEngine scoring, latency, and rule-based fallback."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from app.services.feature_extractor import FeatureVectorResult
from app.services.risk_engine import RiskEngine


def _make_features(
    req_1m: float,
    req_5m: float,
    fail_ratio: float,
    geo_speed: float,
    device_mismatch: float,
    auth_failed: float,
) -> FeatureVectorResult:
    vec = np.array(
        [[req_1m, req_5m, fail_ratio, geo_speed, 0.5, 0.866, device_mismatch, auth_failed]],
        dtype=np.float32,
    )
    return FeatureVectorResult(
        vector=vec,
        req_count_1m=req_1m,
        req_count_5m=req_5m,
        failure_ratio_5m=fail_ratio,
        geo_jump_speed_kmh=geo_speed,
        time_sin=0.5,
        time_cos=0.866,
        device_mismatch=device_mismatch,
        auth_failed=auth_failed,
    )


async def test_risk_engine_onnx_scores_normal_and_attack() -> None:
    engine = RiskEngine(model_path=Path("ml/artifacts/isolation_forest.onnx"), timeout_ms=18.0)
    engine.load()
    assert engine.is_loaded is True

    normal = _make_features(1.0, 2.0, 0.0, 0.0, 0.0, 0.0)
    t0 = time.perf_counter()
    res_norm = await engine.evaluate(normal)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res_norm.model_used == "onnx"
    assert res_norm.decision == "ALLOW"
    assert res_norm.risk_score < 0.45
    assert elapsed_ms < 20.0

    attack = _make_features(25.0, 65.0, 0.92, 9500.0, 1.0, 1.0)
    res_attack = await engine.evaluate(attack)
    assert res_attack.model_used == "onnx"
    assert res_attack.decision in {"CHALLENGE", "BLOCK"}
    assert res_attack.risk_score >= 0.45


async def test_risk_engine_fallback_when_model_unloaded() -> None:
    engine = RiskEngine(model_path=Path("nonexistent.onnx"), timeout_ms=18.0)
    engine.load()
    assert engine.is_loaded is False

    attack = _make_features(15.0, 25.0, 0.8, 5000.0, 1.0, 1.0)
    res = await engine.evaluate(attack)
    assert res.model_used == "rule_fallback"
    assert res.decision == "BLOCK"
    assert res.risk_score > 0.75
