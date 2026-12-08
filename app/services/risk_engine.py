"""ONNX Runtime risk scoring engine with timeout protection and rule-based fallback."""

from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort
import structlog

from app.services.feature_extractor import FeatureVectorResult

logger = structlog.get_logger(__name__)

Decision = Literal["ALLOW", "CHALLENGE", "BLOCK"]


@dataclass(frozen=True, slots=True)
class RiskAssessment:
    """Final risk evaluation outcome."""

    decision: Decision
    risk_score: float
    reasons: list[str]
    model_used: str  # "onnx" or "rule_fallback"


class RiskEngine:
    """Executes sub-20ms ONNX inference and applies threshold policy."""

    def __init__(
        self,
        model_path: Path,
        timeout_ms: float = 18.0,
        challenge_threshold: float = 0.45,
        block_threshold: float = 0.75,
        fail_open_on_error: bool = True,
    ) -> None:
        self._model_path = model_path
        self._timeout_seconds = timeout_ms / 1000.0
        self._challenge_threshold = challenge_threshold
        self._block_threshold = block_threshold
        self._fail_open_on_error = fail_open_on_error

        self._session: ort.InferenceSession | None = None
        self._input_name: str = "float_input"
        self._calibration_k: float = 12.0
        self._calibration_offset: float = 0.0

    @property
    def is_loaded(self) -> bool:
        """Return True if the ONNX Runtime session is initialized."""
        return self._session is not None

    def load(self) -> None:
        """Load ONNX model and optional calibration metadata into memory."""
        if not self._model_path.exists():
            logger.warning("onnx_model_missing", path=str(self._model_path))
            return

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = 1
        sess_options.inter_op_num_threads = 1
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._session = ort.InferenceSession(
            str(self._model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        self._input_name = self._session.get_inputs()[0].name

        metadata_path = self._model_path.parent / "model_metadata.json"
        if metadata_path.exists():
            meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            self._calibration_k = float(meta.get("calibration_k", 12.0))
            self._calibration_offset = float(meta.get("calibration_offset", 0.0))

        # Warm up ONNX runtime session to eliminate first-request JIT overhead
        warmup = np.zeros((1, 8), dtype=np.float32)
        self._session.run(None, {self._input_name: warmup})
        logger.info("onnx_model_loaded", path=str(self._model_path))

    def _run_onnx_sync(self, vector: np.ndarray) -> float:
        """Run synchronous ONNX inference and return calibrated [0, 1] risk score."""
        assert self._session is not None
        outputs = self._session.run(None, {self._input_name: vector})
        raw_score = float(np.asarray(outputs[1], dtype=np.float32).reshape(-1)[0])
        exponent = self._calibration_k * (raw_score - self._calibration_offset)
        # Clamp exponent to avoid math.exp overflow
        exponent = max(-50.0, min(50.0, exponent))
        return 1.0 / (1.0 + math.exp(exponent))

    def _rule_based_score(self, features: FeatureVectorResult) -> float:
        """Deterministic fallback risk scorer if ONNX inference fails or times out."""
        score = 0.05
        if features.geo_jump_speed_kmh > 900.0:
            score += 0.50
        elif features.geo_jump_speed_kmh > 300.0:
            score += 0.25

        if features.req_count_1m >= 10.0:
            score += 0.35
        elif features.req_count_1m >= 5.0:
            score += 0.15

        if features.failure_ratio_5m >= 0.60:
            score += 0.30
        elif features.failure_ratio_5m >= 0.30:
            score += 0.15

        if features.device_mismatch >= 1.0:
            score += 0.15
        if features.auth_failed >= 1.0:
            score += 0.10

        return min(0.99, round(score, 4))

    def _collect_reasons(self, features: FeatureVectorResult, risk_score: float) -> list[str]:
        """Generate interpretable reason codes for audit logs and API consumers."""
        reasons: list[str] = []
        if features.geo_jump_speed_kmh > 900.0:
            reasons.append(f"impossible_travel_velocity ({features.geo_jump_speed_kmh:.0f} km/h)")
        if features.req_count_1m >= 6.0:
            reasons.append(f"high_1m_request_velocity ({int(features.req_count_1m)} req/min)")
        if features.failure_ratio_5m >= 0.50:
            reasons.append(f"elevated_5m_failure_ratio ({features.failure_ratio_5m:.2f})")
        if features.device_mismatch >= 1.0:
            reasons.append("unrecognized_device_fingerprint")
        if features.auth_failed >= 1.0:
            reasons.append("authentication_attempt_failed")
        if not reasons and risk_score >= self._challenge_threshold:
            reasons.append("ml_behavioral_anomaly")
        if not reasons:
            reasons.append("normal_behavior")
        return reasons

    def _policy_decision(self, risk_score: float) -> Decision:
        if risk_score > self._block_threshold:
            return "BLOCK"
        if risk_score >= self._challenge_threshold:
            return "CHALLENGE"
        return "ALLOW"

    async def evaluate(self, features: FeatureVectorResult) -> RiskAssessment:
        """Score feature vector via ONNX with timeout + deterministic fallback."""
        model_used = "onnx"
        risk_score: float

        if self._session is None:
            model_used = "rule_fallback"
            risk_score = self._rule_based_score(features)
        else:
            try:
                risk_score = await asyncio.wait_for(
                    asyncio.to_thread(self._run_onnx_sync, features.vector),
                    timeout=self._timeout_seconds,
                )
            except TimeoutError:
                logger.warning("onnx_inference_timeout", timeout_ms=self._timeout_seconds * 1000.0)
                model_used = "rule_fallback"
                risk_score = (
                    self._rule_based_score(features) if self._fail_open_on_error else 0.99
                )
            except Exception as exc:
                logger.error("onnx_inference_error", error=str(exc))
                model_used = "rule_fallback"
                risk_score = (
                    self._rule_based_score(features) if self._fail_open_on_error else 0.99
                )

        risk_score = round(max(0.0, min(1.0, risk_score)), 4)
        decision = self._policy_decision(risk_score)
        reasons = self._collect_reasons(features, risk_score)

        return RiskAssessment(
            decision=decision,
            risk_score=risk_score,
            reasons=reasons,
            model_used=model_used,
        )
