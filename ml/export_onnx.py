"""Export trained scikit-learn IsolationForest pipeline to ONNX and verify parity."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import onnxruntime as ort
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from ml.features import NUM_FEATURES


def export_to_onnx(
    pkl_path: Path = Path("ml/artifacts/isolation_forest.pkl"),
    onnx_path: Path = Path("ml/artifacts/isolation_forest.onnx"),
) -> Path:
    """Convert pickled sklearn Pipeline to ONNX and validate numerical parity."""
    if not pkl_path.exists():
        raise FileNotFoundError(f"Trained model not found at {pkl_path}. Run ml/train.py first.")

    with pkl_path.open("rb") as f:
        pipeline = pickle.load(f)

    initial_type = [("float_input", FloatTensorType([None, NUM_FEATURES]))]
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=initial_type,
        target_opset={"": 15, "ai.onnx.ml": 3},
    )

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(onnx_model.SerializeToString())

    # Verify ONNX Runtime output parity against scikit-learn
    sample = np.array(
        [
            [1.0, 2.0, 0.0, 0.0, 0.5, 0.866, 0.0, 0.0],
            [25.0, 70.0, 0.9, 5000.0, -0.5, -0.866, 1.0, 1.0],
        ],
        dtype=np.float32,
    )
    sk_scores = pipeline.decision_function(sample).astype(np.float32)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    outputs = session.run(None, {input_name: sample})
    # skl2onnx IsolationForest outputs: [labels, scores]
    ort_scores = np.asarray(outputs[1], dtype=np.float32).reshape(-1)

    max_diff = float(np.max(np.abs(sk_scores - ort_scores)))
    if max_diff > 1e-3:
        raise RuntimeError(f"ONNX parity check failed: max_diff={max_diff:.6f}")

    print(f"Exported ONNX model -> {onnx_path} ({onnx_path.stat().st_size / 1024:.1f} KB)")
    print(f"Parity check passed (max score diff: {max_diff:.2e})")
    return onnx_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export IsolationForest pipeline to ONNX.")
    parser.add_argument(
        "--pkl",
        type=Path,
        default=Path("ml/artifacts/isolation_forest.pkl"),
        help="Input pickle path",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("ml/artifacts/isolation_forest.onnx"),
        help="Output ONNX path",
    )
    args = parser.parse_args()
    export_to_onnx(pkl_path=args.pkl, onnx_path=args.out)


if __name__ == "__main__":
    main()
