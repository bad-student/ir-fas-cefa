"""Edge deployment inference wrapper for single-modal IR ONNX models."""

from __future__ import annotations

import argparse
import json
import warnings
from typing import Dict, List, Optional, Sequence

import cv2
import numpy as np
import onnxruntime as ort

from ir_fas.preprocess import apply_foreground_clahe


def preprocess_ir_face(
    ir_face: np.ndarray,
    input_size: int = 128,
    use_clahe: bool = False,
) -> np.ndarray:
    """Preprocess an IR face crop (H, W) or (H, W, C) into [1, input_size, input_size] float32."""
    if ir_face is None or ir_face.size == 0:
        raise ValueError("Input IR face image is empty or None.")
    if ir_face.dtype == np.uint16:
        max_v = max(float(ir_face.max()), 1.0)
        ir_face = np.clip((ir_face.astype(np.float32) / max_v) * 255.0, 0, 255).astype(
            np.uint8
        )
    if ir_face.ndim == 3:
        ir_face = cv2.cvtColor(ir_face, cv2.COLOR_BGR2GRAY)

    resized = cv2.resize(ir_face, (input_size, input_size), interpolation=cv2.INTER_AREA)
    if use_clahe:
        resized = apply_foreground_clahe(resized, clip_limit=2.0, tile_grid_size=(8, 8))

    norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
    return norm[None, :, :]


class IRLivenessONNXPredictor:
    """Lightweight single-channel IR anti-spoofing predictor for edge devices."""

    def __init__(
        self,
        onnx_path: str,
        input_size: int = 128,
        threshold: Optional[float] = None,
        use_clahe: Optional[bool] = None,
        providers: Optional[Sequence[str]] = None,
    ) -> None:
        self.onnx_path = onnx_path
        self.input_size = input_size

        available = set(ort.get_available_providers())
        if providers:
            selected = [p for p in providers if p in available]
            if not selected:
                selected = ["CPUExecutionProvider"]
        else:
            selected = ["CPUExecutionProvider"]

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            onnx_path,
            sess_options=sess_opts,
            providers=selected,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.threshold = self._resolve_threshold(threshold)
        self.use_clahe = self._resolve_use_clahe(use_clahe)

    def _resolve_use_clahe(self, use_clahe: Optional[bool]) -> bool:
        """确定是否启用前景 CLAHE：显式参数 > ONNX 元数据 use_clahe > False。"""
        if use_clahe is not None:
            return bool(use_clahe)
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        raw = meta.get("use_clahe")
        if raw is not None:
            return raw.strip().lower() in ("1", "true", "yes")
        return False

    def _resolve_threshold(self, threshold: Optional[float]) -> float:
        """确定判决阈值：显式参数 > ONNX 元数据 decision_threshold > 0.5。"""
        if threshold is not None:
            return float(threshold)
        meta = self.session.get_modelmeta().custom_metadata_map or {}
        raw = meta.get("decision_threshold")
        if raw is not None:
            try:
                return float(raw)
            except ValueError:
                pass
        warnings.warn(
            "ONNX 未携带 decision_threshold，回退 0.5；建议在开发集上校准后写入元数据",
            stacklevel=2,
        )
        return 0.5

    def predict_batch(self, ir_crops: List[np.ndarray]) -> List[Dict[str, object]]:
        if not ir_crops:
            return []
        batch = np.stack(
            [
                preprocess_ir_face(img, self.input_size, self.use_clahe)
                for img in ir_crops
            ],
            axis=0,
        ).astype(np.float32)
        logits = self.session.run(None, {self.input_name: batch})[0]
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        probs = np.exp(shifted) / np.sum(np.exp(shifted), axis=1, keepdims=True)

        results: List[Dict[str, object]] = []
        for i in range(len(ir_crops)):
            p_real = float(probs[i, 0])
            p_spoof = float(probs[i, 1])
            is_real = p_real >= self.threshold
            results.append(
                {
                    "is_real": is_real,
                    "status": "real" if is_real else "spoof",
                    "real_prob": p_real,
                    "spoof_prob": p_spoof,
                    "real_logit": float(logits[i, 0]),
                    "spoof_logit": float(logits[i, 1]),
                }
            )
        return results

    def predict(self, ir_crop: np.ndarray) -> Dict[str, object]:
        return self.predict_batch([ir_crop])[0]

    def predict_file(self, image_path: str) -> Dict[str, object]:
        img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Failed to read IR image: {image_path}")
        return self.predict(img)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run edge IR face anti-spoofing inference with an ONNX model"
    )
    parser.add_argument("--onnx", type=str, required=True, help="Path to FP32 or INT8 ONNX model")
    parser.add_argument("--image", type=str, required=True, help="Path to IR face crop image")
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="判决阈值；缺省时读取 ONNX 元数据 decision_threshold，最后回退 0.5",
    )
    parser.add_argument(
        "--clahe",
        action="store_true",
        default=None,
        help="强制开启前景 CLAHE（缺省自动读取 ONNX 元数据 use_clahe）",
    )
    args = parser.parse_args()

    predictor = IRLivenessONNXPredictor(
        onnx_path=args.onnx,
        input_size=args.input_size,
        threshold=args.threshold,
        use_clahe=args.clahe,
    )
    result = predictor.predict_file(args.image)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
