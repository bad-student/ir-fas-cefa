"""Comprehensive ISO/IEC 30107-3 evaluation for IR-MiniFASNet-CDC (PyTorch & ONNX).

Usage:
    python scripts/evaluate.py \
        --data-root /data/CASIA-SURF-CeFA \
        --test-protocol /data/CASIA-SURF-CeFA/phase2/4@1_dev_ref.txt \
        --checkpoint ./output/ir_cefa_4_1/checkpoint_best.pth \
        --onnx-fp32 ./models/ir_cefa_fp32.onnx \
        --onnx-int8 ./models/ir_cefa_int8.onnx \
        --stress-eval-6attacks \
        --output-json ./output/ir_cefa_4_1/eval_report.json

    注意：4@N_test_res.txt 是官方无标签提交模板，不能用于本地指标评测；
    本地评测请使用带标签的 4@N_dev_ref.txt。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from export_onnx_int8 import load_trained_model
from ir_fas.dataset import (
    CASIACeFAIRDataset,
    IRSpoofAugmentor,
    SyntheticIRCeFADataset,
    load_cefa_protocol,
)
from ir_fas.metrics import compute_iso_metrics


def _read_onnx_threshold(onnx_path: str) -> Optional[float]:
    """读取导出时写入 ONNX 元数据的判决阈值。"""
    import onnx

    model = onnx.load(onnx_path, load_external_data=False)
    raw = {p.key: p.value for p in model.metadata_props}.get("decision_threshold")
    if raw is None:
        return None
    try:
        return float(raw)
    except ValueError:
        return None


def _resolve_threshold(
    threshold: Optional[float],
    onnx_paths: List[Optional[str]],
    ckpt_threshold: Optional[float] = None,
) -> float:
    """确定固定工作点：显式参数 > checkpoint 配置 > ONNX 元数据 > 0.5，不使用被测数据的 EER。"""
    if threshold is not None:
        return float(threshold)
    if ckpt_threshold is not None:
        return float(ckpt_threshold)
    for path in onnx_paths:
        if path:
            value = _read_onnx_threshold(path)
            if value is not None:
                return value
    print(
        "[Warn] 未指定 --threshold 且 checkpoint/ONNX 均未携带 decision_threshold，"
        "回退 0.5；建议在开发集上校准后显式传入"
    )
    return 0.5


def _checkpoint_decision_threshold(checkpoint_path: str) -> Optional[float]:
    """读取 checkpoint 配置中的 decision_threshold（config 缺失或非法时返回 None）。"""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", ckpt.get("args", {}))
    raw = cfg.get("decision_threshold") if isinstance(cfg, dict) else None
    if raw is None:
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _softmax_real_prob(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_v = np.exp(shifted)
    probs = exp_v / np.sum(exp_v, axis=1, keepdims=True)
    return probs[:, 0]


def infer_pytorch(
    model: torch.nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    model.eval()
    ys: List[int] = []
    scores: List[float] = []
    atks: List[str] = []
    with torch.no_grad():
        for ir_img, _, _, labels, atk_types in loader:
            logits = model(ir_img.to(device))
            probs = F.softmax(logits, dim=1)[:, 0].cpu().numpy()
            scores.extend(probs.tolist())
            ys.extend(labels.numpy().tolist())
            atks.extend(list(atk_types))
    return np.asarray(ys), np.asarray(scores), atks


def infer_onnx(
    onnx_path: str, loader: DataLoader
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    ys: List[int] = []
    scores: List[float] = []
    atks: List[str] = []
    for ir_img, _, _, labels, atk_types in loader:
        logits = sess.run(None, {input_name: ir_img.numpy()})[0]
        probs = _softmax_real_prob(logits)
        scores.extend(probs.tolist())
        ys.extend(labels.numpy().tolist())
        atks.extend(list(atk_types))
    return np.asarray(ys), np.asarray(scores), atks


def print_report(name: str, metrics: Dict[str, object]) -> None:
    print(f"\n{'='*72}")
    print(f"Evaluation Report: {name}")
    print(f"{'='*72}")
    print(
        f"Samples  : {metrics['num_samples']} (Real={metrics['num_real']}, Spoof={metrics['num_spoof']})"
    )
    print(
        f"Threshold: {metrics['threshold']:.4f} (EER thr={metrics['eer_threshold']:.4f})"
    )
    print(
        f"APCER_max: {metrics['apcer_max']*100:.2f}% | APCER_all: {metrics['apcer_overall']*100:.2f}% | BPCER: {metrics['bpcer']*100:.2f}%"
    )
    print(
        f"ACER     : {metrics['acer']*100:.2f}% | HTER: {metrics['hter']*100:.2f}% | EER: {metrics['eer']*100:.2f}%"
    )
    print(
        f"Accuracy : {metrics['accuracy']*100:.2f}% | ROC-AUC: {metrics['roc_auc']:.4f} | PR-AUC: {metrics['pr_auc']:.4f}"
    )
    print("TPR @ strict FAR:")
    for k, v in metrics["tpr_at_far"].items():
        print(f"  - {k}: {v*100:.2f}%")
    if metrics["per_attack_apcer"]:
        print("Per-Attack APCER (lower is safer):")
        for atk, val in metrics["per_attack_apcer"].items():
            print(f"  - {atk:20s}: {val*100:.2f}%")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate IR-MiniFASNet-CDC (PyTorch & ONNX)"
    )
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--test-protocol", type=str, default=None)
    parser.add_argument(
        "--label-mode", type=str, default="cefa", choices=["cefa", "repo"]
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--onnx-fp32", type=str, default=None)
    parser.add_argument("--onnx-int8", type=str, default=None)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="固定判决阈值；缺省时读取 ONNX 元数据，最后回退 0.5",
    )
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--stress-eval-6attacks", action="store_true")
    parser.add_argument(
        "--output-json", type=str, default="./output/ir_cefa/eval_report.json"
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    mask_size = args.input_size // 8
    if args.dry_run:
        test_ds = SyntheticIRCeFADataset(
            num_samples=96,
            input_size=args.input_size,
            mask_size=mask_size,
            is_train=False,
            stress_eval=args.stress_eval_6attacks,
        )
    else:
        assert (
            args.data_root is not None
        ), "--data-root is required unless --dry-run is set"
        samples = load_cefa_protocol(
            args.data_root, args.test_protocol, cefa_label_mode=args.label_mode
        )
        assert len(samples) > 0, "No test samples found"
        aug = IRSpoofAugmentor(input_size=args.input_size, mask_size=mask_size)
        test_ds = CASIACeFAIRDataset(
            samples,
            input_size=args.input_size,
            mask_size=mask_size,
            is_train=False,
            stress_eval=args.stress_eval_6attacks,
            augmentor=aug,
        )

    loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    reports: Dict[str, object] = {}
    score_cache: Dict[str, np.ndarray] = {}
    ckpt_threshold = (
        _checkpoint_decision_threshold(args.checkpoint) if args.checkpoint else None
    )
    threshold = _resolve_threshold(
        args.threshold, [args.onnx_int8, args.onnx_fp32], ckpt_threshold
    )
    print(f"[Threshold] 固定工作点: {threshold:.4f}")

    if args.checkpoint:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model, _, ckpt_cfg = load_trained_model(args.checkpoint, input_size=args.input_size)
        temp = float(ckpt_cfg.get("temperature", 1.0))
        pix_alpha = float(ckpt_cfg.get("pix_fusion_alpha", 0.0))
        deploy_model = model.get_deploy_model(
            temperature=temp, pix_fusion_alpha=pix_alpha
        ).to(device)
        ys, scores, atks = infer_pytorch(deploy_model, loader, device)
        score_cache["pytorch_fp32"] = scores
        m = compute_iso_metrics(
            ys, scores, threshold=threshold, attack_types=atks
        )
        print_report("PyTorch Deploy (FP32)", m)
        reports["pytorch_fp32"] = m

    if args.onnx_fp32:
        ys, scores, atks = infer_onnx(args.onnx_fp32, loader)
        score_cache["onnx_fp32"] = scores
        m = compute_iso_metrics(
            ys, scores, threshold=threshold, attack_types=atks
        )
        print_report("ONNX (FP32)", m)
        reports["onnx_fp32"] = m

    if args.onnx_int8:
        ys, scores, atks = infer_onnx(args.onnx_int8, loader)
        score_cache["onnx_int8"] = scores
        m = compute_iso_metrics(
            ys, scores, threshold=threshold, attack_types=atks
        )
        print_report("ONNX (INT8 Quantized)", m)
        reports["onnx_int8"] = m

    if "onnx_fp32" in score_cache and "onnx_int8" in score_cache:
        diff = np.abs(score_cache["onnx_fp32"] - score_cache["onnx_int8"])
        reports["fp32_vs_int8_diff"] = {
            "mean_abs_prob_diff": float(np.mean(diff)),
            "max_abs_prob_diff": float(np.max(diff)),
        }
        print(
            f"\n[Quantization Fidelity] FP32 vs INT8 mean_diff={np.mean(diff):.4f}, max_diff={np.max(diff):.4f}"
        )

    if reports:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(reports, f, indent=2)
        print(f"\n[OK] Evaluation report saved to {args.output_json}")
    else:
        print("[Warning] No model specified (--checkpoint / --onnx-fp32 / --onnx-int8).")


if __name__ == "__main__":
    main()
