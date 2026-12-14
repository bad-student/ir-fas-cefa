"""Cross-dataset IR evaluation on CASIA-SURF (pure ONNX Runtime, no PyTorch required).

CASIA-SURF uses `0 = live (Real), 1 = fake (Spoof)` and provides 6 real physical
print/cutout/curved paper mask attack types:
  - 01_e_s  : 眼部挖孔 + 平面纸
  - 02_e_b  : 眼部挖孔 + 弯曲纸
  - 03_en_s : 眼+鼻挖孔 + 平面纸
  - 04_en_b : 眼+鼻挖孔 + 弯曲纸
  - 05_enm_s: 眼+鼻+嘴挖孔 + 平面纸
  - 06_enm_b: 眼+鼻+嘴挖孔 + 弯曲纸

Usage:
    python scripts/evaluate_casia_surf.py \
        --surf-root /Volumes/HaifengSSD/ml_project/CASIA_SURF \
        --onnx-fp32 ./models/ir_cefa_all_fp32.onnx \
        --onnx-int8 ./models/ir_cefa_all_int8.onnx \
        --splits test dev train \
        --output-json ./output/ir_cefa_all/casia_surf_eval_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas.inference import IRLivenessONNXPredictor

_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

SURF_ATTACK_DESC: Dict[str, str] = {
    "01_e_s": "眼部挖孔+平面纸",
    "02_e_b": "眼部挖孔+弯曲纸",
    "03_en_s": "眼鼻挖孔+平面纸",
    "04_en_b": "眼鼻挖孔+弯曲纸",
    "05_enm_s": "眼鼻嘴挖孔+平面纸",
    "06_enm_b": "眼鼻嘴挖孔+弯曲纸",
}


@dataclass
class SURFSample:
    ir_path: str
    label: int  # 0 = Real (live), 1 = Spoof (fake)
    attack_type: str  # "real" or e.g. "01_e_s"
    split: str


def _resolve_surf_ir_path(surf_root: Path, rel_token: str) -> Optional[Path]:
    """Resolve a CASIA-SURF protocol path (which starts with `CASIA_SURF/` and points to `color`) to an IR image."""
    clean_rel = rel_token.replace("\\", "/").lstrip("/")
    if clean_rel.startswith("CASIA_SURF/"):
        clean_rel = clean_rel[len("CASIA_SURF/") :]

    # Rewrite `/color` (either dir or parent segment) to `/ir`
    parts = clean_rel.split("/")
    rewritten = ["ir" if p.lower() == "color" else p for p in parts]
    target = surf_root.joinpath(*rewritten)

    if target.is_file():
        return target
    if target.is_dir():
        imgs = sorted(
            p
            for p in target.iterdir()
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in _IMAGE_EXTS
        )
        return imgs[0] if imgs else None
    return None


def _extract_attack_type(ir_path: Path, label: int) -> str:
    if label == 0:
        return "real"
    for part in reversed(ir_path.parts):
        if part.endswith(".rssdk"):
            return part[: -len(".rssdk")]
    return "unknown"


def load_casia_surf_samples(
    surf_root: str,
    splits: Sequence[str] = ("test", "dev", "train"),
    protocol_level: str = "video",
) -> Tuple[List[SURFSample], Dict[str, int]]:
    """Load CASIA-SURF IR samples from official protocol files."""
    root = Path(surf_root)
    proto_dir = root / "protocol"
    if not proto_dir.is_dir():
        raise FileNotFoundError(
            f"未找到 CASIA-SURF 协议目录: {proto_dir}，请确认 --surf-root 指向 CASIA_SURF 根目录"
        )

    samples: List[SURFSample] = []
    stats: Dict[str, int] = {}

    for split in splits:
        proto_file = proto_dir / f"CASIA_SURF@p1_{protocol_level}_{split}.txt"
        if not proto_file.is_file():
            raise FileNotFoundError(f"协议文件不存在: {proto_file}")

        loaded = 0
        skipped = 0
        with open(proto_file, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 2:
                    continue
                rel_token, raw_lbl = parts[0], int(parts[1])
                # CASIA-SURF convention: 0 = live (Real), 1 = fake (Spoof)
                label = 0 if raw_lbl == 0 else 1
                ir_path = _resolve_surf_ir_path(root, rel_token)
                if ir_path is None:
                    skipped += 1
                    continue
                atk = _extract_attack_type(ir_path, label)
                samples.append(
                    SURFSample(
                        ir_path=str(ir_path),
                        label=label,
                        attack_type=atk,
                        split=split,
                    )
                )
                loaded += 1
        stats[f"{split}_loaded"] = loaded
        stats[f"{split}_skipped"] = skipped
        print(f"[Data] {proto_file.name}: {loaded} samples (skipped={skipped})")

    return samples, stats


def compute_roc_auc_and_eer(
    labels: np.ndarray, real_scores: np.ndarray
) -> Tuple[float, float, float]:
    """Pure-NumPy ROC-AUC and EER (labels: 0=Real, 1=Spoof)."""
    y_bona = (labels == 0).astype(np.int32)
    n_pos = int(np.sum(y_bona == 1))
    n_neg = int(np.sum(y_bona == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.5, 0.5

    order = np.argsort(-real_scores)
    y_sorted = y_bona[order]
    s_sorted = real_scores[order]

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = tp / n_pos
    fpr = fp / n_neg

    tpr_ext = np.concatenate(([0.0], tpr))
    fpr_ext = np.concatenate(([0.0], fpr))
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    auc = float(trapz_fn(tpr_ext, fpr_ext))

    fnr = 1.0 - tpr
    idx = int(np.argmin(np.abs(fpr - fnr)))
    eer = float(0.5 * (fpr[idx] + fnr[idx]))
    eer_thr = float(s_sorted[idx])
    return auc, eer, eer_thr


def compute_threshold_metrics(
    labels: np.ndarray,
    real_scores: np.ndarray,
    attack_types: Sequence[str],
    threshold: float,
) -> Dict[str, object]:
    pred_real = real_scores >= threshold
    real_mask = labels == 0
    spoof_mask = labels == 1

    bpcer = float(np.mean(~pred_real[real_mask])) if np.any(real_mask) else 0.0
    apcer_all = float(np.mean(pred_real[spoof_mask])) if np.any(spoof_mask) else 0.0
    acc = float(np.mean(pred_real == real_mask))

    atk_arr = np.asarray(attack_types)
    per_attack: Dict[str, Dict[str, object]] = {}
    for atk in sorted(set(attack_types)):
        if atk == "real":
            continue
        m = spoof_mask & (atk_arr == atk)
        if np.any(m):
            per_attack[atk] = {
                "apcer": float(np.mean(pred_real[m])),
                "count": int(np.sum(m)),
                "desc": SURF_ATTACK_DESC.get(atk, atk),
            }

    apcer_max = (
        max(float(v["apcer"]) for v in per_attack.values())
        if per_attack
        else apcer_all
    )
    acer = 0.5 * (apcer_max + bpcer)
    hter = 0.5 * (apcer_all + bpcer)

    return {
        "threshold": float(threshold),
        "accuracy": acc,
        "bpcer": bpcer,
        "apcer_all": apcer_all,
        "apcer_max": apcer_max,
        "acer": acer,
        "hter": hter,
        "per_attack": per_attack,
    }


def _compute_apcer_at_bpcers_numpy(
    labels: np.ndarray,
    real_scores: np.ndarray,
    attack_types: Sequence[str],
    target_bpcers: Sequence[float] = (0.01, 0.05, 0.10),
) -> Dict[str, Dict[str, object]]:
    """Pure-NumPy APCER at fixed BPCER (keeps this script free of sklearn/torch)."""
    bona_mask = labels == 0
    spoof_mask = labels == 1
    out: Dict[str, Dict[str, object]] = {}
    if not np.any(bona_mask) or not np.any(spoof_mask):
        for b in target_bpcers:
            out[f"bpcer={b:.2f}"] = {
                "target_bpcer": float(b),
                "actual_bpcer": 0.0,
                "threshold": 0.5,
                "apcer_overall": 0.0,
                "apcer_max": 0.0,
                "per_attack_apcer": {},
            }
        return out

    real_sorted = np.sort(real_scores[bona_mask])
    n_real = len(real_sorted)
    atk_arr = np.asarray(attack_types)
    unique_atks = sorted(a for a in set(attack_types) if a != "real")

    for b in target_bpcers:
        k = max(0, min(int(np.floor(float(b) * n_real)), n_real - 1))
        thr = float(real_sorted[k])
        pred_real = real_scores >= thr
        actual_bpcer = float(np.mean(~pred_real[bona_mask]))
        apcer_all = float(np.mean(pred_real[spoof_mask]))
        per_atk: Dict[str, float] = {}
        for atk in unique_atks:
            m = spoof_mask & (atk_arr == atk)
            if np.any(m):
                per_atk[atk] = float(np.mean(pred_real[m]))
        apcer_max = max(per_atk.values()) if per_atk else apcer_all
        out[f"bpcer={b:.2f}"] = {
            "target_bpcer": float(b),
            "actual_bpcer": actual_bpcer,
            "threshold": thr,
            "apcer_overall": apcer_all,
            "apcer_max": apcer_max,
            "per_attack_apcer": per_atk,
        }
    return out


def evaluate_onnx_model(
    name: str,
    onnx_path: str,
    samples: Sequence[SURFSample],
    images: Sequence[np.ndarray],
    input_size: int = 128,
    threshold: Optional[float] = None,
    use_clahe: bool = False,
) -> Tuple[Dict[str, object], np.ndarray]:
    predictor = IRLivenessONNXPredictor(
        onnx_path=onnx_path,
        input_size=input_size,
        threshold=threshold,
        use_clahe=use_clahe,
    )
    for img in images[: min(10, len(images))]:
        predictor.predict(img)

    t0 = time.perf_counter()
    results = [predictor.predict(img) for img in images]
    elapsed = time.perf_counter() - t0

    labels = np.asarray([s.label for s in samples], dtype=np.int32)
    atks = [s.attack_type for s in samples]
    scores = np.asarray([float(r["real_prob"]) for r in results], dtype=np.float64)

    auc, eer, eer_thr = compute_roc_auc_and_eer(labels, scores)
    fixed_m = compute_threshold_metrics(labels, scores, atks, predictor.threshold)
    eer_m = compute_threshold_metrics(labels, scores, atks, eer_thr)
    apcer_at_bpcer = _compute_apcer_at_bpcers_numpy(
        labels, scores, atks, target_bpcers=(0.01, 0.05, 0.10)
    )

    real_s = scores[labels == 0]
    spoof_s = scores[labels == 1]
    size_kb = os.path.getsize(onnx_path) / 1024.0
    latency_ms = elapsed * 1000.0 / max(1, len(images))
    fps = len(images) / max(1e-9, elapsed)

    print(f"\n{'=' * 74}")
    print(f"CASIA-SURF Cross-Dataset Report: {name}")
    print(f"{'=' * 74}")
    print(f"Model    : {onnx_path} ({size_kb:.1f} KB)")
    print(
        f"Samples  : {len(samples)} (Real={int(np.sum(labels == 0))}, Spoof={int(np.sum(labels == 1))})"
    )
    print(f"CPU Speed: {latency_ms:.2f} ms/img ({fps:.1f} FPS, total {elapsed:.2f}s)")
    print(f"ROC-AUC  : {auc:.4f} | EER: {eer * 100:.2f}% (EER thr={eer_thr:.4f})")
    if len(real_s) and len(spoof_s):
        print(
            f"Real  prob quantiles: p10={np.percentile(real_s, 10):.4f}, "
            f"med={np.median(real_s):.4f}, p90={np.percentile(real_s, 90):.4f}"
        )
        print(
            f"Spoof prob quantiles: p10={np.percentile(spoof_s, 10):.4f}, "
            f"med={np.median(spoof_s):.4f}, p90={np.percentile(spoof_s, 90):.4f}"
        )

    print("\n  [APCER at Fixed BPCER]")
    for key, info in apcer_at_bpcer.items():
        print(
            f"    - {key} (actual={info['actual_bpcer']*100:5.2f}%, thr={info['threshold']:.6f}): "
            f"APCER_all={info['apcer_overall']*100:6.2f}% | APCER_max={info['apcer_max']*100:6.2f}%"
        )

    for tag, m in [("Fixed Threshold", fixed_m), ("EER-Opt Threshold", eer_m)]:
        print(
            f"\n  [{tag} thr={m['threshold']:.4f}] "
            f"Acc={m['accuracy'] * 100:.2f}% | BPCER={m['bpcer'] * 100:.2f}% | "
            f"APCER_all={m['apcer_all'] * 100:.2f}% | APCER_max={m['apcer_max'] * 100:.2f}% | "
            f"ACER={m['acer'] * 100:.2f}% | HTER={m['hter'] * 100:.2f}%"
        )
        for atk, info in m["per_attack"].items():
            print(
                f"    - {atk:<10s} ({info['desc']}, n={info['count']:4d}): "
                f"APCER = {info['apcer'] * 100:6.2f}%"
            )

    report = {
        "model_path": onnx_path,
        "model_size_kb": round(size_kb, 1),
        "num_samples": len(samples),
        "num_real": int(np.sum(labels == 0)),
        "num_spoof": int(np.sum(labels == 1)),
        "latency_ms_per_img": round(latency_ms, 3),
        "fps": round(fps, 1),
        "roc_auc": auc,
        "eer": eer,
        "eer_threshold": eer_thr,
        "score_quantiles": {
            "real": (
                {
                    "p10": float(np.percentile(real_s, 10)),
                    "median": float(np.median(real_s)),
                    "p90": float(np.percentile(real_s, 90)),
                }
                if len(real_s)
                else {}
            ),
            "spoof": (
                {
                    "p10": float(np.percentile(spoof_s, 10)),
                    "median": float(np.median(spoof_s)),
                    "p90": float(np.percentile(spoof_s, 90)),
                }
                if len(spoof_s)
                else {}
            ),
        },
        "apcer_at_bpcer": apcer_at_bpcer,
        "fixed_threshold_metrics": fixed_m,
        "eer_threshold_metrics": eer_m,
    }
    return report, scores


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-dataset IR ONNX evaluation on CASIA-SURF (no PyTorch required)"
    )
    parser.add_argument(
        "--surf-root",
        type=str,
        required=True,
        help="CASIA_SURF 根目录路径（包含 Data/ 与 protocol/）",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["test", "dev", "train"],
        choices=["test", "dev", "train"],
        help="要评测的协议划分；默认 test dev train 全部评测以覆盖 6 类挖孔/弯曲纸攻击",
    )
    parser.add_argument(
        "--protocol-level",
        type=str,
        default="video",
        choices=["video", "image"],
        help="video=每段视频取首帧（共3991样本，快）；image=逐帧全量评测（约9.6万帧）",
    )
    parser.add_argument("--onnx-fp32", type=str, default=None, help="FP32 ONNX 模型路径")
    parser.add_argument("--onnx-int8", type=str, default=None, help="INT8 ONNX 模型路径")
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="固定判决阈值；缺省时读取 ONNX 元数据 decision_threshold，最后回退 0.5",
    )
    parser.add_argument("--clahe", action="store_true", help="推理前启用 CLAHE 对比度增强")
    parser.add_argument(
        "--output-json",
        type=str,
        default="./output/casia_surf_eval_report.json",
        help="评测结果 JSON 保存路径",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.onnx_fp32 and not args.onnx_int8:
        raise ValueError("请至少提供 --onnx-fp32 或 --onnx-int8 之一")

    raw_samples, data_stats = load_casia_surf_samples(
        surf_root=args.surf_root,
        splits=args.splits,
        protocol_level=args.protocol_level,
    )
    if not raw_samples:
        raise RuntimeError("未加载到任何有效 CASIA-SURF IR 样本，请检查目录路径")

    valid_samples: List[SURFSample] = []
    images: List[np.ndarray] = []
    unreadable = 0
    for s in raw_samples:
        img = cv2.imread(s.ir_path, cv2.IMREAD_UNCHANGED)
        if img is None or img.size == 0:
            unreadable += 1
            continue
        valid_samples.append(s)
        images.append(img)

    print(
        f"[Data] Total readable IR images: {len(valid_samples)} "
        f"(Real={sum(s.label == 0 for s in valid_samples)}, "
        f"Spoof={sum(s.label == 1 for s in valid_samples)}, unreadable={unreadable})"
    )

    reports: Dict[str, object] = {
        "dataset": "CASIA-SURF",
        "surf_root": args.surf_root,
        "splits": list(args.splits),
        "protocol_level": args.protocol_level,
        "data_stats": data_stats,
    }
    score_cache: Dict[str, np.ndarray] = {}

    if args.onnx_fp32:
        rep, scores = evaluate_onnx_model(
            name="ONNX (FP32)",
            onnx_path=args.onnx_fp32,
            samples=valid_samples,
            images=images,
            input_size=args.input_size,
            threshold=args.threshold,
            use_clahe=args.clahe,
        )
        reports["onnx_fp32"] = rep
        score_cache["onnx_fp32"] = scores

    if args.onnx_int8:
        rep, scores = evaluate_onnx_model(
            name="ONNX (INT8 Quantized)",
            onnx_path=args.onnx_int8,
            samples=valid_samples,
            images=images,
            input_size=args.input_size,
            threshold=args.threshold,
            use_clahe=args.clahe,
        )
        reports["onnx_int8"] = rep
        score_cache["onnx_int8"] = scores

    if "onnx_fp32" in score_cache and "onnx_int8" in score_cache:
        diff = np.abs(score_cache["onnx_fp32"] - score_cache["onnx_int8"])
        reports["fp32_vs_int8_diff"] = {
            "mean_abs_prob_diff": float(np.mean(diff)),
            "max_abs_prob_diff": float(np.max(diff)),
        }
        print(
            f"\n[Quantization Fidelity] FP32 vs INT8 "
            f"mean_diff={np.mean(diff):.4f}, max_diff={np.max(diff):.4f}"
        )

    os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] CASIA-SURF evaluation report saved to {args.output_json}")


if __name__ == "__main__":
    main()
