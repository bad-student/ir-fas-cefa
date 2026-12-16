"""Offline multi-frame (video-level) fusion evaluation on unified Stage-A protocols.

Groups frames from the same video (`.../ir/` parent directory) and compares:
  - single_frame : baseline per-frame evaluation
  - logit_mean   : average of (real_logit - spoof_logit) across frames -> sigmoid
  - logit_median : median of (real_logit - spoof_logit) across frames -> sigmoid
  - logit_min    : minimum of (real_logit - spoof_logit) across frames -> sigmoid (strict security)
  - prob_mean    : average of p_real across frames
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas.dataset import CeFASample, load_cefa_protocol, read_ir_grayscale
from ir_fas.inference import IRLivenessONNXPredictor
from ir_fas.metrics import compute_iso_metrics


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _video_key(ir_path: str) -> str:
    return str(Path(ir_path).parent)


def _domain_of(ir_path: str) -> str:
    return "SURF" if "CASIA_SURF" in ir_path.replace("\\", "/") else "CeFA"


def _compute_domain_real_bpcer(
    scores: np.ndarray,
    labels: np.ndarray,
    domains: Sequence[str],
    threshold: float,
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for dom in ("CeFA", "SURF"):
        mask = np.asarray(
            [(l == 0 and d == dom) for l, d in zip(labels, domains)], dtype=bool
        )
        if mask.any():
            out[dom] = float(np.mean(scores[mask] < threshold))
    return out


def _summarize_strategy(
    name: str,
    labels: np.ndarray,
    scores: np.ndarray,
    attacks: Sequence[str],
    domains: Sequence[str],
    fixed_threshold: float,
) -> Dict[str, object]:
    m = compute_iso_metrics(
        labels, scores, threshold=fixed_threshold, attack_types=list(attacks)
    )
    bp5 = m["apcer_at_bpcer"]["bpcer=0.05"]
    bp1 = m["apcer_at_bpcer"]["bpcer=0.01"]
    bp5_thr = float(bp5["threshold"])
    dom_bpcer_at_bp5 = _compute_domain_real_bpcer(scores, labels, domains, bp5_thr)
    return {
        "strategy": name,
        "num_items": int(len(labels)),
        "num_real": int(np.sum(labels == 0)),
        "num_spoof": int(np.sum(labels == 1)),
        "roc_auc": float(m["roc_auc"]),
        "eer": float(m["eer"]),
        "apcer_at_bpcer5": bp5,
        "apcer_at_bpcer1": bp1,
        "domain_real_bpcer_at_bpcer5": dom_bpcer_at_bp5,
        "tpr_at_far": m["tpr_at_far"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Offline multi-frame fusion evaluation for IR-FAS ONNX models"
    )
    parser.add_argument("--onnx", type=str, required=True)
    parser.add_argument("--protocol", type=str, required=True)
    parser.add_argument("--datasets-root", type=str, default="./datasets")
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--output-json", type=str, default=None)
    args = parser.parse_args()

    samples: List[CeFASample] = load_cefa_protocol(
        root_dir=args.datasets_root,
        protocol_file=args.protocol,
        cefa_label_mode="repo",
    )
    predictor = IRLivenessONNXPredictor(args.onnx, input_size=args.input_size)

    # Batched inference for speed
    valid_samples: List[CeFASample] = []
    logit_diffs: List[float] = []
    real_probs: List[float] = []
    batch_imgs: List[np.ndarray] = []
    batch_samples: List[CeFASample] = []

    def _flush() -> None:
        if not batch_imgs:
            return
        preds = predictor.predict_batch(batch_imgs)
        for s, r in zip(batch_samples, preds):
            valid_samples.append(s)
            logit_diffs.append(float(r["real_logit"]) - float(r["spoof_logit"]))
            real_probs.append(float(r["real_prob"]))
        batch_imgs.clear()
        batch_samples.clear()

    for s in samples:
        img = read_ir_grayscale(s.ir_path)
        batch_imgs.append(img)
        batch_samples.append(s)
        if len(batch_imgs) >= args.batch_size:
            _flush()
    _flush()

    frame_labels = np.asarray([s.label for s in valid_samples], dtype=np.int32)
    frame_probs = np.asarray(real_probs, dtype=np.float64)
    frame_logits = np.asarray(logit_diffs, dtype=np.float64)
    frame_atks = [s.attack_type for s in valid_samples]
    frame_doms = [_domain_of(s.ir_path) for s in valid_samples]

    # Group by video directory
    groups: Dict[str, List[int]] = defaultdict(list)
    for idx, s in enumerate(valid_samples):
        groups[_video_key(s.ir_path)].append(idx)

    vid_keys = sorted(groups.keys())
    vid_labels = np.asarray(
        [valid_samples[groups[k][0]].label for k in vid_keys], dtype=np.int32
    )
    vid_atks = [valid_samples[groups[k][0]].attack_type for k in vid_keys]
    vid_doms = [_domain_of(valid_samples[groups[k][0]].ir_path) for k in vid_keys]
    frame_counts = [len(groups[k]) for k in vid_keys]

    vid_logit_mean = _sigmoid(
        np.asarray([np.mean(frame_logits[groups[k]]) for k in vid_keys], dtype=np.float64)
    )
    vid_logit_median = _sigmoid(
        np.asarray([np.median(frame_logits[groups[k]]) for k in vid_keys], dtype=np.float64)
    )
    vid_logit_min = _sigmoid(
        np.asarray([np.min(frame_logits[groups[k]]) for k in vid_keys], dtype=np.float64)
    )
    vid_prob_mean = np.asarray(
        [np.mean(frame_probs[groups[k]]) for k in vid_keys], dtype=np.float64
    )

    strategies = [
        _summarize_strategy(
            "single_frame",
            frame_labels,
            frame_probs,
            frame_atks,
            frame_doms,
            predictor.threshold,
        ),
        _summarize_strategy(
            "video_logit_mean",
            vid_labels,
            vid_logit_mean,
            vid_atks,
            vid_doms,
            predictor.threshold,
        ),
        _summarize_strategy(
            "video_logit_median",
            vid_labels,
            vid_logit_median,
            vid_atks,
            vid_doms,
            predictor.threshold,
        ),
        _summarize_strategy(
            "video_logit_min",
            vid_labels,
            vid_logit_min,
            vid_atks,
            vid_doms,
            predictor.threshold,
        ),
        _summarize_strategy(
            "video_prob_mean",
            vid_labels,
            vid_prob_mean,
            vid_atks,
            vid_doms,
            predictor.threshold,
        ),
    ]

    print(
        f"[Multi-Frame Eval] ONNX={args.onnx} | Frames={len(valid_samples)} -> "
        f"Videos={len(vid_keys)} (frames/video min={min(frame_counts)}, max={max(frame_counts)})"
    )
    header = (
        f"{'Strategy':<18s} | {'AUC':>6s} | {'EER':>6s} | "
        f"{'01_e_s@5%':>9s} | {'02_e_b@5%':>9s} | {'01_e_s@1%':>9s} | "
        f"{'SURF_FRR':>8s} | {'TPR@1e-3':>8s} | {'TPR@1e-4':>8s}"
    )
    print("\n" + header)
    print("-" * len(header))
    for st in strategies:
        bp5_atk = st["apcer_at_bpcer5"]["per_attack_apcer"]
        bp1_atk = st["apcer_at_bpcer1"]["per_attack_apcer"]
        surf_frr = st["domain_real_bpcer_at_bpcer5"].get("SURF", float("nan"))
        tpr3 = st["tpr_at_far"]["tpr@far=1e-03"]
        tpr4 = st["tpr_at_far"]["tpr@far=1e-04"]
        print(
            f"{st['strategy']:<18s} | {st['roc_auc']:6.4f} | {st['eer']*100:5.2f}% | "
            f"{bp5_atk.get('01_e_s', 0.0)*100:8.2f}% | {bp5_atk.get('02_e_b', 0.0)*100:8.2f}% | "
            f"{bp1_atk.get('01_e_s', 0.0)*100:8.2f}% | "
            f"{surf_frr*100:7.2f}% | {tpr3*100:7.2f}% | {tpr4*100:7.2f}%"
        )

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        payload = {
            "onnx": args.onnx,
            "protocol": args.protocol,
            "num_frames": len(valid_samples),
            "num_videos": len(vid_keys),
            "results": strategies,
        }
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)
        print(f"\n[OK] Saved multi-frame report to {args.output_json}")


if __name__ == "__main__":
    main()
