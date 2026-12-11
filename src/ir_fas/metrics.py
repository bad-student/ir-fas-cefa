"""ISO/IEC 30107-3 & CVPR evaluation metrics for face anti-spoofing.

Internal label convention:
    - y_true == 0 : Real (Bona Fide)
    - y_true == 1 : Spoof (Presentation Attack)
    - real_scores : P(Real) in [0, 1], i.e. softmax(logits)[:, 0]
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def find_eer_threshold(
    y_true: np.ndarray, real_scores: np.ndarray
) -> Tuple[float, float]:
    """Compute Equal Error Rate (EER) and threshold on P(Real)."""
    y_true = np.asarray(y_true).astype(int)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    y_bona = (y_true == 0).astype(int)

    if len(np.unique(y_bona)) < 2:
        return 0.0, 0.5

    fpr, tpr, thresholds = roc_curve(y_bona, real_scores, pos_label=1)
    fnr = 1.0 - tpr
    diff = np.abs(fpr - fnr)
    idx = int(np.argmin(diff))
    eer = float((fpr[idx] + fnr[idx]) * 0.5)
    thresh = float(thresholds[idx])
    if not np.isfinite(thresh):
        thresh = 0.5
    return eer, thresh


def compute_per_attack_apcer(
    y_true: np.ndarray,
    real_scores: np.ndarray,
    threshold: float,
    attack_types: Optional[Sequence[str]] = None,
) -> Dict[str, float]:
    """Compute APCER for each spoof attack category at a given P(Real) threshold."""
    y_true = np.asarray(y_true).astype(int)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    pred_real = real_scores >= threshold

    spoof_mask = y_true == 1
    if not np.any(spoof_mask):
        return {}

    if attack_types is None:
        return {"all_spoof": float(np.mean(pred_real[spoof_mask]))}

    attack_arr = np.asarray(list(attack_types))
    results: Dict[str, float] = {}
    for atk in sorted(set(attack_arr[spoof_mask].tolist())):
        mask = spoof_mask & (attack_arr == atk)
        if np.any(mask):
            results[str(atk)] = float(np.mean(pred_real[mask]))
    return results


def compute_tpr_at_fars(
    y_true: np.ndarray,
    real_scores: np.ndarray,
    target_fars: Iterable[float] = (1e-1, 1e-2, 1e-3, 1e-4),
) -> Dict[str, float]:
    """Compute Bona Fide TPR (1 - BPCER) at strict FAR/APCER operating points."""
    y_true = np.asarray(y_true).astype(int)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    y_bona = (y_true == 0).astype(int)

    if len(np.unique(y_bona)) < 2:
        return {f"tpr@far={far:.0e}": 0.0 for far in target_fars}

    fpr, tpr, _ = roc_curve(y_bona, real_scores, pos_label=1)
    out: Dict[str, float] = {}
    for far in target_fars:
        valid = np.where(fpr <= far)[0]
        if len(valid) > 0:
            tpr_val = float(tpr[valid[-1]])
        else:
            tpr_val = float(np.interp(far, fpr, tpr))
        out[f"tpr@far={far:.0e}"] = tpr_val
    return out


def compute_iso_metrics(
    y_true: np.ndarray,
    real_scores: np.ndarray,
    threshold: Optional[float] = None,
    attack_types: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Compute ISO/IEC 30107-3 & CVPR CeFA evaluation metrics."""
    y_true = np.asarray(y_true).astype(int)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    y_bona = (y_true == 0).astype(int)

    eer, eer_threshold = find_eer_threshold(y_true, real_scores)
    eval_threshold = eer_threshold if threshold is None else float(threshold)

    pred_real = real_scores >= eval_threshold
    bona_mask = y_true == 0
    spoof_mask = y_true == 1

    bpcer = float(np.mean(~pred_real[bona_mask])) if np.any(bona_mask) else 0.0
    apcer_overall = (
        float(np.mean(pred_real[spoof_mask])) if np.any(spoof_mask) else 0.0
    )

    per_attack_apcer = compute_per_attack_apcer(
        y_true, real_scores, eval_threshold, attack_types=attack_types
    )
    apcer_max = max(per_attack_apcer.values()) if per_attack_apcer else apcer_overall

    acer_iso = 0.5 * (apcer_max + bpcer)
    hter = 0.5 * (apcer_overall + bpcer)
    overall_acc = float(np.mean(pred_real == bona_mask))

    if len(np.unique(y_bona)) >= 2:
        roc_auc = float(roc_auc_score(y_bona, real_scores))
        pr_auc = float(average_precision_score(y_bona, real_scores))
    else:
        roc_auc = 0.0
        pr_auc = 0.0

    tpr_at_far = compute_tpr_at_fars(y_true, real_scores)

    return {
        "threshold": eval_threshold,
        "eer_threshold": eer_threshold,
        "apcer_max": apcer_max,
        "apcer_overall": apcer_overall,
        "bpcer": bpcer,
        "acer": acer_iso,
        "hter": hter,
        "eer": eer,
        "accuracy": overall_acc,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "per_attack_apcer": per_attack_apcer,
        "tpr_at_far": tpr_at_far,
        "num_samples": int(len(y_true)),
        "num_real": int(np.sum(bona_mask)),
        "num_spoof": int(np.sum(spoof_mask)),
    }
