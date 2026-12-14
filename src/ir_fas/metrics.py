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


def compute_apcer_at_bpcers(
    y_true: np.ndarray,
    real_scores: np.ndarray,
    target_bpcers: Iterable[float] = (0.01, 0.05, 0.10),
    attack_types: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, object]]:
    """Compute APCER (overall, max, and per-attack) at fixed BPCER operating points.

    For each target BPCER `b`, selects the highest P(Real) threshold such that
    actual BPCER on bona fide samples is <= b (or the lowest real score if
    `floor(b * n_real) == 0`).
    """
    y_true = np.asarray(y_true).astype(int)
    real_scores = np.asarray(real_scores, dtype=np.float64)
    bona_mask = y_true == 0
    spoof_mask = y_true == 1

    out: Dict[str, Dict[str, object]] = {}
    if not np.any(bona_mask) or not np.any(spoof_mask):
        for b in target_bpcers:
            key = f"bpcer={b:.2f}"
            out[key] = {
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

    for b in target_bpcers:
        key = f"bpcer={b:.2f}"
        # Allow at most k = floor(b * n_real) bona fide rejections (scores < threshold).
        k = int(np.floor(float(b) * n_real))
        k = max(0, min(k, n_real - 1))
        thr = float(real_sorted[k])

        pred_real = real_scores >= thr
        actual_bpcer = float(np.mean(~pred_real[bona_mask]))
        apcer_overall = float(np.mean(pred_real[spoof_mask]))
        per_atk = compute_per_attack_apcer(
            y_true, real_scores, thr, attack_types=attack_types
        )
        apcer_max = max(per_atk.values()) if per_atk else apcer_overall
        out[key] = {
            "target_bpcer": float(b),
            "actual_bpcer": actual_bpcer,
            "threshold": thr,
            "apcer_overall": apcer_overall,
            "apcer_max": apcer_max,
            "per_attack_apcer": per_atk,
        }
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
    apcer_at_bpcer = compute_apcer_at_bpcers(
        y_true, real_scores, attack_types=attack_types
    )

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
        "apcer_at_bpcer": apcer_at_bpcer,
        "num_samples": int(len(y_true)),
        "num_real": int(np.sum(bona_mask)),
        "num_spoof": int(np.sum(spoof_mask)),
    }


def _nll_from_logits(logits: np.ndarray, y_true: np.ndarray, temperature: float) -> float:
    scaled = logits / float(temperature)
    shifted = scaled - np.max(scaled, axis=1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1))
    log_probs = shifted[np.arange(len(y_true)), y_true] - log_sum_exp
    return float(-np.mean(log_probs))


def fit_temperature_scaling(
    logits: np.ndarray,
    y_true: np.ndarray,
    t_min: float = 0.2,
    t_max: float = 20.0,
) -> Dict[str, float]:
    """Fit post-hoc temperature scaling `T` minimizing NLL on a validation set.

    Args:
        logits: Raw model logits of shape (N, num_classes).
        y_true: Integer class labels of shape (N,) matching logit columns.
        t_min: Lower bound of temperature search range.
        t_max: Upper bound of temperature search range.
    """
    from scipy.optimize import minimize_scalar

    logits_arr = np.asarray(logits, dtype=np.float64)
    labels_arr = np.asarray(y_true, dtype=np.int64)
    if logits_arr.ndim != 2 or len(labels_arr) == 0:
        return {"temperature": 1.0, "nll_before": 0.0, "nll_after": 0.0}

    nll_before = _nll_from_logits(logits_arr, labels_arr, 1.0)
    res = minimize_scalar(
        lambda log_t: _nll_from_logits(logits_arr, labels_arr, float(np.exp(log_t))),
        bounds=(float(np.log(t_min)), float(np.log(t_max))),
        method="bounded",
    )
    best_t = float(np.exp(res.x)) if res.success else 1.0
    nll_after = _nll_from_logits(logits_arr, labels_arr, best_t)
    if nll_after > nll_before:
        return {
            "temperature": 1.0,
            "nll_before": nll_before,
            "nll_after": nll_before,
        }
    return {
        "temperature": best_t,
        "nll_before": nll_before,
        "nll_after": nll_after,
    }
