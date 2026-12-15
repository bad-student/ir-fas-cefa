"""Rebuilt Evaluation Protocol for IR-FAS-CeFA.

严格区分「选模验证」与「最终一次性测试」，杜绝测试集泄漏：

1. `--mode val`（日常研发与选模验证，可反复使用）：
   - In-Domain Val : CeFA dev 多帧（默认 p4.1 + p4.3 + p4.5，每视频均匀采样 5 帧）
   - Cross-Domain Val : CASIA-SURF Training（04_en_b / 05_enm_s / 06_enm_b 三类挖孔攻击 + 真人）
   - 核心选模指标 : 跨库 ROC-AUC、固定 BPCER (1% / 5% / 10%) 下的 APCER 与 APCER_max

2. `--mode final-test`（最终一次性报告，绝不用于选模，需加 `--confirm-final-test`）：
   - Final Held-Out Test : CASIA-SURF Val + Test（01_e_s / 02_e_b / 03_en_s 三类挖孔攻击 + 真人）

Usage (选模验证，评测现有 ONNX 模型):
    python scripts/evaluate_protocol.py \
        --mode val \
        --cefa-root ./datasets/CASIA_CeFA \
        --surf-root ./datasets/CASIA_SURF \
        --onnx-fp32 ./models/ir_cefa_all_fp32.onnx \
        --onnx-int8 ./models/ir_cefa_all_int8.onnx \
        --output-json ./output/eval_val_baseline.json

Usage (最终一次性测试，仅在所有实验定型后运行一次):
    python scripts/evaluate_protocol.py \
        --mode final-test \
        --confirm-final-test \
        --surf-root ./datasets/CASIA_SURF \
        --onnx-fp32 ./models/final_fp32.onnx \
        --onnx-int8 ./models/final_int8.onnx \
        --output-json ./output/eval_final_test.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from ir_fas.dataset import (
    SURF_ATTACK_DESC,
    CeFASample,
    load_casia_surf_protocol,
    load_cefa_protocol,
    read_ir_grayscale,
)
from ir_fas.inference import IRLivenessONNXPredictor
from ir_fas.metrics import compute_iso_metrics

DEFAULT_CEFA_DEV_PROTOCOLS = (
    "protocol/CASIA_CeFA@p2.1_video_dev.txt",
    "protocol/CASIA_CeFA@p2.2_video_dev.txt",
)


def _load_images(
    samples: Sequence[CeFASample],
) -> Tuple[List[CeFASample], List[np.ndarray], int]:
    valid: List[CeFASample] = []
    images: List[np.ndarray] = []
    unreadable = 0
    for s in samples:
        try:
            img = read_ir_grayscale(s.ir_path)
        except Exception:
            unreadable += 1
            continue
        if img is None or img.size == 0:
            unreadable += 1
            continue
        valid.append(s)
        images.append(img)
    return valid, images, unreadable


def _score_quantiles(labels: np.ndarray, scores: np.ndarray) -> Dict[str, Dict[str, float]]:
    real_s = scores[labels == 0]
    spoof_s = scores[labels == 1]
    return {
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
    }


def _infer_onnx_scores(
    onnx_path: str,
    images: Sequence[np.ndarray],
    input_size: int = 128,
    threshold: Optional[float] = None,
    use_clahe: Optional[bool] = None,
) -> Tuple[np.ndarray, float, float]:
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
    scores = np.asarray([float(r["real_prob"]) for r in results], dtype=np.float64)
    latency_ms = elapsed * 1000.0 / max(1, len(images))
    return scores, predictor.threshold, latency_ms


def _infer_pytorch_scores(
    checkpoint_path: str,
    images: Sequence[np.ndarray],
    input_size: int = 128,
    batch_size: int = 128,
    pix_fusion_alpha: Optional[float] = None,
) -> Tuple[np.ndarray, float, float]:
    import cv2
    import torch
    import torch.nn.functional as F
    from export_onnx_int8 import load_trained_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, loaded_size, cfg = load_trained_model(
        checkpoint_path, input_size=input_size, pix_fusion_alpha=pix_fusion_alpha
    )
    temp = float(cfg.get("temperature", 1.0))
    eff_alpha = (
        float(pix_fusion_alpha)
        if pix_fusion_alpha is not None
        else float(cfg.get("pix_fusion_alpha", 0.0))
    )
    deploy_model = model.get_deploy_model(
        temperature=temp, pix_fusion_alpha=eff_alpha
    ).to(device)
    deploy_model.eval()
    thr = float(cfg.get("decision_threshold", 0.5))

    arrs: List[np.ndarray] = []
    for img in images:
        resized = cv2.resize(
            img, (loaded_size, loaded_size), interpolation=cv2.INTER_AREA
        )
        norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
        arrs.append(norm[None, :, :])
    tensor = torch.from_numpy(np.stack(arrs, axis=0))

    scores_list: List[float] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(0, len(tensor), batch_size):
            batch = tensor[i : i + batch_size].to(device)
            logits = deploy_model(batch)
            probs = F.softmax(logits, dim=1)[:, 0].cpu().numpy()
            scores_list.extend(probs.tolist())
    elapsed = time.perf_counter() - t0
    latency_ms = elapsed * 1000.0 / max(1, len(images))
    return np.asarray(scores_list, dtype=np.float64), thr, latency_ms


def _build_split_report(
    split_title: str,
    model_name: str,
    samples: Sequence[CeFASample],
    scores: np.ndarray,
    threshold: float,
    latency_ms: float,
) -> Dict[str, object]:
    labels = np.asarray([s.label for s in samples], dtype=np.int32)
    atks = [s.attack_type for s in samples]
    m = compute_iso_metrics(labels, scores, threshold=threshold, attack_types=atks)
    quantiles = _score_quantiles(labels, scores)

    bp5 = m["apcer_at_bpcer"]["bpcer=0.05"]
    selection_score = 0.5 * float(m["roc_auc"]) + 0.5 * (
        1.0 - float(bp5["apcer_overall"])
    )

    print(f"\n{'=' * 76}")
    print(f"[{split_title}] {model_name}")
    print(f"{'=' * 76}")
    print(
        f"Samples  : {m['num_samples']} (Real={m['num_real']}, Spoof={m['num_spoof']}) | "
        f"Latency: {latency_ms:.2f} ms/img"
    )
    print(
        f"ROC-AUC  : {m['roc_auc']:.4f} | PR-AUC: {m['pr_auc']:.4f} | "
        f"EER: {m['eer']*100:.2f}% (thr={m['eer_threshold']:.6f})"
    )
    print(
        f"SelectScore (0.5*AUC + 0.5*(1-APCER@BP5%)): {selection_score:.4f}"
    )
    if quantiles["real"] and quantiles["spoof"]:
        print(
            f"Real  P(Real) quantiles : p10={quantiles['real']['p10']:.6f}, "
            f"med={quantiles['real']['median']:.6f}, p90={quantiles['real']['p90']:.6f}"
        )
        print(
            f"Spoof P(Real) quantiles : p10={quantiles['spoof']['p10']:.6f}, "
            f"med={quantiles['spoof']['median']:.6f}, p90={quantiles['spoof']['p90']:.6f}"
        )
    print("APCER at fixed BPCER (lower is better):")
    for key, info in m["apcer_at_bpcer"].items():
        print(
            f"  - {key} (actual={info['actual_bpcer']*100:5.2f}%, thr={info['threshold']:.6f}): "
            f"APCER_all={info['apcer_overall']*100:6.2f}% | "
            f"APCER_max={info['apcer_max']*100:6.2f}%"
        )
        for atk, val in info["per_attack_apcer"].items():
            desc = SURF_ATTACK_DESC.get(atk, atk)
            print(f"      * {atk:<14s} ({desc}): {val*100:6.2f}%")
    print(
        f"Fixed thr={m['threshold']:.4f}: BPCER={m['bpcer']*100:.2f}% | "
        f"APCER_all={m['apcer_overall']*100:.2f}% | APCER_max={m['apcer_max']*100:.2f}% | "
        f"ACER={m['acer']*100:.2f}%"
    )

    return {
        "metrics": m,
        "selection_score": selection_score,
        "score_quantiles": quantiles,
        "latency_ms_per_img": round(latency_ms, 3),
    }


def _evaluate_suite(
    split_title: str,
    samples: Sequence[CeFASample],
    args: argparse.Namespace,
) -> Dict[str, object]:
    valid, images, unreadable = _load_images(samples)
    if not valid:
        raise RuntimeError(f"[{split_title}] 未读取到有效 IR 图像")
    print(
        f"\n[Data] {split_title}: {len(valid)} images "
        f"(Real={sum(s.label == 0 for s in valid)}, "
        f"Spoof={sum(s.label == 1 for s in valid)}, unreadable={unreadable})"
    )

    suite_report: Dict[str, object] = {
        "num_samples": len(valid),
        "num_real": sum(s.label == 0 for s in valid),
        "num_spoof": sum(s.label == 1 for s in valid),
        "unreadable": unreadable,
    }
    score_cache: Dict[str, np.ndarray] = {}

    if args.checkpoint:
        if args.sweep_pix_alpha:
            alphas = [0.0, 0.3, 0.5, 0.7, 1.0]
            sweep_results: Dict[str, Dict[str, float]] = {}
            print(f"\n[{split_title}] PixBiS Fusion Alpha Sweep:")
            print(
                f"  {'alpha':>6s} | {'ROC-AUC':>8s} | {'EER':>7s} | {'APCER@BP1%':>10s} | {'APCER@BP5%':>10s} | {'SelectScore':>11s}"
            )
            for a in alphas:
                scores, ckpt_thr, _ = _infer_pytorch_scores(
                    args.checkpoint,
                    images,
                    input_size=args.input_size,
                    batch_size=args.batch_size,
                    pix_fusion_alpha=a,
                )
                labels = np.asarray([s.label for s in valid], dtype=np.int32)
                atks = [s.attack_type for s in valid]
                m = compute_iso_metrics(
                    labels, scores, threshold=args.threshold or ckpt_thr, attack_types=atks
                )
                bp1 = float(m["apcer_at_bpcer"]["bpcer=0.01"]["apcer_overall"])
                bp5 = float(m["apcer_at_bpcer"]["bpcer=0.05"]["apcer_overall"])
                sel = 0.5 * float(m["roc_auc"]) + 0.5 * (1.0 - bp5)
                print(
                    f"  {a:6.2f} | {m['roc_auc']:8.4f} | {m['eer']*100:6.2f}% | "
                    f"{bp1*100:9.2f}% | {bp5*100:9.2f}% | {sel:11.4f}"
                )
                sweep_results[f"alpha={a:.2f}"] = {
                    "roc_auc": float(m["roc_auc"]),
                    "eer": float(m["eer"]),
                    "apcer_at_bpcer1": bp1,
                    "apcer_at_bpcer5": bp5,
                    "selection_score": sel,
                }
            suite_report["pix_alpha_sweep"] = sweep_results
        else:
            scores, ckpt_thr, lat = _infer_pytorch_scores(
                args.checkpoint,
                images,
                input_size=args.input_size,
                batch_size=args.batch_size,
                pix_fusion_alpha=args.pix_fusion_alpha,
            )
            thr = args.threshold if args.threshold is not None else ckpt_thr
            tag = (
                f"PyTorch Deploy (FP32, pix_alpha={args.pix_fusion_alpha:.2f})"
                if args.pix_fusion_alpha is not None
                else "PyTorch Deploy (FP32)"
            )
            suite_report["pytorch_fp32"] = _build_split_report(
                split_title, tag, valid, scores, thr, lat
            )
            score_cache["pytorch_fp32"] = scores

    if args.onnx_fp32:
        scores, onnx_thr, lat = _infer_onnx_scores(
            args.onnx_fp32,
            images,
            input_size=args.input_size,
            threshold=args.threshold,
            use_clahe=args.clahe,
        )
        suite_report["onnx_fp32"] = _build_split_report(
            split_title, "ONNX (FP32)", valid, scores, onnx_thr, lat
        )
        score_cache["onnx_fp32"] = scores

    if args.onnx_int8:
        scores, onnx_thr, lat = _infer_onnx_scores(
            args.onnx_int8,
            images,
            input_size=args.input_size,
            threshold=args.threshold,
            use_clahe=args.clahe,
        )
        suite_report["onnx_int8"] = _build_split_report(
            split_title, "ONNX (INT8)", valid, scores, onnx_thr, lat
        )
        score_cache["onnx_int8"] = scores

    if "onnx_fp32" in score_cache and "onnx_int8" in score_cache:
        diff = np.abs(score_cache["onnx_fp32"] - score_cache["onnx_int8"])
        suite_report["fp32_vs_int8_diff"] = {
            "mean_abs_prob_diff": float(np.mean(diff)),
            "max_abs_prob_diff": float(np.max(diff)),
        }
        print(
            f"\n[{split_title} Quantization Fidelity] FP32 vs INT8: "
            f"mean_diff={np.mean(diff):.4f}, max_diff={np.max(diff):.4f}"
        )

    return suite_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rebuilt Evaluation Protocol: separate Val (CeFA dev multi-frame + SURF train) and Final Test (SURF dev+test)"
    )
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["val", "final-test"],
        help="val=选模验证集 (CeFA dev 多帧 + SURF train 04/05/06); final-test=最终一次性测试集 (SURF dev+test 01/02/03)",
    )
    parser.add_argument(
        "--confirm-final-test",
        action="store_true",
        help="安全锁：运行 --mode final-test 时必须显式传入，防止误把最终测试集用于调参选模",
    )
    parser.add_argument(
        "--unified-protocol",
        type=str,
        default=None,
        help="阶段 A 统一协议文件路径（如 ./output/stage_a_protocols/stage_a_val.txt 或 stage_a_final_test.txt）",
    )
    parser.add_argument(
        "--datasets-root",
        type=str,
        default="./datasets",
        help="配合 --unified-protocol 使用的数据集根目录（默认 ./datasets）",
    )
    parser.add_argument(
        "--cefa-root",
        type=str,
        default="./datasets/CASIA_CeFA",
        help="CASIA_CeFA 根目录路径",
    )
    parser.add_argument(
        "--cefa-val-protocols",
        nargs="+",
        default=None,
        help="CeFA 验证协议文件列表（缺省自动加载 p2.1 + p2.2 video_dev，含屏幕与打印纸）",
    )
    parser.add_argument(
        "--cefa-label-mode",
        type=str,
        default="auto",
        choices=["auto", "cefa", "repo"],
    )
    parser.add_argument(
        "--cefa-frames-per-video",
        type=int,
        default=5,
        help="CeFA dev 每段视频均匀抽帧数（默认 5 帧）",
    )
    parser.add_argument(
        "--skip-cefa-val",
        action="store_true",
        help="在 val 模式下跳过 CeFA dev，仅跑 CASIA-SURF 跨库验证",
    )
    parser.add_argument(
        "--surf-root",
        type=str,
        default="./datasets/CASIA_SURF",
        help="CASIA_SURF 根目录路径",
    )
    parser.add_argument(
        "--surf-frames-per-video",
        type=int,
        default=1,
        help="CASIA-SURF 每段视频均匀抽帧数（默认 1 帧）",
    )
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument(
        "--pix-fusion-alpha",
        type=float,
        default=None,
        help="覆盖 checkpoint 的 PixBiS 融合权重 [0, 1]（仅对 --checkpoint 生效）",
    )
    parser.add_argument(
        "--sweep-pix-alpha",
        action="store_true",
        help="直接扫描 pix_fusion_alpha ∈ {0.0, 0.3, 0.5, 0.7, 1.0} 对比融合收益（仅对 --checkpoint 生效）",
    )
    parser.add_argument("--onnx-fp32", type=str, default=None)
    parser.add_argument("--onnx-int8", type=str, default=None)
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--clahe",
        action="store_true",
        default=None,
        help="强制开启前景 CLAHE（缺省自动读取 ONNX 元数据 use_clahe）",
    )
    parser.add_argument(
        "--output-json",
        type=str,
        default=None,
        help="评测报告 JSON 输出路径",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (args.checkpoint or args.onnx_fp32 or args.onnx_int8):
        raise ValueError("请至少提供 --checkpoint、--onnx-fp32 或 --onnx-int8 之一")

    if args.mode == "final-test" and not args.confirm_final_test:
        raise ValueError(
            "拒绝执行：--mode final-test 使用的是保留的最终测试集（CASIA-SURF Val+Test 01/02/03 攻击），"
            "只应在所有实验与选模定型后跑一次。如确认要运行最终测试，请加上 --confirm-final-test"
        )

    report: Dict[str, object] = {
        "mode": args.mode,
        "protocol_policy": (
            "MODEL_SELECTION_VAL (CeFA dev multi-frame + CASIA-SURF train 04/05/06)"
            if args.mode == "val"
            else "FINAL_HELD_OUT_TEST (CASIA-SURF dev+test 01/02/03 - DO NOT USE FOR MODEL SELECTION)"
        ),
    }

    if args.unified_protocol:
        if args.mode == "final-test":
            print(
                "\n" + "!" * 76 + "\n"
                "WARNING: RUNNING STAGE-A FINAL HELD-OUT TEST (4 ATTACK CATEGORIES)\n"
                "Do NOT use these numbers for hyperparameter tuning or checkpoint selection.\n"
                + "!" * 76
            )
        uni_samples = load_cefa_protocol(
            root_dir=args.datasets_root,
            protocol_file=args.unified_protocol,
            cefa_label_mode="repo",
        )
        title = (
            "Stage-A Unified Val (4 Attack Categories)"
            if args.mode == "val"
            else "STAGE-A FINAL HELD-OUT TEST (4 Attack Categories)"
        )
        key = "stage_a_val" if args.mode == "val" else "stage_a_final_test"
        report[key] = _evaluate_suite(title, uni_samples, args)
    elif args.mode == "val":
        if not args.skip_cefa_val:
            cefa_root = Path(args.cefa_root)
            if args.cefa_val_protocols:
                proto_list = list(args.cefa_val_protocols)
            else:
                proto_list = [str(cefa_root / rel) for rel in DEFAULT_CEFA_DEV_PROTOCOLS]
            cefa_samples = load_cefa_protocol(
                root_dir=args.cefa_root,
                protocol_file=proto_list,
                cefa_label_mode=args.cefa_label_mode,
                frames_per_video=args.cefa_frames_per_video,
            )
            report["in_domain_val_cefa_dev"] = _evaluate_suite(
                f"In-Domain Val: CeFA Dev ({args.cefa_frames_per_video} frames/video)",
                cefa_samples,
                args,
            )

        surf_val_samples = load_casia_surf_protocol(
            surf_root=args.surf_root,
            splits=("train",),
            protocol_level="video",
            frames_per_video=args.surf_frames_per_video,
        )
        report["cross_domain_val_surf_train"] = _evaluate_suite(
            f"Cross-Domain Val: CASIA-SURF Train 04/05/06 ({args.surf_frames_per_video} frames/video)",
            surf_val_samples,
            args,
        )
    else:
        print(
            "\n" + "!" * 76 + "\n"
            "WARNING: RUNNING FINAL HELD-OUT TEST (CASIA-SURF Val + Test: 01/02/03)\n"
            "Do NOT use these numbers for hyperparameter tuning or checkpoint selection.\n"
            + "!" * 76
        )
        surf_test_samples = load_casia_surf_protocol(
            surf_root=args.surf_root,
            splits=("dev", "test"),
            protocol_level="video",
            frames_per_video=args.surf_frames_per_video,
        )
        report["final_held_out_test_surf_dev_test"] = _evaluate_suite(
            f"FINAL HELD-OUT TEST: CASIA-SURF Val+Test 01/02/03 ({args.surf_frames_per_video} frames/video)",
            surf_test_samples,
            args,
        )

    out_path = args.output_json or (
        "./output/eval_val_report.json"
        if args.mode == "val"
        else "./output/eval_final_test_report.json"
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"\n[OK] Evaluation report saved to {out_path}")


if __name__ == "__main__":
    main()
