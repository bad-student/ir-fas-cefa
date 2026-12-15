"""Export visual contact sheets and statistical breakdown of worst val errors.

Usage:
    python scripts/analyze_errors.py \
        --datasets-root ./datasets \
        --protocol ./output/stage_a_protocols/stage_a_val.txt \
        --onnx ./models/stage_a_full_fp32.onnx \
        --output-dir ./output/stage_a_full/error_analysis
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas.dataset import read_ir_grayscale
from ir_fas.inference import IRLivenessONNXPredictor


def parse_protocol(
    protocol_path: Path,
    datasets_root: Path,
    only_attacks: Optional[Sequence[str]] = None,
) -> List[Dict[str, object]]:
    allow = set(only_attacks) if only_attacks else None
    records: List[Dict[str, object]] = []
    with protocol_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            rel_path = parts[0]
            label = int(parts[1])
            attack = parts[2] if len(parts) >= 3 else ("real" if label == 0 else "spoof")
            if allow is not None and attack not in allow:
                continue
            full_path = datasets_root / rel_path
            domain = "SURF" if "CASIA_SURF" in rel_path else "CeFA"
            subject = _extract_subject(rel_path)
            records.append(
                {
                    "rel_path": rel_path,
                    "full_path": str(full_path),
                    "label": label,
                    "attack": attack,
                    "domain": domain,
                    "subject": subject,
                }
            )
    return records


def _extract_subject(rel_path: str) -> str:
    parts = rel_path.replace("\\", "/").split("/")
    for idx, p in enumerate(parts):
        if p.endswith(".rssdk") and idx >= 1:
            return parts[idx - 1]
    for p in reversed(parts):
        toks = p.split("_")
        if len(toks) == 5 and all(t.isdigit() for t in toks):
            return f"{toks[0]}_{toks[1]}"
        if len(toks) == 7 and all(t.isdigit() for t in toks):
            return f"M{toks[0]}_{toks[1]}"
    return parts[-3] if len(parts) >= 3 else "unknown"


def select_diverse_topk(
    items: List[Dict[str, object]],
    k: int,
    max_per_subject: int = 2,
) -> List[Dict[str, object]]:
    picked: List[Dict[str, object]] = []
    subj_cnt: Counter = Counter()
    for it in items:
        s = str(it["subject"])
        if subj_cnt[s] < max_per_subject:
            picked.append(it)
            subj_cnt[s] += 1
            if len(picked) >= k:
                break
    if len(picked) < k:
        picked_paths = {it["rel_path"] for it in picked}
        for it in items:
            if it["rel_path"] not in picked_paths:
                picked.append(it)
                if len(picked) >= k:
                    break
    return picked


def make_contact_sheet(
    items: Sequence[Dict[str, object]],
    title: str,
    out_path: Path,
    cols: int = 5,
    tile_size: int = 160,
    header_h: int = 44,
    footer_h: int = 44,
) -> None:
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    cell_w = tile_size + 12
    cell_h = tile_size + footer_h + 10
    canvas_w = cols * cell_w + 16
    canvas_h = header_h + rows * cell_h + 16
    canvas = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)

    cv2.putText(
        canvas,
        title,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (240, 240, 240),
        2,
        cv2.LINE_AA,
    )

    for idx, it in enumerate(items):
        r = idx // cols
        c = idx % cols
        x0 = 8 + c * cell_w + 6
        y0 = header_h + r * cell_h + 6

        img = read_ir_grayscale(str(it["full_path"]))
        orig_h, orig_w = img.shape[:2]
        resized = cv2.resize(img, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

        score = float(it["score"])
        label = int(it["label"])
        # Border color: red for error, green for correct
        thr = float(it["threshold"])
        is_err = (label == 1 and score >= thr) or (label == 0 and score < thr)
        border_color = (60, 60, 235) if is_err else (70, 200, 90)
        cv2.rectangle(
            canvas,
            (x0 - 2, y0 - 2),
            (x0 + tile_size + 1, y0 + tile_size + 1),
            border_color,
            2,
        )
        canvas[y0 : y0 + tile_size, x0 : x0 + tile_size] = rgb

        line1 = f"p={score:.3f} | {it['domain']} {it['attack']}"
        line2 = f"{it['subject']} ({orig_w}x{orig_h}) m={it['mean']:.0f}"
        cv2.putText(
            canvas,
            line1[:26],
            (x0, y0 + tile_size + 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (230, 230, 230),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            line2[:26],
            (x0, y0 + tile_size + 33),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (180, 180, 180),
            1,
            cv2.LINE_AA,
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)


def summarize_group(items: Sequence[Dict[str, object]], threshold: float) -> Dict[str, object]:
    if not items:
        return {"count": 0}
    scores = np.array([float(x["score"]) for x in items], dtype=np.float64)
    means = np.array([float(x["mean"]) for x in items], dtype=np.float64)
    stds = np.array([float(x["std"]) for x in items], dtype=np.float64)
    label = int(items[0]["label"])
    if label == 1:
        errs = [x for x in items if float(x["score"]) >= threshold]
    else:
        errs = [x for x in items if float(x["score"]) < threshold]

    err_subj = Counter(str(x["subject"]) for x in errs)
    all_subj = Counter(str(x["subject"]) for x in items)
    err_means = np.array([float(x["mean"]) for x in errs], dtype=np.float64) if errs else np.array([])
    err_stds = np.array([float(x["std"]) for x in errs], dtype=np.float64) if errs else np.array([])

    return {
        "count": len(items),
        "num_subjects": len(all_subj),
        "num_errors": len(errs),
        "error_rate": len(errs) / len(items),
        "error_subjects": len(err_subj),
        "top_error_subjects": err_subj.most_common(10),
        "score_p10": float(np.percentile(scores, 10)),
        "score_median": float(np.median(scores)),
        "score_p90": float(np.percentile(scores, 90)),
        "all_brightness_mean": float(means.mean()),
        "err_brightness_mean": float(err_means.mean()) if len(err_means) else None,
        "all_contrast_std": float(stds.mean()),
        "err_contrast_std": float(err_stds.mean()) if len(err_stds) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Stage-A val error analysis grids.")
    parser.add_argument("--datasets-root", type=str, default="./datasets")
    parser.add_argument(
        "--protocol", type=str, default="./output/stage_a_protocols/stage_a_val.txt"
    )
    parser.add_argument("--onnx", type=str, default="./models/stage_a_full_fp32.onnx")
    parser.add_argument(
        "--output-dir", type=str, default="./output/stage_a_full/error_analysis"
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument(
        "--attacks",
        nargs="+",
        default=["real", "01_e_s", "02_e_b", "03_en_s"],
        help="Subset of attacks to analyze (for speed).",
    )
    parser.add_argument("--topk", type=int, default=20)
    args = parser.parse_args()

    datasets_root = Path(args.datasets_root)
    protocol_path = Path(args.protocol)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = parse_protocol(protocol_path, datasets_root, only_attacks=args.attacks)
    predictor = IRLivenessONNXPredictor(
        onnx_path=args.onnx,
        input_size=128,
        threshold=args.threshold,
    )
    threshold = float(predictor.threshold)
    print(f"[Analyze] Loaded {len(records)} samples | threshold={threshold:.6f}")

    scored: List[Dict[str, object]] = []
    for rec in records:
        img = read_ir_grayscale(str(rec["full_path"]))
        res = predictor.predict(img)
        rec = dict(rec)
        rec["score"] = float(res["real_prob"])
        rec["threshold"] = threshold
        rec["mean"] = float(img.mean())
        rec["std"] = float(img.std())
        rec["shape"] = f"{img.shape[1]}x{img.shape[0]}"
        scored.append(rec)

    by_attack: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    by_real_domain: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for it in scored:
        by_attack[str(it["attack"])].append(it)
        if int(it["label"]) == 0:
            by_real_domain[str(it["domain"])].append(it)

    summary = {
        "onnx": args.onnx,
        "protocol": args.protocol,
        "threshold": threshold,
        "by_attack": {
            atk: summarize_group(items, threshold) for atk, items in sorted(by_attack.items())
        },
        "real_by_domain": {
            dom: summarize_group(items, threshold)
            for dom, items in sorted(by_real_domain.items())
        },
    }

    # Export contact sheets
    for atk in ("01_e_s", "02_e_b"):
        items = sorted(by_attack.get(atk, []), key=lambda x: float(x["score"]), reverse=True)
        worst = select_diverse_topk(items, k=args.topk, max_per_subject=2)
        make_contact_sheet(
            worst,
            title=f"Worst False Accepts (Spoof->Real): {atk} | thr={threshold:.4f}",
            out_path=out_dir / f"fp_{atk}_worst{args.topk}.png",
        )

    # Also export correctly caught 01_e_s / 02_e_b for visual contrast
    caught_pool = sorted(
        by_attack.get("01_e_s", []) + by_attack.get("02_e_b", []),
        key=lambda x: float(x["score"]),
    )
    caught = select_diverse_topk(caught_pool, k=10, max_per_subject=1)
    make_contact_sheet(
        caught,
        title=f"Well-Caught Spoof (01_e_s & 02_e_b, Lowest p_real) | thr={threshold:.4f}",
        out_path=out_dir / "tn_01_02_caught10.png",
    )

    # Worst False Rejects of Real (overall, plus SURF vs CeFA)
    real_sorted = sorted(by_attack.get("real", []), key=lambda x: float(x["score"]))
    real_worst = select_diverse_topk(real_sorted, k=args.topk, max_per_subject=2)
    make_contact_sheet(
        real_worst,
        title=f"Worst False Rejects (Real->Spoof) | thr={threshold:.4f}",
        out_path=out_dir / f"fn_real_worst{args.topk}.png",
    )

    summary_path = out_dir / "error_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"[Analyze] Saved summary and contact sheets to {out_dir}")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
