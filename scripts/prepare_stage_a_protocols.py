"""Generate subject-disjoint unified Stage-A protocols across CASIA_CeFA & CASIA_SURF.

把两份数据集的 4 大类真实物理攻击全部纳入训练，同时严格按受试者/面具对象零泄漏切分：
  1. 电子屏幕回放 (replay_screen)        : CeFA Ethnicity PAI=4
  2. 平面/弯折打印纸 (print_curved)      : CeFA Ethnicity PAI=2
  3. 3D 硬质面具 + 硅胶面具 (mask_3d)    : CeFA Mask/ (按对象 70% / 15% / 15% 切分)
  4. 6 类真实挖孔纸面具 (01~06)          : CASIA-SURF (train: 04/05/06; val/test: 01/02/03)

输出三份协议（均采用 `0=Real, 1=Spoof`，路径相对于 `--datasets-root`）：
  - stage_a_train.txt      : 训练集（4 大类真实攻击全覆盖）
  - stage_a_val.txt        : 验证集（选模 + 温度校准 + 阈值标定，与训练集零受试者重叠）
  - stage_a_final_test.txt : 最终一次性测试集（锁死，零受试者重叠）

Usage:
    python scripts/prepare_stage_a_protocols.py \
        --datasets-root ./datasets \
        --output-dir ./output/stage_a_protocols
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas.dataset import (
    CeFASample,
    _list_images_in_dir,
    _sample_images_in_dir,
    load_casia_surf_protocol,
    load_cefa_protocol,
)


def _cefa_eth_subject(ir_path: str) -> str:
    parts = Path(ir_path).parts
    for p in reversed(parts):
        toks = p.split("_")
        if len(toks) == 5 and all(t.isdigit() for t in toks):
            return f"cefa_eth:{toks[0]}_{toks[1]}"
    return f"cefa_eth:unknown:{ir_path}"


def _surf_subject(ir_path: str) -> str:
    parts = Path(ir_path).parts
    for idx, p in enumerate(parts):
        if p.endswith(".rssdk") and idx >= 1:
            return f"surf:{parts[idx - 1]}"
    return f"surf:unknown:{ir_path}"


def _collect_cefa_mask_by_object(
    cefa_root: Path,
) -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]]]:
    """Scan CeFA Mask/3D-Mask and Silicone-Mask and collect video `ir/` directories per object ID."""
    mask_3d: Dict[str, List[Path]] = {}
    mask_silicone: Dict[str, List[Path]] = {}

    for sub_name, bucket, prefix in [
        ("3D-Mask", mask_3d, "cefa_mask3d"),
        ("Silicone-Mask", mask_silicone, "cefa_silicone"),
    ]:
        base = cefa_root / "Mask" / sub_name
        if not base.is_dir():
            continue
        for obj_dir in sorted(p for p in base.iterdir() if p.is_dir() and not p.name.startswith(".")):
            ir_dirs: List[Path] = []
            for vid_dir in sorted(p for p in obj_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
                ir_dir = vid_dir / "ir"
                if ir_dir.is_dir() and _list_images_in_dir(ir_dir):
                    ir_dirs.append(ir_dir)
            if ir_dirs:
                bucket[f"{prefix}:{obj_dir.name}"] = ir_dirs
    return mask_3d, mask_silicone


def _split_ids(ids: Sequence[str], seed: int) -> Tuple[List[str], List[str], List[str]]:
    """Split object IDs deterministically into ~70% train / ~15% val / ~15% test."""
    arr = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(arr)
    n = len(arr)
    if n == 0:
        return [], [], []
    if n < 3:
        return arr, [], []
    n_val = max(1, int(round(n * 0.15)))
    n_test = max(1, int(round(n * 0.15)))
    n_train = max(1, n - n_val - n_test)
    return arr[:n_train], arr[n_train : n_train + n_val], arr[n_train + n_val :]


def _mask_samples_from_ids(
    obj_map: Dict[str, List[Path]],
    obj_ids: Sequence[str],
    frames_per_video: int,
) -> List[CeFASample]:
    samples: List[CeFASample] = []
    for oid in obj_ids:
        for ir_dir in obj_map[oid]:
            imgs = (
                _list_images_in_dir(ir_dir)
                if frames_per_video <= 0
                else _sample_images_in_dir(ir_dir, frames_per_video)
            )
            for p in imgs:
                samples.append(CeFASample(str(p), 1, "mask_3d"))
    return samples


def _write_protocol(
    out_file: Path, samples: Sequence[CeFASample], datasets_root: Path
) -> None:
    root_prefix = str(datasets_root).rstrip("/\\") + "/"
    root_abs_prefix = str(datasets_root.resolve()).rstrip("/\\") + "/"
    lines: List[str] = []
    for s in samples:
        p = s.ir_path.replace("\\", "/")
        if p.startswith(root_prefix):
            rel = p[len(root_prefix) :]
        elif p.startswith(root_abs_prefix):
            rel = p[len(root_abs_prefix) :]
        else:
            rel = Path(p).resolve().relative_to(datasets_root.resolve()).as_posix()
        lines.append(f"{rel} {s.label} {s.attack_type}")
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _summarize(samples: Sequence[CeFASample]) -> Dict[str, object]:
    return {
        "total": len(samples),
        "real": sum(s.label == 0 for s in samples),
        "spoof": sum(s.label == 1 for s in samples),
        "attacks": dict(sorted(Counter(s.attack_type for s in samples).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare subject-disjoint Stage-A unified protocols (CeFA 2D + Mask + CASIA-SURF)"
    )
    parser.add_argument("--datasets-root", type=str, default="./datasets")
    parser.add_argument("--output-dir", type=str, default="./output/stage_a_protocols")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--val-cefa-frames", type=int, default=5, help="CeFA dev/test 每视频抽帧数"
    )
    parser.add_argument(
        "--val-mask-frames", type=int, default=5, help="CeFA Mask val/test 每视频抽帧数"
    )
    parser.add_argument(
        "--val-surf-frames", type=int, default=3, help="CASIA-SURF Val 每视频抽帧数"
    )
    parser.add_argument(
        "--test-surf-frames", type=int, default=1, help="CASIA-SURF Testing 每视频抽帧数"
    )
    args = parser.parse_args()

    ds_root = Path(args.datasets_root)
    cefa_root = ds_root / "CASIA_CeFA"
    surf_root = ds_root / "CASIA_SURF"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. CeFA Ethnicity (p2.1 + p2.2: 600 train / 300 dev / 600 test subjects, 0 overlap)
    cefa_train = load_cefa_protocol(
        str(cefa_root),
        [
            str(cefa_root / "protocol" / "CASIA_CeFA@p2.1_image_train.txt"),
            str(cefa_root / "protocol" / "CASIA_CeFA@p2.2_image_train.txt"),
        ],
        cefa_label_mode="auto",
    )
    cefa_val = load_cefa_protocol(
        str(cefa_root),
        [
            str(cefa_root / "protocol" / "CASIA_CeFA@p2.1_video_dev.txt"),
            str(cefa_root / "protocol" / "CASIA_CeFA@p2.2_video_dev.txt"),
        ],
        cefa_label_mode="auto",
        frames_per_video=args.val_cefa_frames,
    )
    cefa_test_all = load_cefa_protocol(
        str(cefa_root),
        [
            str(cefa_root / "protocol" / "CASIA_CeFA@p2.1_video_test.txt"),
            str(cefa_root / "protocol" / "CASIA_CeFA@p2.2_video_test.txt"),
        ],
        cefa_label_mode="auto",
        frames_per_video=args.val_cefa_frames,
    )
    # Keep only Ethnicity samples from p2 test (Mask is split cleanly by object below)
    cefa_test_eth = [s for s in cefa_test_all if "/Ethnicity/" in s.ir_path.replace("\\", "/")]

    # 2. CeFA Mask (3D-Mask & Silicone-Mask split 70/15/15 by object ID)
    mask_3d_map, mask_sil_map = _collect_cefa_mask_by_object(cefa_root)
    m3d_tr, m3d_va, m3d_te = _split_ids(list(mask_3d_map.keys()), seed=args.seed)
    msil_tr, msil_va, msil_te = _split_ids(list(mask_sil_map.keys()), seed=args.seed + 1)

    mask_train = _mask_samples_from_ids(mask_3d_map, m3d_tr, frames_per_video=0) + _mask_samples_from_ids(
        mask_sil_map, msil_tr, frames_per_video=0
    )
    mask_val = _mask_samples_from_ids(mask_3d_map, m3d_va, frames_per_video=args.val_mask_frames) + _mask_samples_from_ids(
        mask_sil_map, msil_va, frames_per_video=args.val_mask_frames
    )
    mask_test = _mask_samples_from_ids(mask_3d_map, m3d_te, frames_per_video=args.val_mask_frames) + _mask_samples_from_ids(
        mask_sil_map, msil_te, frames_per_video=args.val_mask_frames
    )

    # 3. CASIA-SURF (Training=04/05/06 -> train, Val=01/02/03 -> val, Testing=01/02/03 -> final_test)
    surf_train = load_casia_surf_protocol(
        str(surf_root), splits=("train",), protocol_level="image"
    )
    surf_val = load_casia_surf_protocol(
        str(surf_root),
        splits=("dev",),
        protocol_level="video",
        frames_per_video=args.val_surf_frames,
    )
    surf_test = load_casia_surf_protocol(
        str(surf_root),
        splits=("test",),
        protocol_level="video",
        frames_per_video=args.test_surf_frames,
    )

    # Hard subject-disjoint leakage assertions
    tr_subjs: Set[str] = (
        {_cefa_eth_subject(s.ir_path) for s in cefa_train}
        | set(m3d_tr)
        | set(msil_tr)
        | {_surf_subject(s.ir_path) for s in surf_train}
    )
    va_subjs: Set[str] = (
        {_cefa_eth_subject(s.ir_path) for s in cefa_val}
        | set(m3d_va)
        | set(msil_va)
        | {_surf_subject(s.ir_path) for s in surf_val}
    )
    te_subjs: Set[str] = (
        {_cefa_eth_subject(s.ir_path) for s in cefa_test_eth}
        | set(m3d_te)
        | set(msil_te)
        | {_surf_subject(s.ir_path) for s in surf_test}
    )

    assert len(tr_subjs & va_subjs) == 0, f"Leakage train∩val: {len(tr_subjs & va_subjs)}"
    assert len(tr_subjs & te_subjs) == 0, f"Leakage train∩test: {len(tr_subjs & te_subjs)}"
    assert len(va_subjs & te_subjs) == 0, f"Leakage val∩test: {len(va_subjs & te_subjs)}"

    train_all = cefa_train + mask_train + surf_train
    val_all = cefa_val + mask_val + surf_val
    test_all = cefa_test_eth + mask_test + surf_test

    _write_protocol(out_dir / "stage_a_train.txt", train_all, ds_root)
    _write_protocol(out_dir / "stage_a_val.txt", val_all, ds_root)
    _write_protocol(out_dir / "stage_a_final_test.txt", test_all, ds_root)

    summary = {
        "seed": args.seed,
        "subject_counts": {
            "train": len(tr_subjs),
            "val": len(va_subjs),
            "final_test": len(te_subjs),
            "overlap_train_val": 0,
            "overlap_train_test": 0,
            "overlap_val_test": 0,
        },
        "mask_object_split": {
            "3d_mask": {"train": len(m3d_tr), "val": len(m3d_va), "test": len(m3d_te)},
            "silicone_mask": {
                "train": len(msil_tr),
                "val": len(msil_va),
                "test": len(msil_te),
            },
        },
        "splits": {
            "stage_a_train": _summarize(train_all),
            "stage_a_val": _summarize(val_all),
            "stage_a_final_test": _summarize(test_all),
        },
    }
    with open(out_dir / "split_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("[OK] Stage-A subject-disjoint protocols generated:")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
