"""Cloud GPU training script for IR-MiniFASNet-CDC on CASIA-SURF CeFA.

Example (Cloud GPU):
    python scripts/train_cloud.py \
        --config configs/cefa_ir_default.json \
        --data-root /data/CASIA-SURF-CeFA \
        --train-protocol /data/CASIA-SURF-CeFA/phase1/4@1_train.txt \
        --val-protocol /data/CASIA-SURF-CeFA/phase2/4@1_dev_ref.txt \
        --output-dir ./output/ir_cefa_4_1 --amp --balanced-sampler

    --data-root 可传数据集总目录（按 train/dev/test 前缀自动定位 phase1/phase2），
    也可直接传 phase1（同时包含 train/ 与 dev/）；不要对 4@N_dev_ref.txt 传 phase2
    （虽然该文件位于 phase2/ 下，但其 dev/ 图片实际存放在 phase1/dev/）。

Dry-run smoke test (no dataset required):
    python scripts/train_cloud.py --dry-run --epochs 2 --batch-size 16 --output-dir ./output/dry_run
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler

# Allow running directly without editable install
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas.config import IRFASConfig
from ir_fas.dataset import (
    CASIACeFAIRDataset,
    CeFASample,
    IRSpoofAugmentor,
    SyntheticIRCeFADataset,
    load_casia_surf_protocol,
    load_cefa_protocol,
)
from ir_fas.losses import IRMultiTaskLoss
from ir_fas.metrics import compute_iso_metrics, fit_temperature_scaling
from ir_fas.model import build_ir_fas_model, summarize_edge_budget


class ModelEMA:
    """Exponential Moving Average of model weights & BN buffers for stable convergence."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            src = msd[k].detach()
            if v.dtype.is_floating_point:
                v.mul_(d).add_(src, alpha=1.0 - d)
            else:
                v.copy_(src)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_balanced_sampler(
    labels: List[int],
    num_samples: Optional[int] = None,
) -> WeightedRandomSampler:
    counts = np.bincount(labels, minlength=2)
    counts = np.maximum(counts, 1)
    class_weights = 1.0 / counts
    sample_weights = [float(class_weights[y]) for y in labels]
    n_draw = int(num_samples) if (num_samples and num_samples > 0) else len(sample_weights)
    return WeightedRandomSampler(
        weights=sample_weights, num_samples=n_draw, replacement=True
    )


def build_real_domain_balanced_sampler(
    samples: List[CeFASample],
    num_samples: Optional[int] = None,
) -> WeightedRandomSampler:
    """Balance 50% Real (split evenly across CeFA/SURF) + 50% Spoof (natural proportions, no 04/05/06 oversampling)."""
    real_groups: Dict[str, int] = {}
    n_spoof = 0
    tags: List[str] = []
    for s in samples:
        if s.label == 0:
            dom = "surf" if "CASIA_SURF" in s.ir_path.replace("\\", "/") else "cefa"
            tag = f"real_{dom}"
            real_groups[tag] = real_groups.get(tag, 0) + 1
            tags.append(tag)
        else:
            n_spoof += 1
            tags.append("spoof")

    per_real_dom = 0.5 / max(1, len(real_groups))
    weights: List[float] = []
    for tag in tags:
        if tag == "spoof":
            weights.append(0.5 / max(1, n_spoof))
        else:
            weights.append(per_real_dom / max(1, real_groups[tag]))
    n_draw = int(num_samples) if (num_samples and num_samples > 0) else len(weights)
    return WeightedRandomSampler(weights=weights, num_samples=n_draw, replacement=True)


def _sample_balance_group(sample: CeFASample) -> Tuple[int, str]:
    """Map a sample to (label, balance_subgroup) for domain- & attack-balanced sampling.

    - Bona fide (label=0): balanced across source datasets (e.g. CeFA real vs SURF real)
      so the model cannot exploit camera-domain shortcuts.
    - Spoof (label=1): balanced across major attack families (screen, print, 3d_mask, surf_cutout),
      with fine-grained SURF cutout sub-types balanced inside surf_cutout.
    """
    p = sample.ir_path.replace("\\", "/")
    domain = "surf" if "CASIA_SURF" in p else "cefa"
    if sample.label == 0:
        return 0, f"real_{domain}"
    atk = sample.attack_type
    if atk.startswith(("01_", "02_", "03_", "04_", "05_", "06_")):
        return 1, f"surf_cutout:{atk}"
    return 1, f"spoof:{atk}"


def build_attack_balanced_sampler(
    samples: List[CeFASample],
    num_samples: Optional[int] = None,
) -> WeightedRandomSampler:
    """Balance 50% Real (split evenly across domains) and 50% Spoof (split evenly across attack families)."""
    groups = [_sample_balance_group(s) for s in samples]
    # Count per subgroup
    sub_counts: Dict[Tuple[int, str], int] = {}
    for g in groups:
        sub_counts[g] = sub_counts.get(g, 0) + 1

    # Assign 0.5 total probability mass to Real subgroups (equal per domain)
    real_subs = [g for g in sub_counts if g[0] == 0]
    spoof_subs = [g for g in sub_counts if g[0] == 1]

    group_mass: Dict[Tuple[int, str], float] = {}
    if real_subs:
        per_real = 0.5 / len(real_subs)
        for g in real_subs:
            group_mass[g] = per_real

    # Group spoof subgroups into top-level families (so 3 SURF cutout subtypes share 1 family mass)
    spoof_families: Dict[str, List[Tuple[int, str]]] = {}
    for g in spoof_subs:
        fam = g[1].split(":", 1)[0] if g[1].startswith("surf_cutout:") else g[1]
        spoof_families.setdefault(fam, []).append(g)

    if spoof_families:
        per_fam = 0.5 / len(spoof_families)
        for fam_subs in spoof_families.values():
            per_sub = per_fam / len(fam_subs)
            for g in fam_subs:
                group_mass[g] = per_sub

    sample_weights = [
        float(group_mass[g] / max(1, sub_counts[g])) for g in groups
    ]
    n_draw = int(num_samples) if (num_samples and num_samples > 0) else len(sample_weights)
    return WeightedRandomSampler(
        weights=sample_weights, num_samples=n_draw, replacement=True
    )


def build_real_domain_balanced_sampler(
    samples: List[CeFASample],
    num_samples: Optional[int] = None,
) -> WeightedRandomSampler:
    """Balance 50% Real (split evenly across CeFA/SURF) + 50% Spoof (natural proportions, no 04/05/06 oversampling)."""
    real_groups: Dict[str, int] = {}
    n_spoof = 0
    tags: List[str] = []
    for s in samples:
        if s.label == 0:
            dom = "surf" if "CASIA_SURF" in s.ir_path.replace("\\", "/") else "cefa"
            tag = f"real_{dom}"
            real_groups[tag] = real_groups.get(tag, 0) + 1
            tags.append(tag)
        else:
            n_spoof += 1
            tags.append("spoof")

    per_real_dom = 0.5 / max(1, len(real_groups))
    weights: List[float] = []
    for tag in tags:
        if tag == "spoof":
            weights.append(0.5 / max(1, n_spoof))
        else:
            weights.append(per_real_dom / max(1, real_groups[tag]))
    n_draw = int(num_samples) if (num_samples and num_samples > 0) else len(weights)
    return WeightedRandomSampler(weights=weights, num_samples=n_draw, replacement=True)


def compute_selection_score(
    val_metrics: Dict[str, object],
    cross_metrics: Optional[Dict[str, object]],
    select_metric: str,
) -> Tuple[float, str]:
    """Compute scalar model-selection score (higher is better) and description."""
    if cross_metrics is not None and select_metric.startswith("cross_"):
        c_auc = float(cross_metrics["roc_auc"])
        bp5 = cross_metrics["apcer_at_bpcer"]["bpcer=0.05"]
        c_apcer5 = float(bp5["apcer_overall"])
        if select_metric == "cross_auc":
            return c_auc, f"cross_auc={c_auc:.4f}"
        if select_metric == "cross_apcer_at_bpcer5":
            score = 1.0 - c_apcer5
            return score, f"1-cross_apcer@bpcer5%={score:.4f} (apcer={c_apcer5*100:.2f}%)"
        # Default cross_composite: equal weight on cross-dataset ROC-AUC and (1 - APCER@BPCER=5%)
        score = 0.5 * c_auc + 0.5 * (1.0 - c_apcer5)
        return (
            score,
            f"cross_composite={score:.4f} (AUC={c_auc:.4f}, APCER@BPCER5%={c_apcer5*100:.2f}%)",
        )

    v_auc = float(val_metrics["roc_auc"])
    v_bp5 = float(val_metrics["apcer_at_bpcer"]["bpcer=0.05"]["apcer_overall"])
    v_bp5_max = float(val_metrics["apcer_at_bpcer"]["bpcer=0.05"]["apcer_max"])
    if select_metric == "val_worst_composite":
        score = 0.35 * v_auc + 0.35 * (1.0 - v_bp5) + 0.30 * (1.0 - v_bp5_max)
        return (
            score,
            f"val_worst_composite={score:.4f} "
            f"(AUC={v_auc:.4f}, APCER@BP5%={v_bp5*100:.2f}%, APCER_max@BP5%={v_bp5_max*100:.2f}%)",
        )
    score = 0.5 * v_auc + 0.5 * (1.0 - v_bp5)
    return (
        score,
        f"val_composite={score:.4f} (AUC={v_auc:.4f}, APCER@BPCER5%={v_bp5*100:.2f}%)",
    )


def collect_logits(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    model.eval()
    all_logits: List[np.ndarray] = []
    all_labels: List[int] = []
    all_attacks: List[str] = []
    with torch.no_grad():
        for ir_img, _, _, labels, atk_types in loader:
            ir_img = ir_img.to(device, non_blocking=True)
            logits = model(ir_img).cpu().numpy()
            all_logits.append(logits)
            all_labels.extend(labels.numpy().tolist())
            all_attacks.extend(list(atk_types))
    return np.concatenate(all_logits, axis=0), np.asarray(all_labels), all_attacks


def evaluate_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> Dict[str, object]:
    model.eval()
    all_labels: List[int] = []
    all_real_scores: List[float] = []
    all_attacks: List[str] = []

    with torch.no_grad():
        for ir_img, _, _, labels, atk_types in loader:
            ir_img = ir_img.to(device, non_blocking=True)
            logits = model(ir_img)
            probs = F.softmax(logits, dim=1)
            real_probs = probs[:, 0].cpu().numpy()

            all_real_scores.extend(real_probs.tolist())
            all_labels.extend(labels.numpy().tolist())
            all_attacks.extend(list(atk_types))

    return compute_iso_metrics(
        np.asarray(all_labels),
        np.asarray(all_real_scores),
        threshold=threshold,
        attack_types=all_attacks,
    )


def train(args: argparse.Namespace) -> None:
    cfg = IRFASConfig.from_json(args.config) if args.config else IRFASConfig()
    # CLI overrides
    for field in (
        "arch",
        "input_size",
        "embedding_size",
        "width_mult",
        "cdc_theta",
        "dropout",
        "epochs",
        "warmup_epochs",
        "batch_size",
        "lr",
        "weight_decay",
        "lambda_cls",
        "lambda_pix",
        "lambda_ft",
        "focal_gamma",
        "label_smoothing",
        "ema_decay",
        "decision_threshold",
        "pix_fusion_alpha",
        "use_clahe",
        "p_occlusion",
        "p_replay_glare",
        "p_curved_shade",
        "p_print_artifacts",
        "p_mask3d_artifacts",
        "p_ir_illum",
        "p_eye_cutout",
        "p_real_glare_blur",
        "p_geom_aug",
        "label_mode",
        "seed",
    ):
        val = getattr(args, field, None)
        if val is not None:
            setattr(cfg, field, val)

    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)
    cfg.save_json(os.path.join(args.output_dir, "resolved_config.json"))

    print(
        f"[Config] Device: {device} | Input: 1x{cfg.input_size}x{cfg.input_size} | Mask: {cfg.mask_size}x{cfg.mask_size}"
    )

    if args.dry_run:
        print("[Dry-Run] Using SyntheticIRCeFADataset for pipeline verification.")
        train_ds = SyntheticIRCeFADataset(
            num_samples=96,
            input_size=cfg.input_size,
            mask_size=cfg.mask_size,
            is_train=True,
            seed=cfg.seed,
        )
        val_ds = SyntheticIRCeFADataset(
            num_samples=48,
            input_size=cfg.input_size,
            mask_size=cfg.mask_size,
            is_train=False,
            seed=cfg.seed + 1,
        )
        train_sampler = None
        cross_val_loader = None
    else:
        assert args.data_root is not None, "--data-root is required unless --dry-run is set"
        train_samples = load_cefa_protocol(
            args.data_root,
            args.train_protocol,
            cefa_label_mode=cfg.label_mode,
            frames_per_video=args.train_frames_per_video,
        )
        assert len(train_samples) > 0, f"No training samples found in {args.data_root}"

        if args.val_protocol or args.val_root:
            val_samples = load_cefa_protocol(
                args.val_root or args.data_root,
                args.val_protocol,
                cefa_label_mode=cfg.label_mode,
                frames_per_video=args.val_frames_per_video,
            )
            assert len(val_samples) > 0, "No validation samples found"
        else:
            rng = random.Random(cfg.seed)
            shuffled = list(train_samples)
            rng.shuffle(shuffled)
            assert len(shuffled) >= 2, "Need at least 2 samples to split train/val"
            split_idx = max(1, min(len(shuffled) - 1, int(0.85 * len(shuffled))))
            train_samples, val_samples = shuffled[:split_idx], shuffled[split_idx:]

        print(
            f"[Data] Train: {len(train_samples)} "
            f"(Real={sum(s.label == 0 for s in train_samples)}, Spoof={sum(s.label == 1 for s in train_samples)})"
        )
        print(
            f"[Data] In-Domain Val (CeFA, {args.val_frames_per_video} frames/video): {len(val_samples)} "
            f"(Real={sum(s.label == 0 for s in val_samples)}, Spoof={sum(s.label == 1 for s in val_samples)})"
        )

        augmentor = IRSpoofAugmentor(
            input_size=cfg.input_size,
            mask_size=cfg.mask_size,
            p_occlusion=cfg.p_occlusion,
            p_replay_glare=cfg.p_replay_glare,
            p_curved_shade=cfg.p_curved_shade,
            p_print_artifacts=cfg.p_print_artifacts,
            p_mask3d_artifacts=cfg.p_mask3d_artifacts,
            p_ir_illum=cfg.p_ir_illum,
            p_eye_cutout=cfg.p_eye_cutout,
            p_real_glare_blur=cfg.p_real_glare_blur,
            p_geom_aug=cfg.p_geom_aug,
            use_clahe=cfg.use_clahe,
        )
        use_ft = cfg.lambda_ft > 0.0
        train_ds = CASIACeFAIRDataset(
            train_samples,
            input_size=cfg.input_size,
            mask_size=cfg.mask_size,
            is_train=True,
            seed=cfg.seed,
            augmentor=augmentor,
            compute_ft=use_ft,
            use_clahe=cfg.use_clahe,
        )
        val_ds = CASIACeFAIRDataset(
            val_samples,
            input_size=cfg.input_size,
            mask_size=cfg.mask_size,
            is_train=False,
            compute_ft=False,
            use_clahe=cfg.use_clahe,
        )
        if args.real_domain_balanced_sampler:
            train_sampler = build_real_domain_balanced_sampler(
                train_samples, num_samples=args.max_samples_per_epoch
            )
            print(
                f"[Sampler] Using real-domain balanced sampler (natural spoof proportions, "
                f"num_samples={len(train_sampler)}/epoch)"
            )
        elif args.attack_balanced_sampler:
            train_sampler = build_attack_balanced_sampler(
                train_samples, num_samples=args.max_samples_per_epoch
            )
            print(
                f"[Sampler] Using domain- & attack-family balanced sampler "
                f"(num_samples={len(train_sampler)}/epoch)"
            )
        elif args.balanced_sampler:
            train_sampler = build_balanced_sampler(
                [s.label for s in train_samples],
                num_samples=args.max_samples_per_epoch,
            )
        else:
            train_sampler = None

        cross_val_loader = None
        if args.cross_val_surf_root:
            # 严格只允许使用 CASIA-SURF Training (04/05/06 攻击) 做跨库选模，
            # 保留 CASIA-SURF Val/Test (01/02/03 攻击) 作为最终一次性测试集。
            cross_samples = load_casia_surf_protocol(
                surf_root=args.cross_val_surf_root,
                splits=("train",),
                protocol_level="video",
                frames_per_video=args.cross_val_frames_per_video,
            )
            assert len(cross_samples) > 0, "No CASIA-SURF cross-val samples found"
            print(
                f"[Data] Cross-Domain Val (CASIA-SURF train 04/05/06, "
                f"{args.cross_val_frames_per_video} frames/video): {len(cross_samples)} "
                f"(Real={sum(s.label == 0 for s in cross_samples)}, "
                f"Spoof={sum(s.label == 1 for s in cross_samples)})"
            )
            cross_val_ds = CASIACeFAIRDataset(
                cross_samples,
                input_size=cfg.input_size,
                mask_size=cfg.mask_size,
                is_train=False,
                compute_ft=False,
                use_clahe=cfg.use_clahe,
            )
            cross_val_loader = DataLoader(
                cross_val_ds,
                batch_size=cfg.batch_size,
                shuffle=False,
                num_workers=args.num_workers,
                pin_memory=(device.type == "cuda"),
            )

    dl_generator = torch.Generator()
    dl_generator.manual_seed(cfg.seed)
    assert len(train_ds) >= 2, "训练集至少需要 2 个样本，否则 BatchNorm 无法训练"
    # 尾批次只剩单样本时 BatchNorm 训练态会报错；数据集不足一个批次时保留唯一批次
    drop_last = len(train_ds) > cfg.batch_size
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        worker_init_fn=seed_worker if args.num_workers > 0 else None,
        generator=dl_generator,
        drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = build_ir_fas_model(
        arch=cfg.arch,
        input_size=cfg.input_size,
        num_channels=cfg.num_channels,
        num_classes=cfg.num_classes,
        embedding_size=cfg.embedding_size,
        dropout_prob=cfg.dropout,
        cdc_theta=cfg.cdc_theta,
        width_mult=cfg.width_mult,
        include_aux_heads=(cfg.lambda_ft > 0.0 or cfg.lambda_pix > 0.0),
        include_ft_head=(cfg.lambda_ft > 0.0),
        include_pix_head=(cfg.lambda_pix > 0.0),
        pix_fusion_alpha=cfg.pix_fusion_alpha,
    ).to(device)
    ema: Optional[ModelEMA] = (
        ModelEMA(model, decay=cfg.ema_decay) if cfg.ema_decay > 0.0 else None
    )
    if ema is not None:
        print(f"[EMA] Enabled ModelEMA (decay={cfg.ema_decay})")

    budget = summarize_edge_budget(
        model.get_deploy_model(pix_fusion_alpha=cfg.pix_fusion_alpha),
        input_size=cfg.input_size,
    )
    print(
        f"[Edge Budget] Arch: {cfg.arch} | Deploy Params: {budget['params_M']:.2f}M | "
        f"MACs: {budget['macs_M']:.2f}M (after deploy fold & aux pruning)"
    )

    criterion = IRMultiTaskLoss(
        lambda_cls=cfg.lambda_cls,
        lambda_pix=cfg.lambda_pix,
        lambda_ft=cfg.lambda_ft,
        focal_gamma=cfg.focal_gamma,
        label_smoothing=cfg.label_smoothing,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )

    def lr_lambda(epoch: int) -> float:
        if epoch < cfg.warmup_epochs:
            return float(epoch + 1) / float(max(1, cfg.warmup_epochs))
        progress = float(epoch - cfg.warmup_epochs) / float(
            max(1, cfg.epochs - cfg.warmup_epochs)
        )
        return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    use_amp = args.amp and device.type == "cuda"
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        def autocast_ctx():
            return torch.amp.autocast("cuda", enabled=True) if use_amp else contextlib.nullcontext()
    else:
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

        def autocast_ctx():
            return torch.cuda.amp.autocast(enabled=True) if use_amp else contextlib.nullcontext()

    start_epoch = 0
    best_score = -float("inf")
    best_acer = float("inf")
    select_metric = (
        args.select_metric
        if args.select_metric
        else ("cross_composite" if cross_val_loader is not None else "val_composite")
    )
    print(f"[Model Selection] Criterion: {select_metric}")

    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        raw_sd = ckpt.get("raw_model_state_dict") or ckpt["model_state_dict"]
        model.load_state_dict(raw_sd)
        if ema is not None and ckpt.get("ema_state_dict") is not None:
            ema.ema.load_state_dict(ckpt["ema_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_score = float(ckpt.get("best_score", -float("inf")))
        best_acer = float(ckpt.get("best_acer", float("inf")))
        print(
            f"[Resume] From {args.resume} (epoch={start_epoch}, "
            f"best_score={best_score:.4f}, best_acer={best_acer:.4f})"
        )

    history: List[Dict[str, object]] = []

    for epoch in range(start_epoch, cfg.epochs):
        t0 = time.time()
        model.train()
        if hasattr(train_ds, "set_epoch"):
            train_ds.set_epoch(epoch)
        running = {"loss_total": 0.0, "loss_cls": 0.0, "loss_pix": 0.0, "loss_ft": 0.0}
        steps = 0

        for ir_img, ft_target, pix_mask, labels, _ in train_loader:
            ir_img = ir_img.to(device, non_blocking=True)
            ft_target = ft_target.to(device, non_blocking=True)
            pix_mask = pix_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx():
                cls_logits, ft_pred, pix_logits = model(ir_img, return_aux=True)
                loss, stats = criterion(
                    cls_logits=cls_logits,
                    labels=labels,
                    ft_pred=ft_pred,
                    ft_target=ft_target,
                    pix_logits=pix_logits,
                    pix_mask=pix_mask,
                )

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)

            for k in running:
                running[k] += stats[k]
            steps += 1

        scheduler.step()
        avg_train = {k: v / max(1, steps) for k, v in running.items()}

        eval_model = ema.ema if ema is not None else model
        val_metrics = evaluate_epoch(
            eval_model, val_loader, device, threshold=cfg.decision_threshold
        )
        cross_metrics = (
            evaluate_epoch(
                eval_model, cross_val_loader, device, threshold=cfg.decision_threshold
            )
            if cross_val_loader is not None
            else None
        )
        sel_score, sel_desc = compute_selection_score(
            val_metrics, cross_metrics, select_metric
        )
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        val_bp5 = val_metrics["apcer_at_bpcer"]["bpcer=0.05"]["apcer_overall"]
        val_bp5_max = val_metrics["apcer_at_bpcer"]["bpcer=0.05"]["apcer_max"]
        msg = (
            f"Epoch [{epoch + 1:02d}/{cfg.epochs:02d}] ({elapsed:.1f}s) | LR={cur_lr:.2e} | "
            f"Loss={avg_train['loss_total']:.4f} (cls={avg_train['loss_cls']:.4f}, "
            f"pix={avg_train['loss_pix']:.4f}, ft={avg_train['loss_ft']:.4f}) | "
            f"Val AUC={val_metrics['roc_auc']:.4f} EER={val_metrics['eer']*100:.2f}% "
            f"APCER@BP5%={val_bp5*100:.2f}% (max={val_bp5_max*100:.2f}%)"
        )
        if cross_metrics is not None:
            c_bp1 = cross_metrics["apcer_at_bpcer"]["bpcer=0.01"]["apcer_overall"]
            c_bp5 = cross_metrics["apcer_at_bpcer"]["bpcer=0.05"]["apcer_overall"]
            c_bp5_max = cross_metrics["apcer_at_bpcer"]["bpcer=0.05"]["apcer_max"]
            msg += (
                f" | SURF CrossVal AUC={cross_metrics['roc_auc']:.4f} "
                f"EER={cross_metrics['eer']*100:.2f}% "
                f"APCER@BP1%={c_bp1*100:.2f}% "
                f"APCER@BP5%={c_bp5*100:.2f}% (max={c_bp5_max*100:.2f}%)"
            )
        print(msg)

        epoch_record: Dict[str, object] = {
            "epoch": epoch + 1,
            "lr": cur_lr,
            "train": avg_train,
            "val": val_metrics,
            "selection_metric": select_metric,
            "selection_score": sel_score,
        }
        if cross_metrics is not None:
            epoch_record["cross_val"] = cross_metrics
        history.append(epoch_record)

        is_new_best = sel_score > best_score
        next_best_score = max(best_score, sel_score)
        next_best_acer = min(best_acer, float(val_metrics["acer"]))
        ckpt_payload = {
            "epoch": epoch + 1,
            "model_state_dict": eval_model.state_dict(),
            "raw_model_state_dict": model.state_dict() if ema is not None else None,
            "ema_state_dict": ema.ema.state_dict() if ema is not None else None,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "select_metric": select_metric,
            "best_score": next_best_score,
            "best_acer": next_best_acer,
            "val_metrics": val_metrics,
            "cross_val_metrics": cross_metrics,
            "config": cfg.to_dict(),
        }
        torch.save(ckpt_payload, os.path.join(args.output_dir, "checkpoint_latest.pth"))

        if is_new_best:
            best_score = sel_score
            best_acer = next_best_acer
            torch.save(ckpt_payload, os.path.join(args.output_dir, "checkpoint_best.pth"))
            print(f"  -> Saved new best checkpoint ({sel_desc})")

    with open(os.path.join(args.output_dir, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    # Post-hoc temperature scaling calibration on the best checkpoint
    best_ckpt_path = os.path.join(args.output_dir, "checkpoint_best.pth")
    calib_loader = cross_val_loader if cross_val_loader is not None else val_loader
    calib_source = "cross_val_surf_train" if cross_val_loader is not None else "in_domain_val"
    if not args.skip_calibration and os.path.isfile(best_ckpt_path):
        best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model_state_dict"])
        raw_logits, calib_labels, calib_atks = collect_logits(model, calib_loader, device)
        cal = fit_temperature_scaling(raw_logits, calib_labels)
        temp = float(cal["temperature"])

        scaled = raw_logits / temp
        shifted = scaled - np.max(scaled, axis=1, keepdims=True)
        exp_v = np.exp(shifted)
        cal_real_probs = (exp_v / np.sum(exp_v, axis=1, keepdims=True))[:, 0]
        cal_metrics = compute_iso_metrics(
            calib_labels, cal_real_probs, threshold=None, attack_types=calib_atks
        )
        cal_bp5_thr = float(cal_metrics["apcer_at_bpcer"]["bpcer=0.05"]["threshold"])
        cal_eer_thr = float(cal_metrics["eer_threshold"])

        calibration_summary = {
            "source": calib_source,
            "temperature": temp,
            "nll_before": cal["nll_before"],
            "nll_after": cal["nll_after"],
            "calibrated_eer_threshold": cal_eer_thr,
            "calibrated_bpcer5_threshold": cal_bp5_thr,
            "roc_auc": cal_metrics["roc_auc"],
            "apcer_at_bpcer5": cal_metrics["apcer_at_bpcer"]["bpcer=0.05"]["apcer_overall"],
        }
        best_ckpt.setdefault("config", cfg.to_dict())
        best_ckpt["config"]["temperature"] = temp
        best_ckpt["config"]["decision_threshold"] = cal_bp5_thr
        best_ckpt["calibration"] = calibration_summary
        torch.save(best_ckpt, best_ckpt_path)
        with open(
            os.path.join(args.output_dir, "calibration_summary.json"), "w", encoding="utf-8"
        ) as f:
            json.dump(calibration_summary, f, indent=2)
        print(
            f"[Calibration] ({calib_source}) T={temp:.4f} | "
            f"NLL: {cal['nll_before']:.4f} -> {cal['nll_after']:.4f} | "
            f"Calibrated thr(BPCER=5%)={cal_bp5_thr:.4f}, thr(EER)={cal_eer_thr:.4f}"
        )

    print(f"\nTraining complete. Best {select_metric}: {best_score:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cloud GPU trainer for IR-MiniFASNet-CDC (CASIA-SURF CeFA)"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--val-root", type=str, default=None)
    parser.add_argument(
        "--train-protocol",
        type=str,
        default=None,
        help="CeFA 训练协议路径（支持逗号分隔多个协议文件）",
    )
    parser.add_argument(
        "--val-protocol",
        type=str,
        default=None,
        help="CeFA 同库验证协议路径（支持逗号分隔多个协议文件）",
    )
    parser.add_argument(
        "--train-frames-per-video",
        type=int,
        default=1,
        help="当训练协议为视频级目录时，每段视频均匀抽帧数",
    )
    parser.add_argument(
        "--val-frames-per-video",
        type=int,
        default=5,
        help="CeFA 同库验证集每段视频均匀抽帧数（默认 5 帧，避免仅取首帧）",
    )
    parser.add_argument(
        "--cross-val-surf-root",
        type=str,
        default=None,
        help="CASIA_SURF 根目录：启用跨库验证（严格只用 Training 04/05/06 三类攻击选模）",
    )
    parser.add_argument(
        "--cross-val-frames-per-video",
        type=int,
        default=1,
        help="CASIA-SURF 跨库验证集每段视频均匀抽帧数（默认 1 帧，共 1200 视频）",
    )
    parser.add_argument(
        "--select-metric",
        type=str,
        default=None,
        choices=[
            "cross_composite",
            "cross_auc",
            "cross_apcer_at_bpcer5",
            "val_composite",
            "val_worst_composite",
        ],
        help="选模指标；val_worst_composite 同时约束 AUC、整体 APCER@BP5%% 与最差攻击 APCER_max@BP5%%",
    )
    parser.add_argument(
        "--label-mode", type=str, default=None, choices=["cefa", "repo", "auto"]
    )
    parser.add_argument("--output-dir", type=str, default="./output/ir_cefa")
    parser.add_argument(
        "--arch",
        type=str,
        default=None,
        choices=["ir_minifas_cdc", "ir_fas_v2"],
        help="模型骨干架构（Stage A=ir_minifas_cdc，Stage B=ir_fas_v2）",
    )
    parser.add_argument("--input-size", type=int, default=None)
    parser.add_argument("--embedding-size", type=int, default=None)
    parser.add_argument("--width-mult", type=float, default=None)
    parser.add_argument("--cdc-theta", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--lambda-cls", type=float, default=None)
    parser.add_argument("--lambda-pix", type=float, default=None)
    parser.add_argument("--lambda-ft", type=float, default=None)
    parser.add_argument("--focal-gamma", type=float, default=None)
    parser.add_argument("--label-smoothing", type=float, default=None)
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=None,
        help="ModelEMA 衰减系数（0.0=关闭，Stage B 推荐 0.995）",
    )
    parser.add_argument(
        "--decision-threshold",
        type=float,
        default=None,
        help="固定判决阈值，应在独立开发集上校准",
    )
    parser.add_argument(
        "--pix-fusion-alpha",
        type=float,
        default=None,
        help="部署期 PixBiS 空间融合权重 [0, 1]（0.0=仅主分类头；0.5=主分类与16x16网格各占50%%）",
    )
    parser.add_argument(
        "--use-clahe",
        action="store_true",
        default=None,
        help="开启前景安全 CLAHE 对比度增强（训练、验证与导出 ONNX 元数据自动同步）",
    )
    parser.add_argument("--p-occlusion", type=float, default=None)
    parser.add_argument("--p-replay-glare", type=float, default=None)
    parser.add_argument("--p-curved-shade", type=float, default=None)
    parser.add_argument("--p-print-artifacts", type=float, default=None)
    parser.add_argument("--p-mask3d-artifacts", type=float, default=None)
    parser.add_argument("--p-ir-illum", type=float, default=None)
    parser.add_argument(
        "--p-eye-cutout",
        type=float,
        default=None,
        help="合成「仅挖眼+无鼻梁高光」纸面具的概率（默认 0.0，推荐 0.35）",
    )
    parser.add_argument(
        "--p-real-glare-blur",
        type=float,
        default=None,
        help="真人鲁棒性增强概率：模拟眼镜反光/暗灰模糊，降低误拒（默认 0.0，推荐 0.30）",
    )
    parser.add_argument(
        "--p-geom-aug",
        type=float,
        default=None,
        help="轻量对称几何增强概率（±8°旋转/±8%缩放/±6%平移，默认 0.0，Stage B 推荐 0.50）",
    )
    parser.add_argument(
        "--max-samples-per-epoch",
        type=int,
        default=None,
        help="配合均衡采样器限制每 epoch 抽样总数（如 80000，抑制冗余帧过拟合并提速）",
    )
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument(
        "--real-domain-balanced-sampler",
        action="store_true",
        help="50%% 真人按 CeFA/SURF 域均分 + 50%% 假脸保持自然分布（不过采样 04/05/06）",
    )
    parser.add_argument(
        "--attack-balanced-sampler",
        action="store_true",
        help="按数据源与攻击大类均衡采样（50%% 真人按库均分 + 50%% 假脸按屏幕/打印/3D/挖孔4大类均分）",
    )
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--skip-calibration",
        action="store_true",
        help="跳过训练结束后的温度缩放校准",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
