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
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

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
    IRSpoofAugmentor,
    SyntheticIRCeFADataset,
    load_cefa_protocol,
)
from ir_fas.losses import IRMultiTaskLoss
from ir_fas.metrics import compute_iso_metrics
from ir_fas.model import build_ir_minifas_cdc, summarize_edge_budget


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_balanced_sampler(labels: List[int]) -> WeightedRandomSampler:
    counts = np.bincount(labels, minlength=2)
    counts = np.maximum(counts, 1)
    class_weights = 1.0 / counts
    sample_weights = [float(class_weights[y]) for y in labels]
    return WeightedRandomSampler(
        weights=sample_weights, num_samples=len(sample_weights), replacement=True
    )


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
        "input_size",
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
        "decision_threshold",
        "p_cutout",
        "p_partial",
        "p_replay_glare",
        "p_curved_shade",
        "p_print_artifacts",
        "p_mask3d_artifacts",
        "p_ir_illum",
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
    else:
        assert args.data_root is not None, "--data-root is required unless --dry-run is set"
        train_samples = load_cefa_protocol(
            args.data_root, args.train_protocol, cefa_label_mode=cfg.label_mode
        )
        assert len(train_samples) > 0, f"No training samples found in {args.data_root}"

        if args.val_protocol or args.val_root:
            val_samples = load_cefa_protocol(
                args.val_root or args.data_root,
                args.val_protocol,
                cefa_label_mode=cfg.label_mode,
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
            f"[Data] Val:   {len(val_samples)} "
            f"(Real={sum(s.label == 0 for s in val_samples)}, Spoof={sum(s.label == 1 for s in val_samples)})"
        )

        augmentor = IRSpoofAugmentor(
            input_size=cfg.input_size,
            mask_size=cfg.mask_size,
            p_cutout=cfg.p_cutout,
            p_partial=cfg.p_partial,
            p_replay_glare=cfg.p_replay_glare,
            p_curved_shade=cfg.p_curved_shade,
            p_print_artifacts=cfg.p_print_artifacts,
            p_mask3d_artifacts=cfg.p_mask3d_artifacts,
            p_ir_illum=cfg.p_ir_illum,
        )
        train_ds = CASIACeFAIRDataset(
            train_samples,
            input_size=cfg.input_size,
            mask_size=cfg.mask_size,
            is_train=True,
            seed=cfg.seed,
            augmentor=augmentor,
        )
        val_ds = CASIACeFAIRDataset(
            val_samples,
            input_size=cfg.input_size,
            mask_size=cfg.mask_size,
            is_train=False,
        )
        train_sampler = (
            build_balanced_sampler([s.label for s in train_samples])
            if args.balanced_sampler
            else None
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

    model = build_ir_minifas_cdc(
        input_size=cfg.input_size,
        num_channels=cfg.num_channels,
        num_classes=cfg.num_classes,
        embedding_size=cfg.embedding_size,
        dropout_prob=cfg.dropout,
        cdc_theta=cfg.cdc_theta,
        width_mult=cfg.width_mult,
        include_aux_heads=True,
    ).to(device)

    budget = summarize_edge_budget(model.get_deploy_model(), input_size=cfg.input_size)
    print(
        f"[Edge Budget] Deploy Params: {budget['params_M']:.2f}M | "
        f"MACs: {budget['macs_M']:.2f}M (after Rep-CDC fold & aux pruning)"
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
    best_acer = float("inf")
    if args.resume and os.path.isfile(args.resume):
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = int(ckpt.get("epoch", 0))
        best_acer = float(ckpt.get("best_acer", float("inf")))
        print(f"[Resume] From {args.resume} (epoch={start_epoch}, best_acer={best_acer:.4f})")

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

            for k in running:
                running[k] += stats[k]
            steps += 1

        scheduler.step()
        avg_train = {k: v / max(1, steps) for k, v in running.items()}

        val_metrics = evaluate_epoch(
            model, val_loader, device, threshold=cfg.decision_threshold
        )
        elapsed = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch [{epoch + 1:02d}/{cfg.epochs:02d}] ({elapsed:.1f}s) | LR={cur_lr:.2e} | "
            f"Loss={avg_train['loss_total']:.4f} (cls={avg_train['loss_cls']:.4f}, "
            f"pix={avg_train['loss_pix']:.4f}, ft={avg_train['loss_ft']:.4f}) | "
            f"Val ACER={val_metrics['acer']*100:.2f}% | EER={val_metrics['eer']*100:.2f}% | "
            f"AUC={val_metrics['roc_auc']:.4f} | TPR@1e-3={val_metrics['tpr_at_far'].get('tpr@far=1e-03', 0)*100:.2f}%"
        )

        history.append(
            {
                "epoch": epoch + 1,
                "lr": cur_lr,
                "train": avg_train,
                "val": val_metrics,
            }
        )

        ckpt_payload = {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_acer": min(best_acer, float(val_metrics["acer"])),
            "val_metrics": val_metrics,
            "config": cfg.to_dict(),
        }
        torch.save(ckpt_payload, os.path.join(args.output_dir, "checkpoint_latest.pth"))

        if float(val_metrics["acer"]) <= best_acer:
            best_acer = float(val_metrics["acer"])
            torch.save(ckpt_payload, os.path.join(args.output_dir, "checkpoint_best.pth"))
            print(
                f"  -> Saved new best checkpoint (ACER={best_acer*100:.2f}%, thr={val_metrics['threshold']:.4f})"
            )

    with open(os.path.join(args.output_dir, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"\nTraining complete. Best Val ACER: {best_acer*100:.2f}%")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cloud GPU trainer for IR-MiniFASNet-CDC (CASIA-SURF CeFA)"
    )
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config")
    parser.add_argument("--data-root", type=str, default=None)
    parser.add_argument("--val-root", type=str, default=None)
    parser.add_argument("--train-protocol", type=str, default=None)
    parser.add_argument("--val-protocol", type=str, default=None)
    parser.add_argument("--label-mode", type=str, default=None, choices=["cefa", "repo"])
    parser.add_argument("--output-dir", type=str, default="./output/ir_cefa")
    parser.add_argument("--input-size", type=int, default=None)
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
        "--decision-threshold",
        type=float,
        default=None,
        help="固定判决阈值，应在独立开发集上校准",
    )
    parser.add_argument("--p-cutout", type=float, default=None)
    parser.add_argument("--p-partial", type=float, default=None)
    parser.add_argument("--p-replay-glare", type=float, default=None)
    parser.add_argument("--p-curved-shade", type=float, default=None)
    parser.add_argument("--p-print-artifacts", type=float, default=None)
    parser.add_argument("--p-mask3d-artifacts", type=float, default=None)
    parser.add_argument("--p-ir-illum", type=float, default=None)
    parser.add_argument("--balanced-sampler", action="store_true")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
