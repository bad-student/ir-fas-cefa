"""Multi-task losses for IR-MiniFASNet-CDC training."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalCrossEntropyLoss(nn.Module):
    """Cross-entropy with optional focal modulation OR label smoothing (mutually exclusive).

    Note:
        Combining focal weighting `(1 - pt)^gamma` with `label_smoothing > 0`
        breaks label smoothing: as `pt -> 1`, the focal weight drives the entire
        loss to 0 and pushes logits toward infinity. Therefore `gamma > 0` and
        `label_smoothing > 0` are disallowed simultaneously.
    """

    def __init__(
        self,
        gamma: float = 0.0,
        label_smoothing: float = 0.05,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        if gamma > 0.0 and label_smoothing > 0.0:
            raise ValueError(
                f"focal_gamma ({gamma}) and label_smoothing ({label_smoothing}) "
                "cannot both be > 0: focal modulation suppresses label smoothing "
                "and causes logit saturation. Set one of them to 0.0."
            )
        self.gamma = gamma
        self.label_smoothing = label_smoothing
        if class_weights is not None:
            self.register_buffer("class_weights", class_weights.float())
        else:
            self.class_weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce = F.cross_entropy(
            logits,
            targets,
            weight=self.class_weights,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        if self.gamma <= 0.0:
            return ce.mean()
        probs = F.softmax(logits, dim=1)
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
        focal_weight = (1.0 - pt) ** self.gamma
        return (focal_weight * ce).mean()


class IRMultiTaskLoss(nn.Module):
    """Joint classification + 16x16 pixel mask + 16x16 Fourier spectrum loss."""

    def __init__(
        self,
        lambda_cls: float = 1.0,
        lambda_pix: float = 0.5,
        lambda_ft: float = 0.3,
        focal_gamma: float = 0.0,
        label_smoothing: float = 0.05,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()
        self.lambda_cls = lambda_cls
        self.lambda_pix = lambda_pix
        self.lambda_ft = lambda_ft
        self.cls_loss_fn = FocalCrossEntropyLoss(
            gamma=focal_gamma,
            label_smoothing=label_smoothing,
            class_weights=class_weights,
        )
        self.pix_loss_fn = nn.BCEWithLogitsLoss()
        self.ft_loss_fn = nn.MSELoss()

    def forward(
        self,
        cls_logits: torch.Tensor,
        labels: torch.Tensor,
        ft_pred: Optional[torch.Tensor] = None,
        ft_target: Optional[torch.Tensor] = None,
        pix_logits: Optional[torch.Tensor] = None,
        pix_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        loss_cls = self.cls_loss_fn(cls_logits, labels)
        total = self.lambda_cls * loss_cls

        loss_pix_val = 0.0
        if pix_logits is not None and pix_mask is not None and self.lambda_pix > 0.0:
            if pix_logits.shape[-2:] != pix_mask.shape[-2:]:
                pix_mask = F.interpolate(
                    pix_mask, size=pix_logits.shape[-2:], mode="nearest"
                )
            loss_pix = self.pix_loss_fn(pix_logits, pix_mask)
            total = total + self.lambda_pix * loss_pix
            loss_pix_val = float(loss_pix.detach().item())

        loss_ft_val = 0.0
        if ft_pred is not None and ft_target is not None and self.lambda_ft > 0.0:
            if ft_pred.shape[-2:] != ft_target.shape[-2:]:
                ft_target = F.interpolate(
                    ft_target,
                    size=ft_pred.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            loss_ft = self.ft_loss_fn(ft_pred, ft_target)
            total = total + self.lambda_ft * loss_ft
            loss_ft_val = float(loss_ft.detach().item())

        stats = {
            "loss_total": float(total.detach().item()),
            "loss_cls": float(loss_cls.detach().item()),
            "loss_pix": loss_pix_val,
            "loss_ft": loss_ft_val,
        }
        return total, stats
