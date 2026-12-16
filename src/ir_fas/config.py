"""Configuration management for IR-MiniFASNet-CDC training, evaluation, and export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Dict, Tuple


def get_kernel_size(height: int, width: int) -> Tuple[int, int]:
    """Compute Stage-3 global depthwise pooling kernel size for arbitrary input resolution."""
    return ((height + 15) // 16, (width + 15) // 16)


@dataclass
class IRFASConfig:
    """Hyperparameters and configuration for IR-MiniFASNet-CDC."""

    arch: str = "ir_minifas_cdc"
    input_size: int = 128
    num_channels: int = 1
    num_classes: int = 2
    embedding_size: int = 128
    width_mult: float = 1.0
    cdc_theta: float = 0.7
    dropout: float = 0.75

    # Cloud GPU Training settings
    epochs: int = 20
    warmup_epochs: int = 3
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 5e-4
    lambda_cls: float = 1.0
    lambda_pix: float = 0.5
    lambda_ft: float = 0.0
    focal_gamma: float = 0.0
    label_smoothing: float = 0.05
    ema_decay: float = 0.0

    # 温度缩放校准与固定判决阈值：应在独立开发集上拟合，导出时折叠进 logits 权重
    temperature: float = 1.0
    decision_threshold: float = 0.5
    # 部署期 PixBiS 空间分支融合权重（0.0=仅主分类头并剪除 PixBiS；>0 保留 PixBiS 做融合）
    pix_fusion_alpha: float = 0.0
    # 前景安全 CLAHE 对比度增强（训练与推理需保持一致，导出时写入 ONNX 元数据）
    use_clahe: bool = False

    # Physics-inspired IR augmentation probabilities
    p_occlusion: float = 0.15
    p_replay_glare: float = 0.30
    p_curved_shade: float = 0.25
    p_print_artifacts: float = 0.60
    p_mask3d_artifacts: float = 0.60
    p_ir_illum: float = 0.70
    p_eye_cutout: float = 0.0
    p_real_glare_blur: float = 0.0
    p_geom_aug: float = 0.0

    # Dataset settings ("cefa": 1=Real,0=Spoof -> mapped to 0=Real,1=Spoof)
    label_mode: str = "cefa"
    seed: int = 42

    @property
    def mask_size(self) -> int:
        return self.input_size // 8

    @property
    def conv6_kernel(self) -> Tuple[int, int]:
        return get_kernel_size(self.input_size, self.input_size)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "IRFASConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        valid_keys = {k for k in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)
