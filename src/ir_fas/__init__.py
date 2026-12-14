"""ir_fas: Standalone Single-Modal IR Face Anti-Spoofing library for CASIA-SURF CeFA.

包初始化本身不引入第三方依赖：具体符号在首次访问时才导入对应子模块，
因此端侧可以只使用 ``ir_fas.inference`` 而不加载 torch 等训练依赖。
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List

from ir_fas.config import IRFASConfig, get_kernel_size

__version__ = "0.1.0"

_LAZY_ATTRS: Dict[str, str] = {
    "ATTACK_CATEGORIES": "ir_fas.dataset",
    "SURF_ATTACK_DESC": "ir_fas.dataset",
    "UNKNOWN_ATTACK": "ir_fas.dataset",
    "CeFASample": "ir_fas.dataset",
    "load_cefa_protocol": "ir_fas.dataset",
    "load_casia_surf_protocol": "ir_fas.dataset",
    "read_ir_grayscale": "ir_fas.dataset",
    "generate_ir_ft": "ir_fas.dataset",
    "IRSpoofAugmentor": "ir_fas.dataset",
    "CASIACeFAIRDataset": "ir_fas.dataset",
    "SyntheticIRCeFADataset": "ir_fas.dataset",
    "preprocess_ir_face": "ir_fas.inference",
    "IRLivenessONNXPredictor": "ir_fas.inference",
    "RepCDC2d": "ir_fas.model",
    "FTGenerator": "ir_fas.model",
    "PixBiSHead": "ir_fas.model",
    "IRMiniFASNetCDC": "ir_fas.model",
    "build_ir_minifas_cdc": "ir_fas.model",
    "summarize_edge_budget": "ir_fas.model",
    "FocalCrossEntropyLoss": "ir_fas.losses",
    "IRMultiTaskLoss": "ir_fas.losses",
    "find_eer_threshold": "ir_fas.metrics",
    "compute_per_attack_apcer": "ir_fas.metrics",
    "compute_tpr_at_fars": "ir_fas.metrics",
    "compute_apcer_at_bpcers": "ir_fas.metrics",
    "compute_iso_metrics": "ir_fas.metrics",
    "fit_temperature_scaling": "ir_fas.metrics",
}

__all__ = [
    "IRFASConfig",
    "get_kernel_size",
    *sorted(_LAZY_ATTRS),
]


def __getattr__(name: str) -> Any:
    module_name = _LAZY_ATTRS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> List[str]:
    return sorted(set(list(globals()) + list(_LAZY_ATTRS)))
