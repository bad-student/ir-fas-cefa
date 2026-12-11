"""ir_fas: Standalone Single-Modal IR Face Anti-Spoofing library for CASIA-SURF CeFA."""

from ir_fas.config import IRFASConfig, get_kernel_size
from ir_fas.dataset import (
    ATTACK_CATEGORIES,
    CASIACeFAIRDataset,
    CeFASample,
    IRSpoofAugmentor,
    SyntheticIRCeFADataset,
    generate_ir_ft,
    load_cefa_protocol,
    read_ir_grayscale,
)
from ir_fas.inference import IRLivenessONNXPredictor, preprocess_ir_face
from ir_fas.losses import FocalCrossEntropyLoss, IRMultiTaskLoss
from ir_fas.metrics import (
    compute_iso_metrics,
    compute_per_attack_apcer,
    compute_tpr_at_fars,
    find_eer_threshold,
)
from ir_fas.model import (
    FTGenerator,
    IRMiniFASNetCDC,
    PixBiSHead,
    RepCDC2d,
    build_ir_minifas_cdc,
    summarize_edge_budget,
)

__version__ = "0.1.0"

__all__ = [
    "IRFASConfig",
    "get_kernel_size",
    "ATTACK_CATEGORIES",
    "CeFASample",
    "load_cefa_protocol",
    "read_ir_grayscale",
    "generate_ir_ft",
    "IRSpoofAugmentor",
    "CASIACeFAIRDataset",
    "SyntheticIRCeFADataset",
    "preprocess_ir_face",
    "IRLivenessONNXPredictor",
    "RepCDC2d",
    "FTGenerator",
    "PixBiSHead",
    "IRMiniFASNetCDC",
    "build_ir_minifas_cdc",
    "summarize_edge_budget",
    "FocalCrossEntropyLoss",
    "IRMultiTaskLoss",
    "find_eer_threshold",
    "compute_per_attack_apcer",
    "compute_tpr_at_fars",
    "compute_iso_metrics",
]
