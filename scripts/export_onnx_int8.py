"""Reparameterize Rep-CDC, prune training heads, export ONNX, and quantize to INT8.

Usage:
    python scripts/export_onnx_int8.py \
        --checkpoint ./output/ir_cefa_4_1/checkpoint_best.pth \
        --output-onnx ./models/ir_cefa_fp32.onnx \
        --output-int8 ./models/ir_cefa_int8.onnx \
        --quant-mode static --calib-dir /data/CASIA-SURF-CeFA/ir_calib
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ir_fas.dataset import (
    is_ir_modality_path,
    load_cefa_protocol,
    read_ir_grayscale,
)
from ir_fas.model import (
    IRFASNetV2,
    IRMiniFASNetCDC,
    build_ir_fas_model,
    summarize_edge_budget,
)
from ir_fas.preprocess import apply_foreground_clahe


def load_trained_model(
    checkpoint_path: str,
    input_size: int = 128,
    width_mult: float = 1.0,
    cdc_theta: float = 0.7,
    pix_fusion_alpha: Optional[float] = None,
) -> Tuple[Union[IRMiniFASNetCDC, IRFASNetV2], int, Dict[str, object]]:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    cfg = ckpt.get("config", ckpt.get("args", {}))
    arch = str(cfg.get("arch", "ir_minifas_cdc"))
    input_size = int(cfg.get("input_size", input_size))
    width_mult = float(cfg.get("width_mult", width_mult))
    cdc_theta = float(cfg.get("cdc_theta", cdc_theta))
    eff_alpha = (
        float(pix_fusion_alpha)
        if pix_fusion_alpha is not None
        else float(cfg.get("pix_fusion_alpha", 0.0))
    )

    model = build_ir_fas_model(
        arch=arch,
        input_size=input_size,
        num_channels=int(cfg.get("num_channels", 1)),
        num_classes=int(cfg.get("num_classes", 2)),
        embedding_size=int(cfg.get("embedding_size", 128)),
        cdc_theta=cdc_theta,
        width_mult=width_mult,
        include_aux_heads=True,
        pix_fusion_alpha=eff_alpha,
    )
    state_dict = ckpt.get("model_state_dict", ckpt)
    cleaned = {
        (k[len("module.") :] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }
    incompat = model.load_state_dict(cleaned, strict=False)
    missing_backbone = [
        k for k in incompat.missing_keys
        if not k.startswith(("ft_generator.", "pix_head."))
    ]
    if missing_backbone:
        print(f"[Warning] Missing backbone keys in checkpoint: {missing_backbone}")
    if incompat.unexpected_keys:
        print(f"[Warning] Unexpected keys in checkpoint: {incompat.unexpected_keys}")
    model.eval()
    return model, input_size, dict(cfg)


def verify_reparameterization_equivalence(
    train_model: IRMiniFASNetCDC,
    deploy_model: IRMiniFASNetCDC,
    input_size: int,
    temperature: float = 1.0,
    pix_fusion_alpha: Optional[float] = None,
) -> float:
    """Verify Rep-CDC (and optional temperature / PixBiS fusion) folding matches eval() logits."""
    train_model.eval()
    deploy_model.eval()
    prev_alpha = train_model.pix_fusion_alpha
    if pix_fusion_alpha is not None:
        train_model.pix_fusion_alpha = float(pix_fusion_alpha)
    channels = int(getattr(deploy_model, "num_channels", 1))
    x = torch.randn(4, channels, input_size, input_size)
    with torch.no_grad():
        y_train = train_model(x) / float(temperature)
        y_deploy = deploy_model(x)
    train_model.pix_fusion_alpha = prev_alpha
    max_diff = float((y_train - y_deploy).abs().max().item())
    assert max_diff < 1e-4, f"Rep-CDC folding mismatch too large: {max_diff}"
    return max_diff


def export_deploy_onnx(
    deploy_model: IRMiniFASNetCDC,
    output_path: str,
    input_size: int = 128,
    decision_threshold: Optional[float] = None,
    temperature: Optional[float] = None,
    pix_fusion_alpha: Optional[float] = None,
    use_clahe: Optional[bool] = None,
) -> str:
    import onnx

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    deploy_model.eval()
    channels = int(getattr(deploy_model, "num_channels", 1))
    dummy = torch.randn(1, channels, input_size, input_size)

    torch.onnx.export(
        deploy_model,
        dummy,
        output_path,
        input_names=["ir_input"],
        output_names=["logits"],
        export_params=True,
        opset_version=13,
        do_constant_folding=True,
        dynamic_axes={"ir_input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    model_onnx = onnx.load(output_path)
    try:
        import onnxsim

        simplified, ok = onnxsim.simplify(model_onnx)
        if ok:
            model_onnx = simplified
            onnx.save(model_onnx, output_path)
    except Exception as exc:
        if not isinstance(exc, ImportError):
            print(f"[Warning] onnxsim simplification skipped: {exc}")

    onnx.checker.check_model(model_onnx)
    _write_onnx_metadata(
        output_path,
        decision_threshold,
        temperature=temperature,
        pix_fusion_alpha=pix_fusion_alpha,
        use_clahe=use_clahe,
    )
    return output_path


def _write_onnx_metadata(
    onnx_path: str,
    decision_threshold: Optional[float],
    temperature: Optional[float] = None,
    pix_fusion_alpha: Optional[float] = None,
    use_clahe: Optional[bool] = None,
) -> None:
    """把判决阈值、校准温度、PixBiS 融合权重与预处理开关写入 ONNX 元数据。"""
    props: Dict[str, str] = {}
    if decision_threshold is not None:
        props["decision_threshold"] = f"{float(decision_threshold):.6f}"
    if temperature is not None:
        props["temperature"] = f"{float(temperature):.6f}"
    if pix_fusion_alpha is not None:
        props["pix_fusion_alpha"] = f"{float(pix_fusion_alpha):.6f}"
    if use_clahe is not None:
        props["use_clahe"] = "1" if use_clahe else "0"
    if not props:
        return
    import onnx

    model = onnx.load(onnx_path)
    onnx.helper.set_model_props(model, props)
    onnx.save(model, onnx_path)


def _preprocess_calib_image(
    img_path: str, input_size: int, use_clahe: bool = False
) -> np.ndarray:
    import cv2

    img = read_ir_grayscale(img_path)
    img = cv2.resize(img, (input_size, input_size), interpolation=cv2.INTER_AREA)
    if use_clahe:
        img = apply_foreground_clahe(img, clip_limit=2.0, tile_grid_size=(8, 8))
    return ((img.astype(np.float32) / 255.0 - 0.5) / 0.5)[None, None, :, :]


def _collect_stratified_protocol_arrays(
    calib_protocol: str,
    datasets_root: str,
    input_size: int,
    max_samples: int = 400,
    use_clahe: bool = False,
    seed: int = 42,
) -> List[np.ndarray]:
    """Stratified calibration sampling across domains (CeFA/SURF) and attack types.

    Prioritizes distinct videos so calibration activations cover all cameras & attack styles
    rather than collapsing onto a handful of consecutive frames.
    """
    import random
    from collections import defaultdict

    samples = load_cefa_protocol(
        root_dir=datasets_root,
        protocol_file=calib_protocol,
        cefa_label_mode="repo",
    )
    if not samples:
        raise ValueError(f"校准协议未加载到有效 IR 样本: {calib_protocol}")

    rng = random.Random(seed)
    buckets: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    seen_vid: Dict[Tuple[str, str], Dict[str, List[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for s in samples:
        dom = "surf" if "CASIA_SURF" in s.ir_path.replace("\\", "/") else "cefa"
        key = (dom, s.attack_type)
        vid = str(Path(s.ir_path).parent)
        seen_vid[key][vid].append(s.ir_path)

    for key, vid_map in seen_vid.items():
        vids = sorted(vid_map.keys())
        rng.shuffle(vids)
        # Round-robin across videos so each video contributes 1 frame before any repeats
        max_len = max(len(v) for v in vid_map.values())
        for round_i in range(max_len):
            for v in vids:
                frames = vid_map[v]
                if round_i < len(frames):
                    buckets[key].append(frames[round_i])

    keys = sorted(buckets.keys())
    per_bucket = max(1, max_samples // max(1, len(keys)))
    selected: List[str] = []
    leftovers: List[str] = []
    for k in keys:
        paths = buckets[k]
        selected.extend(paths[:per_bucket])
        leftovers.extend(paths[per_bucket:])

    if len(selected) < max_samples and leftovers:
        rng.shuffle(leftovers)
        selected.extend(leftovers[: max_samples - len(selected)])
    selected = selected[:max_samples]

    print(
        f"[Calibration] Stratified {len(selected)} IR images across {len(keys)} "
        f"(domain, attack) buckets: {[f'{d}:{a}' for d, a in keys]}"
    )
    return [
        _preprocess_calib_image(p, input_size=input_size, use_clahe=use_clahe)
        for p in selected
    ]


def _collect_calibration_arrays(
    calib_dir: Optional[str],
    input_size: int,
    max_samples: int = 200,
    use_clahe: bool = False,
    calib_protocol: Optional[str] = None,
    calib_datasets_root: str = "./datasets",
) -> List[np.ndarray]:
    if calib_protocol:
        return _collect_stratified_protocol_arrays(
            calib_protocol=calib_protocol,
            datasets_root=calib_datasets_root,
            input_size=input_size,
            max_samples=max_samples,
            use_clahe=use_clahe,
        )

    arrays: List[np.ndarray] = []
    if calib_dir and os.path.isdir(calib_dir):
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        # 只收 IR 模态图片：跳过隐藏文件（如 macOS ._ 副本）并排除 profile/rgb/depth
        paths = [
            p
            for p in sorted(Path(calib_dir).rglob("*"))
            if p.is_file()
            and not p.name.startswith(".")
            and p.suffix.lower() in exts
            and is_ir_modality_path(str(p))
        ]
        # 均匀跨目录步进采样，避免 sorted()[:max_samples] 全部落入前 1~2 个视频
        if len(paths) > max_samples:
            indices = np.linspace(0, len(paths) - 1, num=max_samples, dtype=int)
            paths = [paths[i] for i in indices]
        for p in paths:
            arrays.append(
                _preprocess_calib_image(
                    str(p), input_size=input_size, use_clahe=use_clahe
                )
            )
    if not arrays:
        raise ValueError(
            "静态量化需要真实 IR 校准图片：请提供 --calib-protocol 或有效的 --calib-dir"
            "（目录内需含 IR 模态的 jpg/png/bmp，profile/rgb/depth 会被排除）"
        )
    return arrays


def quantize_onnx_int8(
    fp32_onnx_path: str,
    int8_onnx_path: str,
    input_size: int = 128,
    quant_mode: str = "dynamic",
    calib_dir: Optional[str] = None,
    decision_threshold: Optional[float] = None,
    temperature: Optional[float] = None,
    pix_fusion_alpha: Optional[float] = None,
    use_clahe: Optional[bool] = None,
    calib_protocol: Optional[str] = None,
    calib_datasets_root: str = "./datasets",
    calib_samples: int = 400,
    calib_method: str = "entropy",
) -> str:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    method_map = {
        "minmax": CalibrationMethod.MinMax,
        "entropy": CalibrationMethod.Entropy,
        "percentile": CalibrationMethod.Percentile,
        "distribution": CalibrationMethod.Distribution,
    }
    if calib_method not in method_map:
        raise ValueError(
            f"Unsupported calib_method={calib_method!r}, expected one of {list(method_map)}"
        )

    os.makedirs(os.path.dirname(os.path.abspath(int8_onnx_path)), exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp_dir:
        source_onnx = fp32_onnx_path
        try:
            from onnxruntime.quantization.shape_inference import quant_pre_process

            prep_path = os.path.join(tmp_dir, "preprocessed.onnx")
            quant_pre_process(fp32_onnx_path, prep_path)
            if os.path.isfile(prep_path):
                source_onnx = prep_path
        except Exception as exc:
            print(f"[Warning] ONNX quant_pre_process skipped: {exc}")

        if quant_mode == "static":
            calib_arrays = _collect_calibration_arrays(
                calib_dir,
                input_size,
                max_samples=calib_samples,
                use_clahe=bool(use_clahe),
                calib_protocol=calib_protocol,
                calib_datasets_root=calib_datasets_root,
            )

            class IRCalibReader(CalibrationDataReader):
                def __init__(self, data: List[np.ndarray]):
                    self._iter = iter([{"ir_input": arr} for arr in data])

                def get_next(self):
                    return next(self._iter, None)

            extra_opts = {}
            if calib_method == "percentile":
                extra_opts["CalibPercentile"] = 99.95

            quantize_static(
                model_input=source_onnx,
                model_output=int8_onnx_path,
                calibration_data_reader=IRCalibReader(calib_arrays),
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                calibrate_method=method_map[calib_method],
                extra_options=extra_opts if extra_opts else None,
            )
        else:
            quantize_dynamic(
                model_input=source_onnx,
                model_output=int8_onnx_path,
                weight_type=QuantType.QUInt8,
            )
    _write_onnx_metadata(
        int8_onnx_path,
        decision_threshold,
        temperature=temperature,
        pix_fusion_alpha=pix_fusion_alpha,
        use_clahe=use_clahe,
    )
    return int8_onnx_path


def benchmark_onnx(onnx_path: str, input_size: int = 128, runs: int = 100) -> float:
    import onnxruntime as ort

    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    input_shape = sess.get_inputs()[0].shape
    channels = (
        input_shape[1]
        if len(input_shape) > 1 and isinstance(input_shape[1], int)
        else 1
    )
    x = np.random.randn(1, channels, input_size, input_size).astype(np.float32)
    for _ in range(10):
        sess.run(None, {input_name: x})

    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {input_name: x})
    return (time.perf_counter() - t0) * 1000.0 / runs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export & Quantize IR-MiniFASNet-CDC to ONNX INT8"
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output-onnx", type=str, default="./models/ir_cefa_fp32.onnx")
    parser.add_argument("--output-int8", type=str, default="./models/ir_cefa_int8.onnx")
    parser.add_argument("--input-size", type=int, default=128)
    parser.add_argument(
        "--quant-mode", type=str, default="dynamic", choices=["dynamic", "static"]
    )
    parser.add_argument("--calib-dir", type=str, default=None)
    parser.add_argument(
        "--calib-protocol",
        type=str,
        default=None,
        help="静态量化分层校准协议文件（如 stage_a_train.txt），按域与攻击类型均衡抽样",
    )
    parser.add_argument("--calib-datasets-root", type=str, default="./datasets")
    parser.add_argument("--calib-samples", type=int, default=400)
    parser.add_argument(
        "--calib-method",
        type=str,
        default="entropy",
        choices=["minmax", "entropy", "percentile", "distribution"],
        help="静态量化激活范围校准算法（默认 entropy，对 PReLU/Rep-CDC 离群值更稳健）",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="温度缩放系数 T（缺省读取 checkpoint config['temperature']，默认 1.0）；折叠进 logits 权重零额外开销",
    )
    parser.add_argument(
        "--pix-fusion-alpha",
        type=float,
        default=None,
        help="部署期 PixBiS 融合权重 [0, 1]（缺省读取 checkpoint 配置，默认 0.0=剪除 PixBiS）",
    )
    args = parser.parse_args()

    train_model, input_size, ckpt_cfg = load_trained_model(
        args.checkpoint,
        input_size=args.input_size,
        pix_fusion_alpha=args.pix_fusion_alpha,
    )
    temperature = (
        float(args.temperature)
        if args.temperature is not None
        else float(ckpt_cfg.get("temperature", 1.0))
    )
    pix_alpha = (
        float(args.pix_fusion_alpha)
        if args.pix_fusion_alpha is not None
        else float(ckpt_cfg.get("pix_fusion_alpha", 0.0))
    )
    deploy_model = train_model.get_deploy_model(
        temperature=temperature, pix_fusion_alpha=pix_alpha
    )
    decision_threshold = float(ckpt_cfg.get("decision_threshold", 0.5))
    use_clahe = bool(ckpt_cfg.get("use_clahe", False))

    max_diff = verify_reparameterization_equivalence(
        train_model,
        deploy_model,
        input_size,
        temperature=temperature,
        pix_fusion_alpha=pix_alpha,
    )
    budget = summarize_edge_budget(deploy_model, input_size)
    print(
        f"[OK] Rep-CDC & Temperature (T={temperature:.4f}, pix_alpha={pix_alpha:.2f}) folded cleanly "
        f"(max logit diff={max_diff:.2e})"
    )
    print(
        f"[Edge Budget] Params: {budget['params_M']:.2f}M | MACs: {budget['macs_M']:.2f}M"
    )
    print(
        f"[Metadata] decision_threshold={decision_threshold:.4f}, use_clahe={use_clahe} 将写入 ONNX 元数据"
    )

    export_deploy_onnx(
        deploy_model,
        args.output_onnx,
        input_size,
        decision_threshold=decision_threshold,
        temperature=temperature,
        pix_fusion_alpha=pix_alpha,
        use_clahe=use_clahe,
    )
    fp32_kb = os.path.getsize(args.output_onnx) / 1024.0
    print(f"[OK] FP32 ONNX exported: {args.output_onnx} ({fp32_kb:.1f} KB)")

    quantize_onnx_int8(
        args.output_onnx,
        args.output_int8,
        input_size=input_size,
        quant_mode=args.quant_mode,
        calib_dir=args.calib_dir,
        decision_threshold=decision_threshold,
        temperature=temperature,
        pix_fusion_alpha=pix_alpha,
        use_clahe=use_clahe,
        calib_protocol=args.calib_protocol,
        calib_datasets_root=args.calib_datasets_root,
        calib_samples=args.calib_samples,
        calib_method=args.calib_method,
    )
    int8_kb = os.path.getsize(args.output_int8) / 1024.0
    print(
        f"[OK] INT8 ONNX quantized ({args.quant_mode}): {args.output_int8} ({int8_kb:.1f} KB)"
    )

    fp32_ms = benchmark_onnx(args.output_onnx, input_size)
    int8_ms = benchmark_onnx(args.output_int8, input_size)
    print(f"[CPU Latency] FP32: {fp32_ms:.2f} ms/img | INT8: {int8_ms:.2f} ms/img")


if __name__ == "__main__":
    main()
