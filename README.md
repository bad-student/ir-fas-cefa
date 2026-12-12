# IR-FAS-CeFA: Edge-Lightweight Single-Modal IR Face Anti-Spoofing

A standalone, cloud-trained, edge-deployable single-modal **Near-Infrared (IR)** face anti-spoofing project built around **CASIA-SURF CeFA**.

## Key Features

- **Edge-First Architecture (`IRMiniFASNetCDC`)**:
  - Single-channel IR input (`1×128×128`), eliminating 3-channel RGB overhead.
  - **Rep-CDC (CVPR 2020 CDCN)**: Illumination-invariant central difference gradient layers during training, algebraically folded into standard `nn.Conv2d` before ONNX export (**zero extra FLOPs**).
  - **Dual Training-Only Supervision**:
    - `FTGenerator` (ECCV 2018): 16×16 2D-FFT spectrum supervision for screen & print artifacts.
    - `PixBiSHead` (CVPR 2019 DeepPixBiS): 16×16 pixel-wise real/spoof mask supervision for cutout masks & half-face attacks.
  - **Edge Footprint**: ~0.47M deploy params, ~101.8M MACs, ONNX INT8 < 1 MB (~700 KB).
- **6 Physical Attack Defenses**:
  1. Electronic screen replay (mobile/iPad/monitor glare & low IR reflectance)
  2. Flat printed paper (A4 / photo / coated paper)
  3. Curved / folded paper masks
  4. Eye/mouth cutout masks exposing real skin
  5. Half-face splice & partial occlusion (photo covering half-face, sunglasses/mask cover)
  6. Low-cost 3D plastic / plaster / resin masks
- **ISO/IEC 30107-3 Evaluation**: APCER (per-attack & max), BPCER, ACER, HTER, EER, ROC-AUC, PR-AUC, and `TPR @ FAR = 1e-2 / 1e-3 / 1e-4`.

## Project Structure

```text
ir-fas-cefa/
├── configs/cefa_ir_default.json     # Default training & synthesis configuration
├── docs/DESIGN.md                   # Architecture, attack defenses & paper references
├── scripts/
│   ├── train_cloud.py               # Cloud GPU training (AMP, AdamW, Cosine)
│   ├── export_onnx_int8.py          # Rep-CDC fold + ONNX export + Dynamic/Static INT8
│   └── evaluate.py                  # ISO/IEC 30107-3 & 6-attack stress evaluation
├── src/ir_fas/
│   ├── config.py                    # Dataclass config management
│   ├── model.py                     # RepCDC2d, IRMiniFASNetCDC, FTGenerator, PixBiSHead
│   ├── dataset.py                   # CASIA-SURF CeFA parser & 6-attack physics synthesis
│   ├── losses.py                    # Focal-CE + PixBiS BCE + FFT MSE multi-task loss
│   ├── metrics.py                   # APCER, BPCER, ACER, EER, TPR@FAR
│   └── inference.py                 # Lightweight edge ONNX predictor
├── tests/test_ir_fas.py             # Unit & ONNX end-to-end tests
├── pyproject.toml
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

### 1. Run Unit Tests & Synthetic Smoke Test

```bash
python -m unittest discover -s tests -v
python scripts/train_cloud.py --dry-run --epochs 2 --batch-size 16 --output-dir ./output/dry_run
```

### 2. Cloud GPU Training (CASIA-SURF CeFA)

```bash
python scripts/train_cloud.py \
  --config configs/cefa_ir_default.json \
  --data-root /data/CASIA-SURF-CeFA \
  --train-protocol /data/CASIA-SURF-CeFA/phase1/4@1_train.txt \
  --val-protocol /data/CASIA-SURF-CeFA/phase2/4@1_dev_ref.txt \
  --output-dir ./output/ir_cefa_4_1 \
  --amp --balanced-sampler
```

`--data-root` 可传数据集总目录（按 `train/dev/test` 前缀自动定位 `phase1/phase2`），也可直接传 `phase1`（同时包含 `train/` 与 `dev/`）；不要对 `4@N_dev_ref.txt` 传 `phase2`（`dev/` 图片实际位于 `phase1/dev/`，`phase2/` 仅含 `test/`）。另外 `4@N_dev_ref.txt` 为视频片段级协议，当前验证与评测默认取每个 `dev/<id>/ir/` 目录下的首帧。

### 3. Export & INT8 Quantize for Edge Deployment

```bash
python scripts/export_onnx_int8.py \
  --checkpoint ./output/ir_cefa_4_1/checkpoint_best.pth \
  --output-onnx ./models/ir_cefa_fp32.onnx \
  --output-int8 ./models/ir_cefa_int8.onnx \
  --quant-mode static \
  --calib-dir /data/CASIA-SURF-CeFA/ir_calib
```

`--calib-dir` 建议自建一个小目录，从不同受试者中挑选 ~200 张 IR 人脸（校准只收 IR 模态，会自动排除 `profile/rgb/depth` 及隐藏文件）；不建议直接指向完整的 CeFA 数据集根目录（全目录含百万级文件扫描很慢，且排序前 200 张仅集中在最前 3 个视频片段中）。

### 4. Evaluate FP32 vs INT8

```bash
python scripts/evaluate.py \
  --data-root /data/CASIA-SURF-CeFA \
  --test-protocol /data/CASIA-SURF-CeFA/phase2/4@1_dev_ref.txt \
  --checkpoint ./output/ir_cefa_4_1/checkpoint_best.pth \
  --onnx-fp32 ./models/ir_cefa_fp32.onnx \
  --onnx-int8 ./models/ir_cefa_int8.onnx \
  --stress-eval-6attacks \
  --output-json ./output/ir_cefa_4_1/eval_report.json
```

`4@N_test_res.txt` 是官方无标签提交模板，无法在本地计算指标；本地评测使用带标签的 `4@N_dev_ref.txt`。

### 5. Single-Image Edge Inference

```bash
python -m ir_fas.inference \
  --onnx ./models/ir_cefa_int8.onnx \
  --image /path/to/ir_face.png \
  --threshold 0.5
```
