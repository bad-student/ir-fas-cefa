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
  --train-protocol /data/CASIA-SURF-CeFA/protocol/4@1_train.txt \
  --val-protocol /data/CASIA-SURF-CeFA/protocol/4@1_dev_ref.txt \
  --output-dir ./output/ir_cefa_4_1 \
  --amp --balanced-sampler
```

### 3. Export & INT8 Quantize for Edge Deployment

```bash
python scripts/export_onnx_int8.py \
  --checkpoint ./output/ir_cefa_4_1/checkpoint_best.pth \
  --output-onnx ./models/ir_cefa_fp32.onnx \
  --output-int8 ./models/ir_cefa_int8.onnx \
  --quant-mode static \
  --calib-dir /data/CASIA-SURF-CeFA/ir_calib
```

### 4. Evaluate FP32 vs INT8

```bash
python scripts/evaluate.py \
  --data-root /data/CASIA-SURF-CeFA \
  --test-protocol /data/CASIA-SURF-CeFA/protocol/4@1_test_res.txt \
  --checkpoint ./output/ir_cefa_4_1/checkpoint_best.pth \
  --onnx-fp32 ./models/ir_cefa_fp32.onnx \
  --onnx-int8 ./models/ir_cefa_int8.onnx \
  --stress-eval-6attacks \
  --output-json ./output/ir_cefa_4_1/eval_report.json
```

### 5. Single-Image Edge Inference

```bash
python -m ir_fas.inference \
  --onnx ./models/ir_cefa_int8.onnx \
  --image /path/to/ir_face.png \
  --threshold 0.5
```
