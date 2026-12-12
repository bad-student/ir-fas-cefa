# IR-FAS-CeFA：面向边缘部署的轻量化单模态红外活体检测

一个围绕 **CASIA-SURF CeFA** 数据集构建的独立项目：在云端训练、可在边缘端部署的单模态**近红外（IR）**人脸活体检测方案。

## 核心特性

- **边缘优先架构（`IRMiniFASNetCDC`）**：
  - 单通道 IR 输入（`1×128×128`），省去 3 通道 RGB 的额外开销。
  - **Rep-CDC（CVPR 2020 CDCN）**：训练阶段使用光照不变的中心差分梯度卷积，导出 ONNX 前代数折叠为标准 `nn.Conv2d`（**零额外 FLOPs**）。
  - **仅训练期使用的双重辅助监督**：
    - `FTGenerator`（ECCV 2018）：对 16×16 二维 FFT 频谱做监督，捕捉屏幕与打印伪影。
    - `PixBiSHead`（CVPR 2019 DeepPixBiS）：输出 16×16 逐像素真/伪掩码监督，针对挖孔面具与半脸攻击。
  - **边缘端占用**：部署参数量约 0.47M，MACs 约 101.8M，ONNX INT8 < 1 MB（约 700 KB）。
- **面向 6 类物理攻击的防护**：
  1. 电子屏幕回放（手机 / iPad / 显示器眩光与低红外反射率）
  2. 平面打印纸（A4 / 照片纸 / 铜版纸）
  3. 弯曲 / 折叠纸面具
  4. 眼部 / 嘴部挖孔面具（露出真实皮肤）
  5. 半脸拼接与局部遮挡（照片遮住半张脸、墨镜 / 口罩遮挡）
  6. 低成本 3D 塑料 / 石膏 / 树脂面具
- **ISO/IEC 30107-3 评测**：APCER（分攻击类型与最大值）、BPCER、ACER、HTER、EER、ROC-AUC、PR-AUC，以及 `TPR @ FAR = 1e-2 / 1e-3 / 1e-4`。

## 项目结构

```text
ir-fas-cefa/
├── configs/cefa_ir_default.json     # 默认训练与数据合成配置
├── docs/DESIGN.md                   # 架构设计、攻击防护与论文参考
├── scripts/
│   ├── train_cloud.py               # 云端 GPU 训练（AMP、AdamW、Cosine）
│   ├── export_onnx_int8.py          # Rep-CDC 折叠 + ONNX 导出 + 动态/静态 INT8
│   └── evaluate.py                  # ISO/IEC 30107-3 与 6 类攻击压力评测
├── src/ir_fas/
│   ├── config.py                    # Dataclass 配置管理
│   ├── model.py                     # RepCDC2d、IRMiniFASNetCDC、FTGenerator、PixBiSHead
│   ├── dataset.py                   # CASIA-SURF CeFA 解析与 6 类攻击物理合成
│   ├── losses.py                    # Focal-CE + PixBiS BCE + FFT MSE 多任务损失
│   ├── metrics.py                   # APCER、BPCER、ACER、EER、TPR@FAR
│   └── inference.py                 # 轻量级边缘 ONNX 推理器
├── tests/test_ir_fas.py             # 单元测试与 ONNX 端到端测试
├── pyproject.toml
└── requirements.txt
```

## 快速开始

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

### 1. 运行单元测试与合成数据冒烟测试

```bash
python -m unittest discover -s tests -v
python scripts/train_cloud.py --dry-run --epochs 2 --batch-size 16 --output-dir ./output/dry_run
```

### 2. 云端 GPU 训练（CASIA-SURF CeFA）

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

### 3. 导出与 INT8 量化（边缘部署）

```bash
python scripts/export_onnx_int8.py \
  --checkpoint ./output/ir_cefa_4_1/checkpoint_best.pth \
  --output-onnx ./models/ir_cefa_fp32.onnx \
  --output-int8 ./models/ir_cefa_int8.onnx \
  --quant-mode static \
  --calib-dir /data/CASIA-SURF-CeFA/ir_calib
```

`--calib-dir` 建议自建一个小目录，从不同受试者中挑选约 200 张 IR 人脸（校准只收 IR 模态，会自动排除 `profile/rgb/depth` 及隐藏文件）；不建议直接指向完整的 CeFA 数据集根目录（全目录含百万级文件扫描很慢，且排序前 200 张仅集中在最前 3 个视频片段中）。

### 4. FP32 与 INT8 对比评测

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

### 5. 单图边缘推理

```bash
python -m ir_fas.inference \
  --onnx ./models/ir_cefa_int8.onnx \
  --image /path/to/ir_face.png \
  --threshold 0.5
```
