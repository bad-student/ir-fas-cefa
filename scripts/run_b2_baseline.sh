#!/usr/bin/env bash
# 一键运行阶段 B 新基线：训练 (CeFA p2.1+p2.2) -> 静态量化校准集 -> 导出 FP32/INT8 ONNX -> 验证评测 (--mode val)
#
# 默认直接使用项目内 ./datasets/CASIA_CeFA 与 ./datasets/CASIA_SURF，无需手动 export。
# 如云端路径不同，可按需覆盖环境变量，例如：
#   CEFA_ROOT=/data/CASIA_CeFA SURF_ROOT=/data/CASIA_SURF bash scripts/run_b2_baseline.sh
#
# 云端后台防断连运行示例：
#   nohup bash scripts/run_b2_baseline.sh > ./output/b2_run.log 2>&1 &
#   tail -f ./output/b2_run.log

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_ROOT}"

if [[ -n "${PYTHON:-}" ]]; then
  PY="${PYTHON}"
elif command -v python >/dev/null 2>&1; then
  PY="python"
else
  PY="python3"
fi

CEFA_ROOT="${CEFA_ROOT:-./datasets/CASIA_CeFA}"
SURF_ROOT="${SURF_ROOT:-./datasets/CASIA_SURF}"
OUTPUT_DIR="${OUTPUT_DIR:-./output/b2_cefa_p2_baseline}"
MODEL_PREFIX="${MODEL_PREFIX:-./models/b2_cefa_p2}"
CALIB_DIR="${CALIB_DIR:-./output/ir_calib_200}"
NUM_WORKERS="${NUM_WORKERS:-8}"
EPOCHS="${EPOCHS:-50}"
BATCH_SIZE="${BATCH_SIZE:-256}"

TRAIN_PROTOCOLS="${CEFA_ROOT}/protocol/CASIA_CeFA@p2.1_image_train.txt,${CEFA_ROOT}/protocol/CASIA_CeFA@p2.2_image_train.txt"
VAL_PROTOCOLS="${CEFA_ROOT}/protocol/CASIA_CeFA@p2.1_video_dev.txt,${CEFA_ROOT}/protocol/CASIA_CeFA@p2.2_video_dev.txt"

echo "========================================================================"
echo "[B2 Baseline Pipeline]"
echo "  Project    : ${PROJECT_ROOT}"
echo "  Python     : ${PY}"
echo "  CeFA Root  : ${CEFA_ROOT}"
echo "  SURF Root  : ${SURF_ROOT}"
echo "  Output Dir : ${OUTPUT_DIR}"
echo "  Models     : ${MODEL_PREFIX}_{fp32,int8}.onnx"
echo "========================================================================"

for req in \
  "${CEFA_ROOT}/protocol/CASIA_CeFA@p2.1_image_train.txt" \
  "${CEFA_ROOT}/protocol/CASIA_CeFA@p2.2_image_train.txt" \
  "${CEFA_ROOT}/protocol/CASIA_CeFA@p2.1_video_dev.txt" \
  "${CEFA_ROOT}/protocol/CASIA_CeFA@p2.2_video_dev.txt" \
  "${SURF_ROOT}/protocol/CASIA_SURF@p1_video_train.txt"; do
  if [[ ! -f "${req}" ]]; then
    echo "[Error] 缺少必需的协议文件: ${req}" >&2
    exit 1
  fi
done

mkdir -p "${OUTPUT_DIR}" "$(dirname "${MODEL_PREFIX}")"

echo ""
echo "[Step 1/4] Training IR-MiniFASNet-CDC on CeFA p2.1+p2.2 (cross-val on SURF train)..."
"${PY}" scripts/train_cloud.py \
  --config configs/cefa_ir_default.json \
  --data-root "${CEFA_ROOT}" \
  --train-protocol "${TRAIN_PROTOCOLS}" \
  --val-protocol "${VAL_PROTOCOLS}" \
  --label-mode auto \
  --val-frames-per-video 5 \
  --cross-val-surf-root "${SURF_ROOT}" \
  --select-metric cross_composite \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH_SIZE}" \
  --num-workers "${NUM_WORKERS}" \
  --output-dir "${OUTPUT_DIR}" \
  --amp --balanced-sampler

echo ""
echo "[Step 2/4] Preparing 200-image IR calibration set for static INT8 quantization..."
"${PY}" - "${CEFA_ROOT}" "${CALIB_DIR}" <<'PYEOF'
import shutil
import sys
from pathlib import Path

sys.path.insert(0, "src")
from ir_fas.dataset import load_cefa_protocol

cefa_root, calib_dir = sys.argv[1], Path(sys.argv[2])
calib_dir.mkdir(parents=True, exist_ok=True)
existing = [p for p in calib_dir.iterdir() if p.is_file() and not p.name.startswith(".")]
if len(existing) >= 200:
    print(f"[Calib] Reusing existing {len(existing)} images in {calib_dir}")
else:
    samples = load_cefa_protocol(
        cefa_root,
        [
            f"{cefa_root}/protocol/CASIA_CeFA@p2.1_video_dev.txt",
            f"{cefa_root}/protocol/CASIA_CeFA@p2.2_video_dev.txt",
        ],
        cefa_label_mode="auto",
        frames_per_video=1,
    )
    step = max(1, len(samples) // 200)
    picked = samples[::step][:200]
    for i, s in enumerate(picked):
        shutil.copy(s.ir_path, calib_dir / f"{i:03d}_{Path(s.ir_path).name}")
    print(f"[Calib] Prepared {len(picked)} IR images in {calib_dir}")
PYEOF

echo ""
echo "[Step 3/4] Exporting FP32 & Static INT8 ONNX (folding Rep-CDC & calibrated temperature)..."
"${PY}" scripts/export_onnx_int8.py \
  --checkpoint "${OUTPUT_DIR}/checkpoint_best.pth" \
  --output-onnx "${MODEL_PREFIX}_fp32.onnx" \
  --output-int8 "${MODEL_PREFIX}_int8.onnx" \
  --quant-mode static \
  --calib-dir "${CALIB_DIR}"

echo ""
echo "[Step 4/4] Running rebuilt validation protocol (--mode val, held-out test untouched)..."
"${PY}" scripts/evaluate_protocol.py \
  --mode val \
  --cefa-root "${CEFA_ROOT}" \
  --surf-root "${SURF_ROOT}" \
  --onnx-fp32 "${MODEL_PREFIX}_fp32.onnx" \
  --onnx-int8 "${MODEL_PREFIX}_int8.onnx" \
  --output-json "${OUTPUT_DIR}/eval_val_report.json"

echo ""
echo "========================================================================"
echo "[DONE] B2 baseline pipeline completed successfully."
echo "  Best Checkpoint : ${OUTPUT_DIR}/checkpoint_best.pth"
echo "  Calibration     : ${OUTPUT_DIR}/calibration_summary.json"
echo "  Val Report      : ${OUTPUT_DIR}/eval_val_report.json"
echo "  ONNX FP32/INT8  : ${MODEL_PREFIX}_fp32.onnx / ${MODEL_PREFIX}_int8.onnx"
echo "========================================================================"
