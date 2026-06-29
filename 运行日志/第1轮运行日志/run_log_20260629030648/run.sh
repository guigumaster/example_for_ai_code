#!/bin/bash
# ============================================================
# MNIST Digit Recognizer - CNN + GPU 训练与评估脚本
#
# 功能:
#   1. 检查项目根目录和依赖
#   2. 训练 CNN 模型 (PyTorch + CUDA GPU)
#   3. 验证评估
#   4. 保存模型
#
# 预期结果:
#   - 验证准确率: 99.2% ~ 99.5%
#   - 训练时间: < 20 秒 (GPU)
# ============================================================

set -e  # 遇到错误立即退出

# ---------- 项目根目录 (绝对路径) ----------
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/679a8511-07c0-4b05-8975-cf06f3e222c8/example_for_ai_code/code/1fc76aec-5791-4039-b7cf-410b2a740dc0/example_for_ai_code"

echo "============================================================"
echo " MNIST Digit Recognizer - CNN + GPU"
echo "============================================================"
echo "Project Root: ${PROJECT_ROOT}"
echo "Date:         $(date)"
echo "Host:         $(hostname)"
echo ""

# ---------- 1. 环境检查 ----------
echo "---------- [Step 1/5] 环境检查 ----------"

# 检查 Python
PYTHON=$(command -v python3 || command -v python)
if [ -z "${PYTHON}" ]; then
    echo "ERROR: Python not found!"
    exit 1
fi
echo "Python: ${PYTHON} ($(${PYTHON} --version 2>&1))"

# 检查 CUDA 可用性
echo "Checking CUDA availability..."
${PYTHON} -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available:  {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version:    {torch.version.cuda}')
    print(f'GPU count:       {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
"
echo ""

# ---------- 2. 安装依赖 ----------
echo "---------- [Step 2/5] 安装依赖 ----------"
cd "${PROJECT_ROOT}"
${PYTHON} -m pip install --quiet -r requirements.txt
echo "Dependencies installed."
echo ""

# ---------- 3. 数据准备 ----------
echo "---------- [Step 3/5] 数据检查 ----------"
TRAIN_DATA="${PROJECT_ROOT}/data/train.csv"
VAL_DATA="${PROJECT_ROOT}/data/val.csv"

if [ ! -f "${TRAIN_DATA}" ]; then
    echo "ERROR: Training data not found at ${TRAIN_DATA}"
    exit 1
fi
if [ ! -f "${VAL_DATA}" ]; then
    echo "ERROR: Validation data not found at ${VAL_DATA}"
    exit 1
fi

TRAIN_LINES=$(wc -l < "${TRAIN_DATA}")
VAL_LINES=$(wc -l < "${VAL_DATA}")
echo "Train data: ${TRAIN_DATA} (${TRAIN_LINES} lines, ~$((TRAIN_LINES - 1)) samples)"
echo "Val data:   ${VAL_DATA} (${VAL_LINES} lines, ~$((VAL_LINES - 1)) samples)"
echo ""

# ---------- 4. 训练模型 ----------
echo "---------- [Step 4/5] 训练 CNN 模型 ----------"
echo "设备: GPU (CUDA) 自动检测"
echo ""

cd "${PROJECT_ROOT}"
${PYTHON} train.py
echo ""

# ---------- 5. 验证结果 ----------
echo "---------- [Step 5/5] 验证结果 ----------"
MODEL_PATH="${PROJECT_ROOT}/models/cnn_mnist.pth"
if [ -f "${MODEL_PATH}" ]; then
    echo "Model saved: ${MODEL_PATH}"
    ls -lh "${MODEL_PATH}"
else
    echo "WARNING: Model file not found at ${MODEL_PATH}"
fi

echo ""
echo "============================================================"
echo " 训练流程完成!"
echo " 预期准确率: 99.2% ~ 99.5%"
echo " 预期训练时间 (GPU): < 20 秒"
echo "============================================================"