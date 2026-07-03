#!/bin/bash
# ============================================================
# MNIST Digit Recognizer — LeNet-5 CNN + GPU 加速运行脚本
# 项目根目录: /inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/29ea4d84-f9c0-4fdf-be3b-938bc0cb290e/example_for_ai_code/code/b2c3c479-58d3-4f79-99f1-bec85fac8249/example_for_ai_code
# ============================================================

set -euo pipefail

PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/29ea4d84-f9c0-4fdf-be3b-938bc0cb290e/example_for_ai_code/code/b2c3c479-58d3-4f79-99f1-bec85fac8249/example_for_ai_code"

cd "${PROJECT_ROOT}"
echo "=== 项目根目录: ${PROJECT_ROOT} ==="

# -----------------------------------------------------------
# 0. 环境准备
# -----------------------------------------------------------
echo ""
echo "=========================================="
echo "[Step 0] 安装依赖"
echo "=========================================="
pip install -r "${PROJECT_ROOT}/requirements.txt"

# -----------------------------------------------------------
# 1. 训练 LeNet-5 CNN（GPU 加速）
# -----------------------------------------------------------
echo ""
echo "=========================================="
echo "[Step 1] 训练 LeNet-5 CNN (GPU 加速)"
echo "=========================================="

python "${PROJECT_ROOT}/train.py" \
    --model lenet5_cnn \
    --epochs 20 \
    --batch_size 64 \
    --lr 0.001 \
    --device cuda \
    --save_model "${PROJECT_ROOT}/models/lenet5_mnist.pth"

# -----------------------------------------------------------
# 2. 验证集评估（训练过程中已自动输出验证集准确率）
# -----------------------------------------------------------
echo ""
echo "=========================================="
echo "[Step 2] 验证集评估结果已包含在训练日志中"
echo "=========================================="

# -----------------------------------------------------------
# 3. 训练 Random Forest Baseline（用于对比）
# -----------------------------------------------------------
echo ""
echo "=========================================="
echo "[Step 3] 训练 Random Forest Baseline (对比)"
echo "=========================================="

python "${PROJECT_ROOT}/train.py" \
    --model random_forest

# -----------------------------------------------------------
# 4. 使用不同超参数进行实验（可选）
# -----------------------------------------------------------
echo ""
echo "=========================================="
echo "[Step 4] 超参数实验（CNN, 30 epochs）"
echo "=========================================="

python "${PROJECT_ROOT}/train.py" \
    --model lenet5_cnn \
    --epochs 30 \
    --batch_size 128 \
    --lr 0.001 \
    --device cuda \
    --save_model "${PROJECT_ROOT}/models/lenet5_mnist_30epochs.pth"

echo ""
echo "=========================================="
echo "=== 所有任务执行完成 ==="
echo "=========================================="