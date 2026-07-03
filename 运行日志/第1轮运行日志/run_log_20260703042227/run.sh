#!/bin/bash
# ============================================================
# MNIST Digit Recognizer — LeNet-5 CNN + GPU 加速运行脚本
# 包含: 数据准备 → 训练 → 验证 → 测试 完整流程
#
# 项目根目录:
#   /inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/29ea4d84-f9c0-4fdf-be3b-938bc0cb290e/example_for_ai_code/code/b2c3c479-58d3-4f79-99f1-bec85fac8249/example_for_ai_code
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
# 0.5 数据准备: 拆分独立测试集
# -----------------------------------------------------------
echo ""
echo "=========================================="
echo "[Step 0.5] 数据准备 — 拆分独立测试集"
echo "=========================================="
echo "将 data/val.csv (8400) 拆分为:"
echo "  data/val.csv  (4200) — 验证集（用于训练中调参）"
echo "  data/test.csv (4200) — 测试集（训练全程不可见，仅用于最终评估）"
python "${PROJECT_ROOT}/scripts/split_val_test.py"

# -----------------------------------------------------------
# 1. 训练 LeNet-5 CNN（GPU 加速）+ 测试集评估
# -----------------------------------------------------------
echo ""
echo "=========================================="
echo "[Step 1] 训练 LeNet-5 CNN (GPU 加速) + 测试集评估"
echo "=========================================="

python "${PROJECT_ROOT}/train.py" \
    --model lenet5_cnn \
    --epochs 20 \
    --batch_size 64 \
    --lr 0.001 \
    --device cuda \
    --save_model "${PROJECT_ROOT}/models/lenet5_mnist.pth" \
    --test_path "${PROJECT_ROOT}/data/test.csv"

# -----------------------------------------------------------
# 2. 训练 Random Forest Baseline（对比）+ 验证集评估
# -----------------------------------------------------------
echo ""
echo "=========================================="
echo "[Step 2] 训练 Random Forest Baseline (对比)"
echo "=========================================="

python "${PROJECT_ROOT}/train.py" \
    --model random_forest

# -----------------------------------------------------------
# 3. 已训练模型的测试集评估（单独调用 test.py）
# -----------------------------------------------------------
echo ""
echo "=========================================="
echo "[Step 3] 已训练模型的独立测试集评估 (test.py)"
echo "=========================================="

python "${PROJECT_ROOT}/test.py" \
    --model_path "${PROJECT_ROOT}/models/lenet5_mnist.pth" \
    --test_data "${PROJECT_ROOT}/data/test.csv" \
    --batch_size 64 \
    --device cuda

# -----------------------------------------------------------
# 4. 超参数实验（CNN, 30 epochs）
# -----------------------------------------------------------
echo ""
echo "=========================================="
echo "[Step 4] 超参数实验（CNN, 30 epochs, batch_size=128）"
echo "=========================================="

python "${PROJECT_ROOT}/train.py" \
    --model lenet5_cnn \
    --epochs 30 \
    --batch_size 128 \
    --lr 0.001 \
    --device cuda \
    --save_model "${PROJECT_ROOT}/models/lenet5_mnist_30epochs.pth" \
    --test_path "${PROJECT_ROOT}/data/test.csv"

echo ""
echo "=========================================="
echo "=== 所有任务执行完成 ==="
echo "=========================================="