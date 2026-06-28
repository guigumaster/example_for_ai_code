#!/bin/bash
# ============================================================
# MNIST Digit Recognizer - 项目运行脚本
# 改进方案：轻量级 PyTorch CNN 替代随机森林
# 预期准确率：从 96.36% 提升至 99.2%+
# ============================================================

set -e  # 遇到错误立即退出
set -o pipefail

# ======================== 路径配置 ============================
# 项目根目录（绝对路径）
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/9e3d0fde-c936-44da-bf2e-b285c956f809/example_for_ai_code/code/19d106de-139b-4a72-85ff-f29b520b3886/example_for_ai_code"

# 日志目录
RUN_LOG_DIR="${PROJECT_ROOT}/run_log"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${RUN_LOG_DIR}/train_${TIMESTAMP}.log"

# 确保日志目录存在
mkdir -p "${RUN_LOG_DIR}"

echo "==========================================" | tee -a "${LOG_FILE}"
echo " MNIST Digit Recognizer - 运行日志" | tee -a "${LOG_FILE}"
echo " 开始时间: $(date)" | tee -a "${LOG_FILE}"
echo " 项目根目录: ${PROJECT_ROOT}" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"
echo "" | tee -a "${LOG_FILE}"

# ===================== 环境准备 ==============================
echo "[1/6] 检查 Python 环境..." | tee -a "${LOG_FILE}"
cd "${PROJECT_ROOT}"

# 检查关键依赖
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}, CUDA available: {torch.cuda.is_available()}')" 2>&1 | tee -a "${LOG_FILE}"
python3 -c "import sklearn; print(f'scikit-learn version: {sklearn.__version__}')" 2>&1 | tee -a "${LOG_FILE}"
python3 -c "import pandas; print(f'pandas version: {pandas.__version__}')" 2>&1 | tee -a "${LOG_FILE}"
python3 -c "import numpy; print(f'numpy version: {numpy.__version__}')" 2>&1 | tee -a "${LOG_FILE}"
echo "" | tee -a "${LOG_FILE}"

# 创建模型保存目录
mkdir -p "${PROJECT_ROOT}/models"

# ================= 数据验证 ==================================
echo "[2/6] 验证数据文件..." | tee -a "${LOG_FILE}"
if [ -f "${PROJECT_ROOT}/data/train.csv" ]; then
    TRAIN_LINES=$(wc -l < "${PROJECT_ROOT}/data/train.csv")
    echo "  train.csv: 存在 ($((TRAIN_LINES - 1)) 条样本)" | tee -a "${LOG_FILE}"
else
    echo "  ERROR: train.csv 不存在!" | tee -a "${LOG_FILE}"
    exit 1
fi

if [ -f "${PROJECT_ROOT}/data/val.csv" ]; then
    VAL_LINES=$(wc -l < "${PROJECT_ROOT}/data/val.csv")
    echo "  val.csv:   存在 ($((VAL_LINES - 1)) 条样本)" | tee -a "${LOG_FILE}"
else
    echo "  ERROR: val.csv 不存在!" | tee -a "${LOG_FILE}"
    exit 1
fi
echo "" | tee -a "${LOG_FILE}"

# ================ Baseline: 随机森林 ==========================
echo "[3/6] Baseline: 训练随机森林 (Random Forest)..." | tee -a "${LOG_FILE}"
echo "      模型: 100 trees, 原始 784 像素特征" | tee -a "${LOG_FILE}"
echo "      预期准确率: ~96.4%" | tee -a "${LOG_FILE}"
echo "---------------------------------------------------" | tee -a "${LOG_FILE}"

time python3 "${PROJECT_ROOT}/train.py" --model random_forest 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "Baseline 随机森林训练完成" | tee -a "${LOG_FILE}"
echo "" | tee -a "${LOG_FILE}"

# =============== 改进方案: 轻量级 CNN ========================
echo "[4/6] 改进方案: 训练轻量级 CNN (PyTorch)..." | tee -a "${LOG_FILE}"
echo "      网络: Conv(1→32) → Conv(32→64) → FC(128) → FC(10)" | tee -a "${LOG_FILE}"
echo "      训练: Adam, BatchSize=128, Epochs=15, 数据增强" | tee -a "${LOG_FILE}"
echo "      预期准确率: >99.2%" | tee -a "${LOG_FILE}"
echo "---------------------------------------------------" | tee -a "${LOG_FILE}"

time python3 "${PROJECT_ROOT}/train.py" --model cnn --epochs 15 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "CNN 改进方案训练完成" | tee -a "${LOG_FILE}"
echo "" | tee -a "${LOG_FILE}"

# =============== 测试已保存的模型 ============================
echo "[5/6] 测试已保存的模型 (加载 checkpoint)..." | tee -a "${LOG_FILE}"
echo "---------------------------------------------------" | tee -a "${LOG_FILE}"

# 测试随机森林模型
echo "--- 测试 Random Forest 模型 ---" | tee -a "${LOG_FILE}"
time python3 "${PROJECT_ROOT}/train.py" --model random_forest --test 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"

# 测试 CNN 模型
echo "--- 测试 CNN 模型 ---" | tee -a "${LOG_FILE}"
time python3 "${PROJECT_ROOT}/train.py" --model cnn --test 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"

# =============== 汇总结果 ====================================
echo "[6/6] 汇总结果..." | tee -a "${LOG_FILE}"
echo "---------------------------------------------------" | tee -a "${LOG_FILE}"

# 如果存在指标文件，打印摘要
RF_METRICS="${PROJECT_ROOT}/models/random_forest_metrics.json"
CNN_METRICS="${PROJECT_ROOT}/models/cnn_metrics.json"

if [ -f "$RF_METRICS" ]; then
    RF_ACC=$(python3 -c "import json; d=json.load(open('$RF_METRICS')); print(f'{d[\"accuracy_pct\"]:.2f}%')")
    echo "Random Forest 测试准确率: $RF_ACC" | tee -a "${LOG_FILE}"
fi

if [ -f "$CNN_METRICS" ]; then
    CNN_ACC=$(python3 -c "import json; d=json.load(open('$CNN_METRICS')); print(f'{d[\"accuracy_pct\"]:.2f}%')")
    echo "CNN 测试准确率:           $CNN_ACC" | tee -a "${LOG_FILE}"
fi

echo "" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"
echo " 所有任务执行完毕" | tee -a "${LOG_FILE}"
echo " 结束时间: $(date)" | tee -a "${LOG_FILE}"
echo " 日志文件: ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"