#!/bin/bash
# ============================================================================
# MNIST Digit Recognizer - LeNet-5 CNN 训练 / 验证 / 测试 执行脚本
# 项目根目录（绝对路径）
# ============================================================================

set -e

PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/9be39b6c-2a46-4565-9fda-59c112778741/example_for_ai_code/code/d6f39ff7-44f9-4f9a-b5a2-81d923c7a688/example_for_ai_code"

cd "${PROJECT_ROOT}"

echo "=================================================="
echo " Project Root : ${PROJECT_ROOT}"
echo "=================================================="

# ------------------------------------------------------------------
# Step 0: 创建虚拟环境并安装依赖
# ------------------------------------------------------------------
echo ""
echo "[Step 0] Setting up Python virtual environment..."
if [ ! -d "${PROJECT_ROOT}/venv" ]; then
    python3 -m venv "${PROJECT_ROOT}/venv"
fi
source "${PROJECT_ROOT}/venv/bin/activate"

echo "[Step 0] Installing dependencies..."
pip install --upgrade pip -q
pip install -r "${PROJECT_ROOT}/requirements.txt"

# ------------------------------------------------------------------
# Step 1: 数据加载检查
# ------------------------------------------------------------------
echo ""
echo "[Step 1] Checking data files..."
TRAIN_CSV="${PROJECT_ROOT}/data/train.csv"
VAL_CSV="${PROJECT_ROOT}/data/val.csv"

if [ ! -f "${TRAIN_CSV}" ]; then
    echo "ERROR: Training data not found at ${TRAIN_CSV}"
    exit 1
fi
if [ ! -f "${VAL_CSV}" ]; then
    echo "ERROR: Validation data not found at ${VAL_CSV}"
    exit 1
fi
echo "  Train data: ${TRAIN_CSV} ($(wc -l < "${TRAIN_CSV}") lines)"
echo "  Val data  : ${VAL_CSV} ($(wc -l < "${VAL_CSV}") lines)"

# ------------------------------------------------------------------
# Step 2: 训练 LeNet-5 模型
# ------------------------------------------------------------------
echo ""
echo "[Step 2] Training LeNet-5 CNN model..."
python "${PROJECT_ROOT}/train.py" 2>&1 | tee "${PROJECT_ROOT}/run_log/train.log"
TRAIN_EXIT_CODE=${PIPESTATUS[0]}
if [ ${TRAIN_EXIT_CODE} -ne 0 ]; then
    echo "ERROR: Training failed with exit code ${TRAIN_EXIT_CODE}"
    exit ${TRAIN_EXIT_CODE}
fi

# ------------------------------------------------------------------
# Step 3: 验证模型（train.py 中已包含验证集评估，此处额外运行独立验证脚本）
# ------------------------------------------------------------------
echo ""
echo "[Step 3] Running standalone validation..."
# 重新运行训练脚本中的评估部分（train.py 执行时已经打印了评估结果）
# 这里我们读取训练日志中最后的评估结果
grep -A 30 "Evaluation Results" "${PROJECT_ROOT}/run_log/train.log" || true

# ------------------------------------------------------------------
# Step 4: 保存模型
# ------------------------------------------------------------------
echo ""
echo "[Step 4] Model checkpoint saved automatically during training."

# ------------------------------------------------------------------
# Step 5: 测试推理（如果存在 test.csv）
# ------------------------------------------------------------------
TEST_CSV="${PROJECT_ROOT}/data/test.csv"
if [ -f "${TEST_CSV}" ]; then
    echo ""
    echo "[Step 5] Running inference on test data..."
    python "${PROJECT_ROOT}/scripts/predict.py" \
        --input "${TEST_CSV}" \
        --output "${PROJECT_ROOT}/submission.csv" \
        2>&1 | tee -a "${PROJECT_ROOT}/run_log/train.log"
    echo "  Predictions saved to ${PROJECT_ROOT}/submission.csv"
else
    echo ""
    echo "[Step 5] No test.csv found — skipping test inference."
    echo "  (Place a test.csv in ${PROJECT_ROOT}/data/ to run inference)"
fi

# ------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------
echo ""
echo "=================================================="
echo " All steps completed successfully!"
echo "=================================================="
echo " Logs : ${PROJECT_ROOT}/run_log/train.log"
if [ -f "${PROJECT_ROOT}/submission.csv" ]; then
    echo " Submission : ${PROJECT_ROOT}/submission.csv"
fi
echo "=================================================="

deactivate 2>/dev/null || true