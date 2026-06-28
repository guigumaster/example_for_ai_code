#!/bin/bash
# ============================================================
# MNIST Digit Recognizer - 完整训练/验证/测试执行脚本
# 使用 LeNet-5 改进版 CNN (Dropout + LR Scheduler)
# 流程: 安装依赖 → 数据准备 → 训练 → 验证 → 测试 → 保存模型
# ============================================================

# ----- 项目根目录（绝对路径） -----
PROJECT_DIR="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/e927f207-2aa7-4252-81ed-da8178bf6542/example_for_ai_code/code/e230906b-d487-4500-96bf-8a2259e36d2f/example_for_ai_code"

# ----- 日志时间戳 -----
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="${PROJECT_DIR}/run_log"
mkdir -p "${LOG_DIR}"

echo "============================================"
echo " MNIST CNN Pipeline Start"
echo " Timestamp: ${TIMESTAMP}"
echo " Project:   ${PROJECT_DIR}"
echo "============================================"
echo ""

# ============================================================
# 第 1 步：环境准备 —— 安装依赖
# ============================================================
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 1: Installing dependencies ..."
pip install -r "${PROJECT_DIR}/requirements.txt" \
    2>&1 | tee "${LOG_DIR}/step1_install_${TIMESTAMP}.log"
echo ""

# ============================================================
# 第 2 步：数据准备 —— 将 val.csv 拆分为 val 和 test (各约4200)
# ============================================================
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 2: Preparing data (split val -> val + test) ..."
cd "${PROJECT_DIR}"
python "${PROJECT_DIR}/scripts/prepare_data.py" \
    2>&1 | tee "${LOG_DIR}/step2_prepare_data_${TIMESTAMP}.log"

# 检查拆分结果
if [ ! -f "${PROJECT_DIR}/data/train.csv" ] || [ ! -f "${PROJECT_DIR}/data/val.csv" ]; then
    echo "ERROR: Data files not found!"
    exit 1
fi
echo "  train.csv: $(wc -l < "${PROJECT_DIR}/data/train.csv") lines (incl. header)"
echo "  val.csv:   $(wc -l < "${PROJECT_DIR}/data/val.csv") lines (incl. header)"
if [ -f "${PROJECT_DIR}/data/test.csv" ]; then
    echo "  test.csv:  $(wc -l < "${PROJECT_DIR}/data/test.csv") lines (incl. header)"
fi
echo ""

# ============================================================
# 第 3 步：训练 + 验证 + 测试 (一体化)
# ============================================================
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 3: Training + Validation + Testing ..."
cd "${PROJECT_DIR}"
python "${PROJECT_DIR}/train.py" \
    --train "${PROJECT_DIR}/data/train.csv" \
    --val "${PROJECT_DIR}/data/val.csv" \
    --test "${PROJECT_DIR}/data/test.csv" \
    --epochs 25 \
    --batch-size 64 \
    --lr 0.001 \
    --dropout 0.5 \
    --output "${PROJECT_DIR}/output/lenet5_mnist.pth" \
    2>&1 | tee "${LOG_DIR}/step3_train_${TIMESTAMP}.log"
echo ""

# ============================================================
# 第 4 步：检查保存的模型文件
# ============================================================
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 4: Checking saved model ..."
if [ -f "${PROJECT_DIR}/output/lenet5_mnist.pth" ]; then
    echo "  Model saved: ${PROJECT_DIR}/output/lenet5_mnist.pth"
    ls -lh "${PROJECT_DIR}/output/lenet5_mnist.pth"
else
    echo "  WARNING: Model file not found - training may have failed."
fi
echo ""

# ============================================================
# 第 5 步：结果汇总
# ============================================================
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 5: Pipeline summary"
echo ""
echo "============================================"
echo "  CNN Pipeline Complete"
echo "  Timestamp: ${TIMESTAMP}"
echo "  Logs: ${LOG_DIR}/"
echo ""
echo "  Output files:"
echo "    - ${PROJECT_DIR}/output/lenet5_mnist.pth"
echo "    - ${PROJECT_DIR}/data/test.csv (newly created)"
echo ""
echo "  See step3 log for accuracy/metrics:"
echo "    ${LOG_DIR}/step3_train_${TIMESTAMP}.log"
echo "============================================"