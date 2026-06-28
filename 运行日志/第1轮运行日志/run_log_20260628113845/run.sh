#!/bin/bash
# ============================================================
# MNIST Digit Recognizer - HOG + XGBoost 改进版
# 执行脚本：训练、验证、测试全流程（优化版）
# ============================================================
set -e  # 出错即停止

# -------------------- 项目根目录（绝对路径）--------------------
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/c8b4f944-f606-4b3b-9efd-653a54be06b7/example_for_ai_code/code/028d23c3-19b4-420e-96bc-a12e5e121f0d/example_for_ai_code"

DATA_DIR="${PROJECT_ROOT}/data"
SRC_DIR="${PROJECT_ROOT}/src"
CONFIG_DIR="${PROJECT_ROOT}/configs"
LOG_DIR="${PROJECT_ROOT}/run_log"
MODEL_DIR="${PROJECT_ROOT}/models"

# 时间戳用于日志文件
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

echo "============================================"
echo " MNIST Digit Recognizer - HOG + XGBoost"
echo " Project Root: ${PROJECT_ROOT}"
echo " Timestamp:    ${TIMESTAMP}"
echo "============================================"

# -------------------- 1. 环境准备 --------------------
echo ""
echo "[Step 1] 检查 Python 环境..."

# 使用绝对路径的 Python
PYTHON_CMD="/inspire/cpfs/project/sais-ai-for-science-code/public/conda/miniconda3/bin/python3"
if [ ! -f "${PYTHON_CMD}" ]; then
    PYTHON_CMD=$(command -v python3 || command -v python)
fi
echo "  Using Python: ${PYTHON_CMD}"
${PYTHON_CMD} --version

echo ""
echo "[Step 2] 安装/更新依赖..."
${PYTHON_CMD} -m pip install --upgrade pip -q 2>/dev/null || true
${PYTHON_CMD} -m pip install -r "${PROJECT_ROOT}/requirements.txt" -q 2>/dev/null || {
    echo "  WARNING: pip install failed, continuing anyway..."
}

# -------------------- 2. 数据检查 --------------------
echo ""
echo "[Step 3] 检查数据文件..."
if [ ! -f "${DATA_DIR}/train.csv" ]; then
    echo "  ERROR: train.csv not found at ${DATA_DIR}/train.csv"
    exit 1
fi
if [ ! -f "${DATA_DIR}/val.csv" ]; then
    echo "  ERROR: val.csv not found at ${DATA_DIR}/val.csv"
    exit 1
fi

TRAIN_LINES=$(wc -l < "${DATA_DIR}/train.csv")
VAL_LINES=$(wc -l < "${DATA_DIR}/val.csv")
echo "  train.csv: ${TRAIN_LINES} rows (含表头)"
echo "  val.csv:   ${VAL_LINES} rows (含表头)"

# -------------------- 3. 创建必要目录 --------------------
echo ""
echo "[Step 4] 创建必要目录..."
mkdir -p "${MODEL_DIR}" "${LOG_DIR}"
echo "  models dir: ${MODEL_DIR}"
echo "  logs dir:   ${LOG_DIR}"

# -------------------- 4. 模型训练 + 验证 + 测试 --------------------
echo ""
echo "[Step 5] 开始训练、验证与测试（HOG 特征 + 随机森林）..."
echo "  Log file: ${LOG_FILE}"
echo ""

cd "${PROJECT_ROOT}"
{
    echo "============================================"
    echo " Training started at $(date)"
    echo "============================================"
    ${PYTHON_CMD} -u "${PROJECT_ROOT}/train.py"
    echo ""
    echo "============================================"
    echo " Training finished at $(date)"
    echo "============================================"
} 2>&1 | tee "${LOG_FILE}"

# -------------------- 5. 结果摘要 --------------------
echo ""
echo "[Step 6] 结果摘要..."
if [ -f "${LOG_FILE}" ]; then
    echo "  --- Final Results ---"
    grep -E "(Val accuracy|Test accuracy|Best validation|Best hyperparameters|Training completed)" "${LOG_FILE}" | while read line; do
        echo "  $line"
    done
fi

# 检查模型文件
if [ -f "${MODEL_DIR}/xgboost_mnist.pkl" ]; then
    echo ""
    echo "  Model saved at: ${MODEL_DIR}/xgboost_mnist.pkl"
fi

echo ""
echo "============================================"
echo " All steps completed successfully!"
echo " Log saved to: ${LOG_FILE}"
echo "============================================"