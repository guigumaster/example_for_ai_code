#!/bin/bash
# ============================================================
# MNIST Digit Recognizer - HOG + XGBoost 改进版
# 执行脚本：训练、验证、测试全流程
# 项目根目录
# ============================================================
set -e  # 出错即停止

# -------------------- 项目根目录（绝对路径）--------------------
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/c8b4f944-f606-4b3b-9efd-653a54be06b7/example_for_ai_code/code/028d23c3-19b4-420e-96bc-a12e5e121f0d/example_for_ai_code"

DATA_DIR="${PROJECT_ROOT}/data"
SRC_DIR="${PROJECT_ROOT}/src"
CONFIG_DIR="${PROJECT_ROOT}/configs"
LOG_DIR="${PROJECT_ROOT}/run_log"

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
cd "${PROJECT_ROOT}"

# 如果 conda 可用则使用 conda，否则使用系统 python
PYTHON_CMD=$(command -v python3 || command -v python)
echo "  Using Python: ${PYTHON_CMD}"
${PYTHON_CMD} --version

echo ""
echo "[Step 2] 安装/更新依赖..."
${PYTHON_CMD} -m pip install --upgrade pip -q
${PYTHON_CMD} -m pip install -r "${PROJECT_ROOT}/requirements.txt" -q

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

# -------------------- 3. 数据拆分（如需重新拆分）--------------------
echo ""
echo "[Step 4] 如果需要重新拆分数据，运行 split_data.py..."
# 注：数据已预先拆分，此步骤为可选
if [ "$1" == "--resplit" ]; then
    echo "  Running split_data.py..."
    ${PYTHON_CMD} "${PROJECT_ROOT}/scripts/split_data.py" 2>&1 | tee -a "${LOG_FILE}"
fi

# -------------------- 4. 模型训练 + 验证 --------------------
echo ""
echo "[Step 5] 开始训练与验证（HOG 特征提取 + XGBoost 网格搜索）..."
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
    ACC_LINE=$(grep -E "Accuracy:" "${LOG_FILE}" | tail -1)
    BEST_PARAMS=$(grep -E "Best hyperparameters:" "${LOG_FILE}" | tail -1)
    echo "  ${ACC_LINE}"
    echo "  ${BEST_PARAMS}"
fi

echo ""
echo "============================================"
echo " All steps completed successfully!"
echo " Log saved to: ${LOG_FILE}"
echo "============================================"