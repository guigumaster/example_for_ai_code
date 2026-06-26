#!/usr/bin/env bash
# =============================================================================
#  MNIST Digit Recognizer — HOG + PCA + LightGBM（优化版）
#  执行入口：创建虚拟环境 → 安装依赖 → 训练评估 → 保存模型
# =============================================================================
# 注意事项：
#   1. 所有路径均为绝对路径，避免相对路径带来的歧义。
#   2. 训练完成后会自动输出准确率、分类报告、混淆矩阵等信息。
#   3. 模型将保存到 ${PROJ_ROOT}/models/ 目录下。
# =============================================================================

set -euo pipefail

# ======================== 项目根目录（绝对路径，勿修改）========================
PROJ_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/fbde60a2-ede2-4482-83eb-99cd074cf7b9/example_for_ai_code/code/ae55451a-5724-471f-a4ef-16ebaa4612c8/example_for_ai_code"

# ======================== 日志输出目录 =========================================
LOG_DIR="${PROJ_ROOT}/run_log"
mkdir -p "${LOG_DIR}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

echo "==========================================" | tee -a "${LOG_FILE}"
echo " MNIST HOG + PCA + LightGBM (Optimized)" | tee -a "${LOG_FILE}"
echo " Timestamp : ${TIMESTAMP}" | tee -a "${LOG_FILE}"
echo " Project   : ${PROJ_ROOT}" | tee -a "${LOG_FILE}"
echo " Log file  : ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"

# ======================== Step 1: 创建虚拟环境 ================================
if [ ! -d "${PROJ_ROOT}/venv" ]; then
    echo "[Step 1] Creating Python virtual environment..." | tee -a "${LOG_FILE}"
    python3 -m venv "${PROJ_ROOT}/venv"
    echo "  Virtual env created at ${PROJ_ROOT}/venv" | tee -a "${LOG_FILE}"
else
    echo "[Step 1] Virtual environment already exists, skipping." | tee -a "${LOG_FILE}"
fi

# 激活虚拟环境
source "${PROJ_ROOT}/venv/bin/activate"

# ======================== Step 2: 安装依赖 ====================================
echo "[Step 2] Installing dependencies..." | tee -a "${LOG_FILE}"
pip install --upgrade pip -q 2>&1 | tee -a "${LOG_FILE}"
pip install -r "${PROJ_ROOT}/requirements.txt" 2>&1 | tee -a "${LOG_FILE}"
echo "  Dependencies installed." | tee -a "${LOG_FILE}"

# ======================== Step 3: 创建 models 目录 =============================
mkdir -p "${PROJ_ROOT}/models"

# ======================== Step 4: 训练模型 ====================================
echo "[Step 3] Training HOG + PCA + LightGBM model..." | tee -a "${LOG_FILE}"
cd "${PROJ_ROOT}"

# 使用绝对路径执行训练脚本
python "${PROJ_ROOT}/train.py" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"
echo " Training completed." | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"

# ======================== 退出虚拟环境 ========================================
deactivate 2>/dev/null || true

echo "All done. Log saved to ${LOG_FILE}"