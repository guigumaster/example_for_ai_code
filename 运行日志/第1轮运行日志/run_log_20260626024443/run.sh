#!/usr/bin/env bash
# =============================================================================
#  MNIST Digit Recognizer — HOG + PCA + LightGBM
#  改进方案：HOG 特征工程 + PCA 降维 + LightGBM 梯度提升模型
# =============================================================================
# 注意事项：
#   1. 该脚本需要在项目根目录下执行，或者设置 PROJ_ROOT 为绝对路径。
#   2. 所有路径均为绝对路径，避免相对路径带来的歧义。
#   3. 训练完成后会自动输出准确率、分类报告、混淆矩阵等信息。
# =============================================================================

set -euo pipefail

# ------------------------ 项目根目录（绝对路径） ------------------------------
PROJ_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/fbde60a2-ede2-4482-83eb-99cd074cf7b9/example_for_ai_code/code/ae55451a-5724-471f-a4ef-16ebaa4612c8/example_for_ai_code"

# ------------------------ 日志输出目录 ----------------------------------------
LOG_DIR="${PROJ_ROOT}/run_log"
mkdir -p "${LOG_DIR}"

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

echo "==========================================" | tee -a "${LOG_FILE}"
echo " MNIST HOG + PCA + LightGBM" | tee -a "${LOG_FILE}"
echo " Timestamp : ${TIMESTAMP}" | tee -a "${LOG_FILE}"
echo " Project   : ${PROJ_ROOT}" | tee -a "${LOG_FILE}"
echo " Log file  : ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"

# ======================== Step 1: 创建虚拟环境（可选） ========================
# 如果已有虚拟环境可跳过此步
if [ ! -d "${PROJ_ROOT}/venv" ]; then
    echo "[Step 1] Creating Python virtual environment..." | tee -a "${LOG_FILE}"
    python3 -m venv "${PROJ_ROOT}/venv"
    echo "  Virtual env created at ${PROJ_ROOT}/venv" | tee -a "${LOG_FILE}"
else
    echo "[Step 1] Virtual environment already exists, skipping." | tee -a "${LOG_FILE}"
fi

# 激活虚拟环境（如果不想用虚拟环境，将下面这一行注释掉即可）
source "${PROJ_ROOT}/venv/bin/activate"

# ======================== Step 2: 安装依赖 ====================================
echo "[Step 2] Installing dependencies..." | tee -a "${LOG_FILE}"
pip install --upgrade pip -q 2>&1 | tee -a "${LOG_FILE}"
pip install -r "${PROJ_ROOT}/requirements.txt" 2>&1 | tee -a "${LOG_FILE}"
echo "  Dependencies installed." | tee -a "${LOG_FILE}"

# ======================== Step 3: 训练模型 ====================================
echo "[Step 3] Training HOG + PCA + LightGBM model..." | tee -a "${LOG_FILE}"
cd "${PROJ_ROOT}"

python "${PROJ_ROOT}/train.py" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"
echo " Training completed." | tee -a "${LOG_FILE}"
echo "==========================================" | tee -a "${LOG_FILE}"

# ======================== Step 4: （可选）测试 Kaggle Test Set ================
# 如果有 test.csv（不含 label 列），可取消下方注释来生成提交文件
# echo "[Step 4] Generating submission for test set..." | tee -a "${LOG_FILE}"
# python "${PROJ_ROOT}/predict_test.py" \
#     --model-path "${PROJ_ROOT}/models/hog_lgb_model.pkl" \
#     --test-csv "${PROJ_ROOT}/data/test.csv" \
#     --output "${PROJ_ROOT}/submissions/submission_${TIMESTAMP}.csv" \
#     2>&1 | tee -a "${LOG_FILE}"

# ======================== 退出虚拟环境 ========================================
deactivate 2>/dev/null || true

echo "All done. Log saved to ${LOG_FILE}"