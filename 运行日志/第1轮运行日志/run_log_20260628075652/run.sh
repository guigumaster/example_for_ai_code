#!/bin/bash
# ============================================================
# MNIST Digit Recognizer - CNN 训练/验证/测试执行脚本
# 使用 LeNet-5 风格 CNN 替代 Random Forest
# ============================================================

# ----- 项目根目录（绝对路径） -----
PROJECT_DIR="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/e927f207-2aa7-4252-81ed-da8178bf6542/example_for_ai_code/code/e230906b-d487-4500-96bf-8a2259e36d2f/example_for_ai_code"

# ----- 日志时间戳 -----
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="${PROJECT_DIR}/run_log"
mkdir -p "${LOG_DIR}"

# ============================================================
# 第 1 步：环境准备 —— 安装依赖
# ============================================================
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 1: Installing dependencies ..."
pip install -r "${PROJECT_DIR}/requirements.txt" \
    2>&1 | tee "${LOG_DIR}/step1_install_${TIMESTAMP}.log"

# ============================================================
# 第 2 步：数据检查 —— 确认训练/验证集存在
# ============================================================
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 2: Checking data files ..."
if [ ! -f "${PROJECT_DIR}/data/train.csv" ] || [ ! -f "${PROJECT_DIR}/data/val.csv" ]; then
    echo "ERROR: Data files not found in ${PROJECT_DIR}/data/"
    echo "Please ensure train.csv and val.csv exist."
    exit 1
fi
echo "  train.csv: $(wc -l < "${PROJECT_DIR}/data/train.csv") lines"
echo "  val.csv:   $(wc -l < "${PROJECT_DIR}/data/val.csv") lines"

# ============================================================
# 第 3 步：训练 CNN 模型
# ============================================================
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 3: Training LeNet-5 CNN ..."
cd "${PROJECT_DIR}"
python "${PROJECT_DIR}/train.py" \
    2>&1 | tee "${LOG_DIR}/step3_train_${TIMESTAMP}.log"

# ============================================================
# 第 4 步：验证集评估（train.py 中已包含，此处可二次验证）
# ============================================================
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 4: Validation complete (see step3 log for metrics)"

# ============================================================
# 第 5 步：输出模型文件
# ============================================================
echo "[$(date '+%Y-%m-%d %H:%M:%S')] Step 5: Checking saved model ..."
if [ -f "${PROJECT_DIR}/output/lenet5_mnist.pth" ]; then
    echo "  Model saved: ${PROJECT_DIR}/output/lenet5_mnist.pth"
    ls -lh "${PROJECT_DIR}/output/lenet5_mnist.pth"
else
    echo "  WARNING: Model file not found - training may have failed."
fi

# ============================================================
# 第 6 步：输出结果汇总
# ============================================================
echo ""
echo "============================================"
echo "  CNN Training Pipeline Complete"
echo "  Timestamp: ${TIMESTAMP}"
echo "  Logs: ${LOG_DIR}/"
echo "============================================"

# ============================================================
# （可选）Baseline 对比：如需运行 Random Forest baseline
# ============================================================
# echo "[Optional] Running Random Forest baseline for comparison..."
# python -c "
# import sys; sys.path.insert(0, '${PROJECT_DIR}')
# from src.data import load_mnist_data
# from src.models import RandomForestClassifierModel
# from src.utils import print_evaluation_results
# X_train, y_train, X_val, y_val = load_mnist_data(
#     '${PROJECT_DIR}/data/train.csv', '${PROJECT_DIR}/data/val.csv',
#     normalize=True, as_tensor=False)
# model = RandomForestClassifierModel(n_estimators=100, random_state=42)
# model.train(X_train, y_train)
# results = model.evaluate(X_val, y_val)
# print_evaluation_results(results)
# " 2>&1 | tee "${LOG_DIR}/step_baseline_${TIMESTAMP}.log"