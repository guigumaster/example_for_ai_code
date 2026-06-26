#!/bin/bash
# ============================================================
# MNIST Digit Recognizer — CNN + GPU 训练与评估脚本
# ============================================================
# 项目根目录（绝对路径）
PROJECT_DIR="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/2f28f1bb-7dd9-4afc-8319-72249d26ddad/example_for_ai_code/code/8e7d387b-d57d-4525-a3a2-6f4e86ebddb2/example_for_ai_code"

# 日志文件
LOG_DIR="${PROJECT_DIR}/run_log"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

echo "========================================"
echo " MNIST Digit Recognizer — CNN + GPU"
echo "========================================"
echo "Project Root : ${PROJECT_DIR}"
echo "Log File     : ${LOG_FILE}"
echo "========================================"

# --------------------------------------------------
# Step 1: 环境检查
# --------------------------------------------------
echo ""
echo "[1/5] Checking environment..."
echo "----------------------------------------"

# Python
PYTHON=$(which python3 2>/dev/null || which python 2>/dev/null)
if [ -z "${PYTHON}" ]; then
    echo "ERROR: Python not found!"
    exit 1
fi
echo "  Python : ${PYTHON}"

# PyTorch + CUDA 可用性检查
${PYTHON} -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    print(f'  CUDA version: {torch.version.cuda}')
else:
    print('  WARNING: CUDA not available, will use CPU instead.')
" 2>&1 | tee -a "${LOG_FILE}"

# --------------------------------------------------
# Step 2: 安装依赖
# --------------------------------------------------
echo ""
echo "[2/5] Installing dependencies..."
echo "----------------------------------------"
cd "${PROJECT_DIR}"
${PYTHON} -m pip install -r requirements.txt -q 2>&1 | tee -a "${LOG_FILE}"
echo "  Dependencies installed."

# --------------------------------------------------
# Step 3: 数据检查
# --------------------------------------------------
echo ""
echo "[3/5] Checking data..."
echo "----------------------------------------"
TRAIN_CSV="${PROJECT_DIR}/data/train.csv"
VAL_CSV="${PROJECT_DIR}/data/val.csv"

if [ ! -f "${TRAIN_CSV}" ]; then
    echo "ERROR: Training data not found at ${TRAIN_CSV}"
    exit 1
fi
if [ ! -f "${VAL_CSV}" ]; then
    echo "ERROR: Validation data not found at ${VAL_CSV}"
    exit 1
fi

TRAIN_LINES=$(wc -l < "${TRAIN_CSV}")
VAL_LINES=$(wc -l < "${VAL_CSV}")
echo "  Train samples: $((TRAIN_LINES - 1))"
echo "  Val   samples: $((VAL_LINES - 1))"

# --------------------------------------------------
# Step 4: 训练 CNN 模型 (GPU 加速)
# --------------------------------------------------
echo ""
echo "[4/5] Training CNN model on GPU..."
echo "----------------------------------------"
cd "${PROJECT_DIR}"

# 优化训练配置（GPU 加速：AMP + Compile + 早停）
EPOCHS=20
BATCH_SIZE=128
LR=0.001
WEIGHT_DECAY=0.0001
NUM_WORKERS=4
PATIENCE=5
GRADIENT_CLIP=5.0

echo "  Epochs      : ${EPOCHS}"
echo "  Batch size  : ${BATCH_SIZE}"
echo "  Learning rate: ${LR}"
echo "  Weight decay: ${WEIGHT_DECAY}"
echo "  Num workers : ${NUM_WORKERS}"
echo "  AMP         : ON (auto mixed precision)"
echo "  Compile     : ON (torch.compile)"
echo "  Patience    : ${PATIENCE} (early stopping)"
echo "  Augmentation: ON (random affine)"
echo ""

${PYTHON} "${PROJECT_DIR}/train.py" \
    --model cnn \
    --epochs ${EPOCHS} \
    --batch_size ${BATCH_SIZE} \
    --lr ${LR} \
    --weight_decay ${WEIGHT_DECAY} \
    --num_workers ${NUM_WORKERS} \
    --gradient_clip ${GRADIENT_CLIP} \
    --patience ${PATIENCE} \
    --train_path "${TRAIN_CSV}" \
    --val_path "${VAL_CSV}" \
    2>&1 | tee -a "${LOG_FILE}"

# 记录训练退出状态
TRAIN_EXIT=${PIPESTATUS[0]}
echo ""
echo "  Exit code: ${TRAIN_EXIT}"

# --------------------------------------------------
# Step 5: (可选) 运行 Random Forest Baseline 对比
# --------------------------------------------------
echo ""
echo "[5/5] (Optional) Running Random Forest baseline for comparison..."
echo "----------------------------------------"
cd "${PROJECT_DIR}"

${PYTHON} "${PROJECT_DIR}/train.py" \
    --model random_forest \
    --n_estimators 100 \
    --seed 42 \
    --train_path "${TRAIN_CSV}" \
    --val_path "${VAL_CSV}" \
    2>&1 | tee -a "${LOG_FILE}"

RF_EXIT=${PIPESTATUS[0]}
echo ""
echo "  Exit code: ${RF_EXIT}"

# --------------------------------------------------
# 完成
# --------------------------------------------------
echo ""
echo "========================================"
echo " All tasks completed."
echo " Log saved to: ${LOG_FILE}"
echo "========================================"