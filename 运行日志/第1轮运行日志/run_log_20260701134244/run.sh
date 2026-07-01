#!/bin/bash
# ============================================================================
# MNIST Digit Recognizer — ResNet + SE 深度 CNN 训练/验证/测试脚本
#
# 架构: ResNet-SE（残差连接 + Squeeze-and-Excitation 通道注意力）
# 策略: 增强型数据增强、标签平滑、Mixup、TTA、学习率预热 + 余弦退火
#
# 项目根目录（绝对路径）
# ============================================================================
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/51e4cda3-5e14-4abd-aa8c-a1f5fbd3543d/example_for_ai_code/code/23e241bf-c818-4bd6-ae2b-39df4e475044/example_for_ai_code"

# 日志 & 输出目录
LOG_DIR="${PROJECT_ROOT}/logs"
OUTPUT_DIR="${PROJECT_ROOT}/outputs"
mkdir -p "${LOG_DIR}" "${OUTPUT_DIR}"

# 时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

echo "=========================================="
echo " MNIST Digit Recognizer — ResNet + SE CNN"
echo "=========================================="
echo " Project Root : ${PROJECT_ROOT}"
echo " Log File     : ${LOG_FILE}"
echo "=========================================="
echo ""

# ============================================================================
# Step 1: 环境准备 — 安装依赖
# ============================================================================
echo "[Step 1] Installing dependencies..."
pip install -r "${PROJECT_ROOT}/requirements.txt" \
    >> "${LOG_FILE}" 2>&1
echo "  Done. Dependencies installed."
echo ""

# ============================================================================
# Step 2: 完整训练 (Full Training)
# 包含: 增强型数据增强 + ResNet-SE + 标签平滑 + Mixup + TTA + Warmup
# ============================================================================
echo "[Step 2] Starting full training (ResNet-SE with all optimizations)..."
echo "  Logging to: ${LOG_FILE}"
echo ""

PYTHONUNBUFFERED=1 python -u "${PROJECT_ROOT}/train.py" \
    --config "${PROJECT_ROOT}/configs/config.yaml" \
    --epochs 80 \
    --batch-size 128 \
    --lr 0.001 \
    2>&1 | tee -a "${LOG_FILE}"

TRAIN_EXIT_CODE=${PIPESTATUS[0]}
echo ""
echo "  Training exit code: ${TRAIN_EXIT_CODE}"
echo ""

# ============================================================================
# Step 3: 仅评估已保存的最佳模型 (Evaluation Only)
# 从 checkpoint 加载并评估，使用 TTA
# ============================================================================
echo "[Step 3] Evaluating best saved model (with TTA)..."
echo ""

BEST_MODEL="${OUTPUT_DIR}/mnist_cnn_se_best.pth"
if [ -f "${BEST_MODEL}" ]; then
    PYTHONUNBUFFERED=1 python -u "${PROJECT_ROOT}/train.py" \
        --config "${PROJECT_ROOT}/configs/config.yaml" \
        --eval-only "${BEST_MODEL}" \
        --batch-size 128 \
        2>&1 | tee -a "${LOG_FILE}"
    echo ""
    echo "  Evaluation completed."
else
    echo "  [WARNING] Best model not found at ${BEST_MODEL}"
    echo "  Skipping evaluation step."
fi
echo ""

# ============================================================================
# Step 4: 消融实验对比 (Ablation Studies)
# 运行不同配置以验证各优化策略的贡献
# ============================================================================
echo "[Step 4] Running ablation studies..."
echo ""

# ----- 4a: 关闭 Mixup (GPU优化: batch_size 128->256, epochs 60->50) -----
echo "--- Ablation 4a: w/o Mixup (mixup_alpha=0) ---"
PYTHONUNBUFFERED=1 python -u "${PROJECT_ROOT}/train.py" \
    --config "${PROJECT_ROOT}/configs/config.yaml" \
    --epochs 50 \
    --batch-size 256 \
    --no-mixup \
    2>&1 | tee -a "${LOG_FILE}"

# ----- 4b: 关闭 TTA (GPU优化: batch_size 128->256, epochs 60->50) -----
echo "--- Ablation 4b: w/o TTA (tta_enabled=False) ---"
PYTHONUNBUFFERED=1 python -u "${PROJECT_ROOT}/train.py" \
    --config "${PROJECT_ROOT}/configs/config.yaml" \
    --epochs 50 \
    --batch-size 256 \
    --no-tta \
    2>&1 | tee -a "${LOG_FILE}"

# ----- 4c: 关闭数据增强 (GPU优化: batch_size 128->256, epochs 60->50) -----
echo "--- Ablation 4c: w/o Data Augmentation ---"
PYTHONUNBUFFERED=1 python -u "${PROJECT_ROOT}/train.py" \
    --config "${PROJECT_ROOT}/configs/config.yaml" \
    --epochs 50 \
    --batch-size 256 \
    --no-augment \
    2>&1 | tee -a "${LOG_FILE}"

echo ""
echo "[All steps completed]"
echo "=========================================="
echo "  Log file: ${LOG_FILE}"
echo "  Best model: ${BEST_MODEL}"
echo "=========================================="