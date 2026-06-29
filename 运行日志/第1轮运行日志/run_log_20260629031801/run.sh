#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════
# MNIST Digit Recognizer — Lightweight CNN + GPU 加速
# 训练 / 验证 / 测试 全流程 Shell 脚本
# ═══════════════════════════════════════════════════════════════════
set -euo pipefail

# ── 项目根目录（绝对路径） ───────────────────────────────────────
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/74e85930-dc9c-494e-8766-d1b8fa793cba/example_for_ai_code/code/bd8568b1-7c32-4b76-8845-6a4b06835044/example_for_ai_code"
cd "$PROJECT_ROOT"

# Python 解释器
PYTHON="/inspire/cpfs/project/sais-ai-for-science-code/public/conda/miniconda3/bin/python3"

# 日志文件（追加模式）
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="${PROJECT_ROOT}/run_log"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

echo "========================================" | tee -a "$LOG_FILE"
echo "  MNIST Lightweight CNN + GPU 训练流程" | tee -a "$LOG_FILE"
echo "  开始时间: $(date)"                     | tee -a "$LOG_FILE"
echo "  项目根目录: ${PROJECT_ROOT}"           | tee -a "$LOG_FILE"
echo "========================================" | tee -a "$LOG_FILE"
echo "" | tee -a "$LOG_FILE"

# ═══════════════════════════════════════════════════════════════════
# Step 0: 环境检查
# ═══════════════════════════════════════════════════════════════════
step_env() {
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"
    echo " [Step 0] 环境检查"                     | tee -a "$LOG_FILE"
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"

    echo "  Python: $($PYTHON --version 2>&1)"    | tee -a "$LOG_FILE"
    echo "  PyTorch: $($PYTHON -c 'import torch; print(torch.__version__)' 2>&1)" | tee -a "$LOG_FILE"
    echo "  CUDA available: $($PYTHON -c 'import torch; print(torch.cuda.is_available())' 2>&1)" | tee -a "$LOG_FILE"

    if $PYTHON -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        GPU_NAME=$($PYTHON -c "import torch; print(torch.cuda.get_device_name(0))")
        echo "  GPU: ${GPU_NAME}" | tee -a "$LOG_FILE"
    else
        echo "  ⚠ 警告: CUDA 不可用，将使用 CPU 训练（速度较慢）" | tee -a "$LOG_FILE"
    fi

    echo "  数据文件:" | tee -a "$LOG_FILE"
    echo "    训练集: ${PROJECT_ROOT}/data/train.csv ($(wc -l < ${PROJECT_ROOT}/data/train.csv) 行)" | tee -a "$LOG_FILE"
    echo "    验证集: ${PROJECT_ROOT}/data/val.csv ($(wc -l < ${PROJECT_ROOT}/data/val.csv) 行)" | tee -a "$LOG_FILE"
    echo "" | tee -a "$LOG_FILE"
}

# ═══════════════════════════════════════════════════════════════════
# Step 1: 安装依赖
# ═══════════════════════════════════════════════════════════════════
step_install() {
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"
    echo " [Step 1] 安装 Python 依赖"             | tee -a "$LOG_FILE"
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"

    $PYTHON -m pip install --quiet --upgrade pip \
        >> "$LOG_FILE" 2>&1
    $PYTHON -m pip install --quiet -r "${PROJECT_ROOT}/requirements.txt" \
        >> "$LOG_FILE" 2>&1

    echo "  依赖安装完成" | tee -a "$LOG_FILE"
    echo "" | tee -a "$LOG_FILE"
}

# ═══════════════════════════════════════════════════════════════════
# Step 2: 训练 Lightweight CNN（GPU 加速）
# ═══════════════════════════════════════════════════════════════════
step_train_cnn() {
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"
    echo " [Step 2] 训练轻量级 CNN (GPU 加速)"    | tee -a "$LOG_FILE"
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"

    # 默认参数：15 个 epoch, batch=64, lr=0.001
    # 可选：添加 --augment 启用数据增强
    $PYTHON "${PROJECT_ROOT}/train.py" \
        --model cnn \
        --epochs 15 \
        --batch-size 64 \
        --lr 0.001 \
        --save-path "${PROJECT_ROOT}/models/mnist_cnn.pth" \
        2>&1 | tee -a "$LOG_FILE"

    echo "" | tee -a "$LOG_FILE"
}

# ═══════════════════════════════════════════════════════════════════
# Step 3: 训练 CNN（带数据增强，可选）
# ═══════════════════════════════════════════════════════════════════
step_train_cnn_augment() {
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"
    echo " [Step 3] 训练轻量级 CNN (带数据增强)"  | tee -a "$LOG_FILE"
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"

    $PYTHON "${PROJECT_ROOT}/train.py" \
        --model cnn \
        --epochs 15 \
        --batch-size 64 \
        --lr 0.001 \
        --augment \
        --save-path "${PROJECT_ROOT}/models/mnist_cnn_aug.pth" \
        2>&1 | tee -a "$LOG_FILE"

    echo "" | tee -a "$LOG_FILE"
}

# ═══════════════════════════════════════════════════════════════════
# Step 4: 运行 Random Forest Baseline（对比）
# ═══════════════════════════════════════════════════════════════════
step_baseline_rf() {
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"
    echo " [Step 4] 运行 Random Forest Baseline"  | tee -a "$LOG_FILE"
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"

    $PYTHON "${PROJECT_ROOT}/train.py" \
        --model rf \
        2>&1 | tee -a "$LOG_FILE"

    echo "" | tee -a "$LOG_FILE"
}

# ═══════════════════════════════════════════════════════════════════
# Step 5: 模型验证与测试
# ═══════════════════════════════════════════════════════════════════
step_validate() {
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"
    echo " [Step 5] 模型验证"                     | tee -a "$LOG_FILE"
    echo "────────────────────────────────────────" | tee -a "$LOG_FILE"

    # 使用保存的 checkpoint 进行验证推理
    $PYTHON -c "
import sys
sys.path.insert(0, '${PROJECT_ROOT}')
from src.models import LightweightCNNModel
from src.data import load_mnist_data

model = LightweightCNNModel()
model.load('${PROJECT_ROOT}/models/mnist_cnn.pth')

X_val, y_val = load_mnist_data(
    '${PROJECT_ROOT}/data/train.csv',
    '${PROJECT_ROOT}/data/val.csv',
    normalize=True
)[2:]

results = model.evaluate(X_val, y_val)
print(f'验证准确率: {results[\"accuracy_pct\"]:.2f}%')
print(results['classification_report'])
" 2>&1 | tee -a "$LOG_FILE"

    echo "" | tee -a "$LOG_FILE"
}

# ═══════════════════════════════════════════════════════════════════
# 全流程执行
# ═══════════════════════════════════════════════════════════════════
run_all() {
    step_env
    step_install
    step_train_cnn           # Step 2：默认 CNN 训练
    step_train_cnn_augment   # Step 3：带增强的 CNN 训练（可选）
    step_baseline_rf         # Step 4：RF Baseline 对比
    step_validate            # Step 5：验证最佳模型

    echo "========================================" | tee -a "$LOG_FILE"
    echo "  全流程完成！"                           | tee -a "$LOG_FILE"
    echo "  日志文件: ${LOG_FILE}"                  | tee -a "$LOG_FILE"
    echo "  模型文件:"                              | tee -a "$LOG_FILE"
    echo "    ${PROJECT_ROOT}/models/mnist_cnn.pth" | tee -a "$LOG_FILE"
    echo "    ${PROJECT_ROOT}/models/mnist_cnn_aug.pth" | tee -a "$LOG_FILE"
    echo "========================================" | tee -a "$LOG_FILE"
}

# ═══════════════════════════════════════════════════════════════════
# 命令行参数：支持单独执行各个步骤
# ═══════════════════════════════════════════════════════════════════
case "${1:-all}" in
    env)        step_env ;;
    install)    step_install ;;
    train)      step_train_cnn ;;
    train-aug)  step_train_cnn_augment ;;
    baseline)   step_baseline_rf ;;
    validate)   step_validate ;;
    all|*)      run_all ;;
esac