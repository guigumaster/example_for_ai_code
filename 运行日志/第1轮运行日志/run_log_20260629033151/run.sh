#!/usr/bin/env bash
# ═══════════════════════════════════════════════════════════════════
# MNIST Digit Recognizer — Lightweight CNN + GPU 加速
# 训练 / 验证 / 测试 全流程 Shell 脚本
# ═══════════════════════════════════════════════════════════════════
set -euo pipefail

# ── 项目根目录（绝对路径） ───────────────────────────────────────
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/74e85930-dc9c-494e-8766-d1b8fa793cba/example_for_ai_code/code/bd8568b1-7c32-4b76-8845-6a4b06835044/example_for_ai_code"
cd "$PROJECT_ROOT"

# Python 解释器（使用绝对路径）
PYTHON="/inspire/cpfs/project/sais-ai-for-science-code/public/conda/miniconda3/bin/python3"

# 日志文件（追加模式）
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_DIR="${PROJECT_ROOT}/run_log"
mkdir -p "$LOG_DIR"
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

# ── 辅助函数 ─────────────────────────────────────────────────────
log() {
    echo -e "$@" | tee -a "$LOG_FILE"
}

log_separator() {
    log "\n────────────────────────────────────────"
    log " [$1] $2"
    log "────────────────────────────────────────"
}

# ═══════════════════════════════════════════════════════════════════
# Step 0: 环境检查
# ═══════════════════════════════════════════════════════════════════
step_env() {
    log_separator "Step 0" "环境检查"

    log "  Python: $($PYTHON --version 2>&1)"
    log "  PyTorch: $($PYTHON -c 'import torch; print(torch.__version__)' 2>&1)"
    log "  CUDA available: $($PYTHON -c 'import torch; print(torch.cuda.is_available())' 2>&1)"

    if $PYTHON -c "import torch; exit(0 if torch.cuda.is_available() else 1)" 2>/dev/null; then
        GPU_NAME=$($PYTHON -c "import torch; print(torch.cuda.get_device_name(0))")
        GPU_COUNT=$($PYTHON -c "import torch; print(torch.cuda.device_count())")
        log "  GPU: ${GPU_NAME} (共 ${GPU_COUNT} 张)"
        # AMP 支持检测
        AMP_OK=$($PYTHON -c "
import torch
try:
    from torch.cuda.amp import autocast
    print('可用')
except Exception:
    print('不可用')
")
        log "  AMP 混合精度: ${AMP_OK}"
    else
        log "  ⚠ 警告: CUDA 不可用，将使用 CPU 训练（速度较慢）"
    fi

    log "  数据文件:"
    log "    训练集: ${PROJECT_ROOT}/data/train.csv ($(wc -l < "${PROJECT_ROOT}/data/train.csv") 行)"
    log "    验证集: ${PROJECT_ROOT}/data/val.csv ($(wc -l < "${PROJECT_ROOT}/data/val.csv") 行)"
    if [ -f "${PROJECT_ROOT}/data/test.csv" ]; then
        log "    测试集: ${PROJECT_ROOT}/data/test.csv ($(wc -l < "${PROJECT_ROOT}/data/test.csv") 行)"
    else
        log "    测试集: (将由 Step 0.5 从 val.csv 拆分)"
    fi
    log ""
}

# ═══════════════════════════════════════════════════════════════════
# Step 0.5: 拆分测试集
# ═══════════════════════════════════════════════════════════════════
step_split_test() {
    log_separator "Step 0.5" "拆分测试集（分层采样）"

    if [ ! -f "${PROJECT_ROOT}/data/test.csv" ]; then
        $PYTHON "${PROJECT_ROOT}/scripts/split_test.py" 2>&1 | tee -a "$LOG_FILE"
        log "  ✓ 测试集已创建: ${PROJECT_ROOT}/data/test.csv"
    else
        log "  ✓ 测试集已存在，跳过拆分"
    fi
    log ""
}

# ═══════════════════════════════════════════════════════════════════
# Step 1: 安装依赖
# ═══════════════════════════════════════════════════════════════════
step_install() {
    log_separator "Step 1" "安装 Python 依赖"

    $PYTHON -m pip install --quiet --upgrade pip \
        >> "$LOG_FILE" 2>&1
    $PYTHON -m pip install --quiet -r "${PROJECT_ROOT}/requirements.txt" \
        >> "$LOG_FILE" 2>&1

    log "  依赖安装完成"
    log ""
}

# ═══════════════════════════════════════════════════════════════════
# Step 2: 训练 Lightweight CNN（GPU 加速 + AMP）
# ═══════════════════════════════════════════════════════════════════
step_train_cnn() {
    log_separator "Step 2" "训练轻量级 CNN（GPU 加速 + AMP 混合精度）"

    # 默认参数：15 个 epoch, batch=64, lr=0.001, AMP 启用
    $PYTHON "${PROJECT_ROOT}/train.py" \
        --model cnn \
        --mode train \
        --epochs 15 \
        --batch-size 64 \
        --lr 0.001 \
        --save-path "${PROJECT_ROOT}/models/mnist_cnn.pth" \
        2>&1 | tee -a "$LOG_FILE"

    log ""
}

# ═══════════════════════════════════════════════════════════════════
# Step 3: 训练 CNN（带数据增强，使用 torchvision transforms）
# ═══════════════════════════════════════════════════════════════════
step_train_cnn_augment() {
    log_separator "Step 3" "训练轻量级 CNN（带数据增强：随机仿射变换）"

    $PYTHON "${PROJECT_ROOT}/train.py" \
        --model cnn \
        --mode train \
        --epochs 15 \
        --batch-size 64 \
        --lr 0.001 \
        --augment \
        --save-path "${PROJECT_ROOT}/models/mnist_cnn_aug.pth" \
        2>&1 | tee -a "$LOG_FILE"

    log ""
}

# ═══════════════════════════════════════════════════════════════════
# Step 4: 运行 Random Forest Baseline（对比）
# ═══════════════════════════════════════════════════════════════════
step_baseline_rf() {
    log_separator "Step 4" "运行 Random Forest Baseline 进行对比"

    $PYTHON "${PROJECT_ROOT}/train.py" \
        --model rf \
        2>&1 | tee -a "$LOG_FILE"

    log ""
}

# ═══════════════════════════════════════════════════════════════════
# Step 5: 验证集评估
# ═══════════════════════════════════════════════════════════════════
step_validate() {
    log_separator "Step 5" "验证集评估（加载最佳模型）"

    $PYTHON "${PROJECT_ROOT}/scripts/evaluate.py" \
        --mode val \
        --load-path "${PROJECT_ROOT}/models/mnist_cnn.pth" \
        --batch-size 64 \
        2>&1 | tee -a "$LOG_FILE"

    log ""
}

# ═══════════════════════════════════════════════════════════════════
# Step 6: 测试集评估（最终评估，仅一次）
# ═══════════════════════════════════════════════════════════════════
step_test() {
    log_separator "Step 6" "测试集评估（最终评估）"

    if [ -f "${PROJECT_ROOT}/data/test.csv" ]; then
        $PYTHON "${PROJECT_ROOT}/scripts/evaluate.py" \
            --mode test \
            --load-path "${PROJECT_ROOT}/models/mnist_cnn.pth" \
            --batch-size 64 \
            2>&1 | tee -a "$LOG_FILE"
    else
        log "  ⚠ 测试集不存在，跳过测试评估"
        log "  请先运行 Step 0.5 (split-test) 创建测试集"
    fi

    log ""
}

# ═══════════════════════════════════════════════════════════════════
# 全流程执行
# ═══════════════════════════════════════════════════════════════════
run_all() {
    log "========================================"
    log "  MNIST Lightweight CNN + GPU 训练流程"
    log "  开始时间: $(date)"
    log "  项目根目录: ${PROJECT_ROOT}"
    log "========================================\n"

    step_env
    step_split_test
    step_install
    step_train_cnn           # Step 2：默认 CNN 训练（AMP + 梯度裁剪 + 早停）
    step_train_cnn_augment   # Step 3：带增强的 CNN 训练
    step_baseline_rf         # Step 4：RF Baseline 对比
    step_validate            # Step 5：验证集评估
    step_test                # Step 6：测试集最终评估

    log "========================================"
    log "  全流程完成！"
    log "  日志文件: ${LOG_FILE}"
    log "  模型文件:"
    log "    ${PROJECT_ROOT}/models/mnist_cnn.pth"
    log "    ${PROJECT_ROOT}/models/mnist_cnn_aug.pth"
    log "  数据文件:"
    log "    ${PROJECT_ROOT}/data/train.csv"
    log "    ${PROJECT_ROOT}/data/val.csv"
    log "    ${PROJECT_ROOT}/data/test.csv"
    log "========================================"
}

# ═══════════════════════════════════════════════════════════════════
# 命令行参数：支持单独执行各个步骤
# ═══════════════════════════════════════════════════════════════════
case "${1:-all}" in
    env)        step_env ;;
    split-test) step_split_test ;;
    install)    step_install ;;
    train)      step_train_cnn ;;
    train-aug)  step_train_cnn_augment ;;
    baseline)   step_baseline_rf ;;
    validate)   step_validate ;;
    test)       step_test ;;
    all|*)      run_all ;;
esac