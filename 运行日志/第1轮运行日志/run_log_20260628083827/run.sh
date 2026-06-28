#!/bin/bash
# ============================================================
# MNIST Digit Recognizer - LeNet-5 CNN 训练与评估脚本
# 项目根目录 (绝对路径)
# ============================================================
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/ce3dea70-fdbc-4da1-9bed-df37a023cd23/example_for_ai_code/code/e0869a65-b435-4901-b8a3-d2100c4563df/example_for_ai_code"

cd "$PROJECT_ROOT" || { echo "ERROR: Cannot access project root: $PROJECT_ROOT"; exit 1; }

echo "============================================================"
echo " MNIST Digit Recognizer - LeNet-5 CNN Pipeline"
echo " Project Root: $PROJECT_ROOT"
echo "============================================================"

# ---------- 阶段 1: 环境准备 ----------
echo ""
echo "[Stage 1] Setting up Python environment..."
echo "----------------------------------------"

# 检查 Python 是否可用
python3 --version || { echo "ERROR: python3 not found"; exit 1; }

# 安装/更新依赖
echo "Installing dependencies..."
pip install -r "$PROJECT_ROOT/requirements.txt" -q 2>&1 | tail -5
echo "Dependencies installed."

# ---------- 数据说明 ----------
echo ""
echo "[Data Info] Training data: $PROJECT_ROOT/data/train.csv"
echo "            Validation data: $PROJECT_ROOT/data/val.csv"

TRAIN_LINES=$(wc -l < "$PROJECT_ROOT/data/train.csv")
VAL_LINES=$(wc -l < "$PROJECT_ROOT/data/val.csv")
echo "            Train samples: $((TRAIN_LINES - 1))"
echo "            Val samples:   $((VAL_LINES - 1))"

# ---------- 阶段 2: 训练 CNN 模型 ----------
echo ""
echo "[Stage 2] Training LeNet-5 CNN..."
echo "----------------------------------------"
echo "Parameters:"
echo "  - Architecture: LeNet-5 (Conv1→Pool→Conv2→Pool→FC120→FC84→FC10)"
echo "  - Optimizer: Adam (lr=0.001)"
echo "  - Loss: CrossEntropyLoss"
echo "  - Batch Size: 64"
echo "  - Epochs: 15"
echo "  - Dropout: 0.5"
echo "  - Input: 28x28x1 (reshape from 784 pixels)"
echo "----------------------------------------"

# 创建输出目录
mkdir -p "$PROJECT_ROOT/outputs"
mkdir -p "$PROJECT_ROOT/logs"

# 记录开始时间
START_TIME=$(date +%s)

# 执行训练 (使用绝对路径)
python3 "$PROJECT_ROOT/train.py" 2>&1 | tee "$PROJECT_ROOT/logs/train_$(date +%Y%m%d_%H%M%S).log"

TRAIN_EXIT_CODE=${PIPESTATUS[0]}

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

if [ $TRAIN_EXIT_CODE -ne 0 ]; then
    echo ""
    echo "ERROR: Training failed with exit code $TRAIN_EXIT_CODE"
    exit $TRAIN_EXIT_CODE
fi

echo ""
echo "Training completed in ${DURATION}s"
echo "Log saved to $PROJECT_ROOT/logs/"

# ---------- 阶段 3: 验证集评估 ----------
echo ""
echo "[Stage 3] Validation Evaluation..."
echo "----------------------------------------"
echo "Running independent validation evaluation..."
echo ""

# 使用独立的评估脚本进行验证（使用绝对路径）
python3 "$PROJECT_ROOT/scripts/evaluate.py" 2>&1 | tee -a "$PROJECT_ROOT/logs/evaluate_$(date +%Y%m%d_%H%M%S).log"

EVAL_EXIT_CODE=${PIPESTATUS[0]}
if [ $EVAL_EXIT_CODE -ne 0 ]; then
    echo ""
    echo "ERROR: Evaluation failed with exit code $EVAL_EXIT_CODE"
    exit $EVAL_EXIT_CODE
fi

echo ""
echo "Validation evaluation completed."

# ---------- 阶段 4: 查看训练结果 ----------
echo ""
echo "[Stage 4] Training Summary..."
echo "----------------------------------------"

# 检查是否有保存的模型
if [ -f "$PROJECT_ROOT/outputs/lenet5_mnist.pth" ]; then
    MODEL_SIZE=$(du -h "$PROJECT_ROOT/outputs/lenet5_mnist.pth" | cut -f1)
    echo "Model saved: $PROJECT_ROOT/outputs/lenet5_mnist.pth ($MODEL_SIZE)"
else
    echo "Warning: Model file not found at $PROJECT_ROOT/outputs/lenet5_mnist.pth"
fi

# 从日志提取最终验证准确率
LOG_FILE=$(ls -t "$PROJECT_ROOT/logs/"*.log 2>/dev/null | head -1)
if [ -n "$LOG_FILE" ]; then
    FINAL_ACC=$(grep "Accuracy:" "$LOG_FILE" | tail -1)
    echo "Final Result: $FINAL_ACC"
fi

echo ""
echo "============================================================"
echo " Pipeline Complete!"
echo "============================================================"
echo ""
echo "Output files:"
echo "  - Trained model:  $PROJECT_ROOT/outputs/lenet5_mnist.pth"
echo "  - Training log:   $PROJECT_ROOT/logs/"
echo "  - Evaluation log: $PROJECT_ROOT/logs/"
echo ""
echo "To run evaluation again:"
echo "  python3 $PROJECT_ROOT/scripts/evaluate.py"
echo ""

exit 0