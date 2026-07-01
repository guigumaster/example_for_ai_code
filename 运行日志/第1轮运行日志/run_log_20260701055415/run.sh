#!/bin/bash
# =============================================================================
# MNIST Digit Recognizer — PyTorch CNN + GPU 训练与评估脚本
# 基于 PyTorch CNN + GPU 加速的端到端手写数字识别模型
# 方案：轻量级卷积神经网络（LeNet-5 风格）+ CUDA 加速 + 混合精度 + 数据增强
# =============================================================================

set -e  # 遇到错误即退出

# -------------------- 项目根目录（绝对路径）--------------------
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/51e4cda3-5e14-4abd-aa8c-a1f5fbd3543d/example_for_ai_code/code/8d6e2ded-652a-4019-b71b-447d668b9a35/example_for_ai_code"

cd "$PROJECT_ROOT"

echo "========================================================"
echo " MNIST Digit Recognizer — CNN + GPU"
echo " 项目根目录: $PROJECT_ROOT"
echo "========================================================"
echo ""

# -------------------- 1. 环境检测 --------------------
echo "[Step 1/6] 检测环境..."

# Python
PYTHON=$(command -v python3 || command -v python)
if [ -z "$PYTHON" ]; then
    echo "ERROR: Python 未找到，请安装 Python >= 3.8"
    exit 1
fi
echo "  Python: $($PYTHON --version)"

# CUDA 可用性检测
CUDA_AVAILABLE=$($PYTHON -c "import torch; print(torch.cuda.is_available())" 2>/dev/null || echo "False")
echo "  CUDA available: $CUDA_AVAILABLE"

if [ "$CUDA_AVAILABLE" = "True" ]; then
    GPU_COUNT=$($PYTHON -c "import torch; print(torch.cuda.device_count())")
    GPU_NAME=$($PYTHON -c "import torch; print(torch.cuda.get_device_name(0))")
    echo "  GPU count: $GPU_COUNT"
    echo "  GPU model: $GPU_NAME"
fi
echo ""

# -------------------- 2. 安装依赖 --------------------
echo "[Step 2/6] 安装项目依赖..."
$PYTHON -m pip install --quiet --upgrade pip
$PYTHON -m pip install --quiet -r "$PROJECT_ROOT/requirements.txt"
echo "  依赖安装完成"
echo ""

# -------------------- 3. 创建输出目录 --------------------
echo "[Step 3/6] 创建输出目录..."
mkdir -p "$PROJECT_ROOT/outputs"
mkdir -p "$PROJECT_ROOT/logs"
echo "  输出目录: $PROJECT_ROOT/outputs/"
echo "  日志目录: $PROJECT_ROOT/logs/"
echo ""

# -------------------- 4. 训练模型（CNN + GPU） --------------------
echo "[Step 4/6] 开始训练 CNN 模型..."
echo "  配置: configs/config.yaml"
echo ""

TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
TRAIN_LOG="$PROJECT_ROOT/logs/train_${TIMESTAMP}.log"

# 使用默认配置训练
# 如需自定义参数，可追加 --epochs N --batch-size N --lr LR 等
$PYTHON "$PROJECT_ROOT/train.py" \
    --config "$PROJECT_ROOT/configs/config.yaml" \
    --save-model "$PROJECT_ROOT/outputs/mnist_cnn_best.pth" \
    2>&1 | tee "$TRAIN_LOG"

echo ""
echo "  训练日志已保存: $TRAIN_LOG"
echo ""

# -------------------- 5. 验证评估 --------------------
echo "[Step 5/6] 验证评估（从 checkpoint 加载最佳模型）..."

# 重新运行训练脚本的评估模式（训练完成后自动输出评估结果）
# 也可以直接编写 eval.py 脚本进行独立评估
echo "  最佳模型路径: $PROJECT_ROOT/outputs/mnist_cnn_best.pth"
echo ""

# 从训练日志中提取最佳准确率
BEST_ACC=$(grep "Best val accuracy" "$TRAIN_LOG" | tail -1 | awk '{print $NF}')
echo "  最佳验证准确率: $BEST_ACC"
echo ""

# -------------------- 6. 生成结果摘要 --------------------
echo "[Step 6/6] 生成训练结果摘要..."
echo ""
echo "========================================================"
echo " 训练结果摘要"
echo "========================================================"
echo "  时间戳:       $TIMESTAMP"
echo "  模型:         CNN (LeNet-5 风格)"
echo "  验证准确率:   $BEST_ACC"
echo "  模型文件:     $PROJECT_ROOT/outputs/mnist_cnn_best.pth"
echo "  训练日志:     $TRAIN_LOG"
echo "========================================================"

# 将最佳准确率写入独立文件
echo "$BEST_ACC" > "$PROJECT_ROOT/outputs/best_accuracy.txt"

echo ""
echo "训练流程全部完成！"