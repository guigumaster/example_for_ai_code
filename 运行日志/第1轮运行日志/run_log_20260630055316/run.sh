#!/bin/bash
# ============================================================
# MNIST Digit Recognizer — CNN + CUDA 完整流水线
# 项目根目录
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/240eb1c4-c9bc-47b8-afda-3b36d8d6c413/example_for_ai_code/code/bef834ce-7c87-4a52-9cee-cf29413fa607/example_for_ai_code"
# ============================================================

set -e  # 遇到错误即退出
cd "$PROJECT_ROOT"

# --------------- 0. 环境准备 ---------------
echo "========================================"
echo "Step 0: 环境准备"
echo "========================================"
# 建议在虚拟环境中运行，此处可根据实际情况激活环境
# source /path/to/your/venv/bin/activate

# --------------- 1. 安装依赖 ---------------
echo ""
echo "========================================"
echo "Step 1: 安装依赖"
echo "========================================"
pip install -r "$PROJECT_ROOT/requirements.txt" --no-cache-dir

# --------------- 2. 检查 CUDA 可用性 ---------------
echo ""
echo "========================================"
echo "Step 2: 检查 CUDA 可用性"
echo "========================================"
python3 -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA device count: {torch.cuda.device_count()}'); print(f'CUDA device name: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"

# --------------- 3. 训练模型 ---------------
echo ""
echo "========================================"
echo "Step 3: 训练 CNN 模型 (LeNet-5 + CUDA)"
echo "========================================"
# 使用默认配置文件 configs/config.yaml 训练
python3 "$PROJECT_ROOT/train.py" \
    --config "$PROJECT_ROOT/configs/config.yaml" \
    --epochs 15 \
    --batch_size 64 \
    --lr 0.001 \
    --device cuda

# --------------- 4. 高级训练 (可调超参) ---------------
echo ""
echo "========================================"
echo "Step 4: [可选] 不同超参组合训练"
echo "========================================"

# 4a. 更大批次训练 (如果 GPU 显存允许)
echo ""
echo "--- 4a. batch_size=128 ---"
python3 "$PROJECT_ROOT/train.py" \
    --config "$PROJECT_ROOT/configs/config.yaml" \
    --epochs 15 \
    --batch_size 128 \
    --lr 0.001 \
    --device cuda

# 4b. 更多轮次训练
echo ""
echo "--- 4b. epochs=30 ---"
python3 "$PROJECT_ROOT/train.py" \
    --config "$PROJECT_ROOT/configs/config.yaml" \
    --epochs 30 \
    --batch_size 64 \
    --lr 0.001 \
    --device cuda

# 4c. 不同学习率
echo ""
echo "--- 4c. lr=0.0005 ---"
python3 "$PROJECT_ROOT/train.py" \
    --config "$PROJECT_ROOT/configs/config.yaml" \
    --epochs 15 \
    --batch_size 64 \
    --lr 0.0005 \
    --device cuda

# --------------- 5. 最终评估 ---------------
echo ""
echo "========================================"
echo "Step 5: 最终评估"
echo "========================================"
# 使用最佳配置 (默认配置) 进行一次完整评估
python3 "$PROJECT_ROOT/train.py" \
    --config "$PROJECT_ROOT/configs/config.yaml" \
    --epochs 15 \
    --batch_size 64 \
    --lr 0.001 \
    --device cuda

echo ""
echo "========================================"
echo "所有流水线步骤已完成！"
echo "========================================"