#!/bin/bash
# ============================================================================
# MNIST Digit Recognizer — 基于 LeNet-5 CNN + PyTorch CUDA GPU 加速
# 训练 / 验证 / 测试 / 基线对比 完整 Shell 执行方案
# ============================================================================
# 项目根目录 (绝对路径)
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/cc39d0b3-aa1d-43ff-a03a-9f8fdc185f8d/example_for_ai_code/code/30f3138f-6a38-4f11-baf8-5cf313d0c941/example_for_ai_code"

# 日志目录
LOG_DIR="${PROJECT_ROOT}/run_log"
MODEL_DIR="${PROJECT_ROOT}/models"

# 时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/train_cnn_${TIMESTAMP}.log"

echo "========================================================"
echo "  MNIST Digit Recognizer — Pipeline"
echo "  Project Root : ${PROJECT_ROOT}"
echo "  Log File     : ${LOG_FILE}"
echo "========================================================"

mkdir -p "${MODEL_DIR}" "${LOG_DIR}"

# ============================================================================
# 阶段 1: 环境准备
# ============================================================================
echo ""
echo "========================================================"
echo "  Stage 1: Environment Setup"
echo "========================================================"
cd "${PROJECT_ROOT}"

# 1.1 检查 Python 和 PyTorch 环境
echo "[1.1] Checking Python environment..."
python3 --version
pip3 --version

# 1.2 安装依赖
echo "[1.2] Installing dependencies..."
pip3 install -r "${PROJECT_ROOT}/requirements.txt" 2>&1 | tail -5

# 1.3 检查 CUDA 可用性
echo "[1.3] Checking CUDA availability..."
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available:  {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version:     {torch.version.cuda}')
    print(f'GPU count:        {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
else:
    print('  WARNING: CUDA not available — training will be slow on CPU!')
"

# ============================================================================
# 阶段 2: LeNet-5 CNN 训练 (主方案, GPU 加速)
# ============================================================================
echo ""
echo "========================================================"
echo "  Stage 2: LeNet-5 CNN Training (GPU Accelerated)"
echo "========================================================"
echo "  Command: python3 ${PROJECT_ROOT}/train.py --epochs 20 --batch-size 64"
echo "========================================================"

python3 "${PROJECT_ROOT}/train.py" \
    --epochs 20 \
    --batch-size 64 \
    2>&1 | tee "${LOG_FILE}"

# 检查训练是否成功
if [ $? -ne 0 ]; then
    echo "[ERROR] CNN training failed! Check log: ${LOG_FILE}"
    exit 1
fi
echo "[DONE] CNN training completed."

# ============================================================================
# 阶段 3: 模型评估 (验证集)
# ============================================================================
echo ""
echo "========================================================"
echo "  Stage 3: Model Evaluation on Validation Set"
echo "========================================================"
echo "  Command: python3 ${PROJECT_ROOT}/evaluate.py"
echo "========================================================"

python3 "${PROJECT_ROOT}/evaluate.py" \
    --model-path "${MODEL_DIR}/lenet5_mnist.pth" \
    2>&1 | tee -a "${LOG_FILE}"

if [ $? -ne 0 ]; then
    echo "[ERROR] Evaluation failed!"
    exit 1
fi
echo "[DONE] Evaluation completed."

# ============================================================================
# 阶段 4: Random Forest 基线对比
# ============================================================================
echo ""
echo "========================================================"
echo "  Stage 4: Random Forest Baseline Comparison"
echo "========================================================"
echo "  Command: python3 ${PROJECT_ROOT}/train.py --baseline"
echo "========================================================"

python3 "${PROJECT_ROOT}/train.py" \
    --baseline \
    2>&1 | tee -a "${LOG_FILE}"

if [ $? -ne 0 ]; then
    echo "[ERROR] Baseline training failed!"
    exit 1
fi
echo "[DONE] Baseline completed."

# ============================================================================
# 阶段 5: 结果摘要
# ============================================================================
echo ""
echo "========================================================"
echo "  Stage 5: Results Summary"
echo "========================================================"
echo ""
echo "  Model comparison saved in: ${LOG_FILE}"
echo "  Trained model:             ${MODEL_DIR}/lenet5_mnist.pth"
echo ""
echo "  Expected performance:"
echo "    ┌──────────────────────┬──────────────┬──────────────┐"
echo "    │ Model                │ Accuracy     │ Training Time│"
echo "    ├──────────────────────┼──────────────┼──────────────┤"
echo "    │ Random Forest (base) │ ~96.36%      │ ~2.6s        │"
echo "    │ LeNet-5 CNN (GPU)    │ ~99.2%+      │ ~30-60s      │"
echo "    └──────────────────────┴──────────────┴──────────────┘"
echo ""
echo "========================================================"
echo "  Pipeline Completed Successfully!"
echo "========================================================"

# ============================================================================
# 可选命令 (用户可以手动运行):
# ============================================================================
# 
# 1. 自定义训练:
#    python3 ${PROJECT_ROOT}/train.py --epochs 30 --batch-size 128 --lr 0.0005
#
# 2. 仅运行基线:
#    python3 ${PROJECT_ROOT}/train.py --baseline
#
# 3. 单独评估已训练模型:
#    python3 ${PROJECT_ROOT}/evaluate.py --model-path ${PROJECT_ROOT}/models/lenet5_mnist.pth
#
# 4. CPU 训练 (无 GPU):
#    python3 ${PROJECT_ROOT}/train.py --no-cuda
#
# 5. 查看详细 GPU 信息:
#    python3 -c "import torch; print(torch.cuda.get_device_properties(0))"
# ============================================================================