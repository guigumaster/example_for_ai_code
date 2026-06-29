#!/bin/bash
# ============================================================
# MNIST Digit Recognizer - 基于LeNet-5架构的CNN + GPU加速方案
# 执行脚本
# ============================================================
# 项目根目录（绝对路径）
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/dde49cba-8364-4377-8836-081f8bfd586d/example_for_ai_code/code/f7f3a537-b980-4468-bf11-4976a7d51e60/example_for_ai_code"

# 日志目录
LOG_DIR="${PROJECT_ROOT}/run_log"

# 创建日志和模型目录
mkdir -p "${LOG_DIR}"
mkdir -p "${PROJECT_ROOT}/models"

# 时间戳
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/train_${TIMESTAMP}.log"

echo "============================================"
echo " MNIST Digit Recognizer - CNN + GPU 方案"
echo "============================================"
echo "项目根目录: ${PROJECT_ROOT}"
echo "日志文件: ${LOG_FILE}"
echo "开始时间: $(date)"
echo ""

# ==================== 步骤1：环境检查 ====================
echo "--------------------------------------------"
echo "[Step 1/5] 检查运行环境"
echo "--------------------------------------------"

# Python版本
echo "Python版本:"
python3 --version 2>&1 | tee -a "${LOG_FILE}"

# 检查PyTorch和CUDA可用性
echo ""
echo "PyTorch CUDA检查:"
python3 -c "
import torch
print(f'PyTorch版本: {torch.__version__}')
print(f'CUDA可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA版本: {torch.version.cuda}')
    print(f'GPU数量: {torch.cuda.device_count()}')
    for i in range(torch.cuda.device_count()):
        print(f'  GPU {i}: {torch.cuda.get_device_name(i)}')
        print(f'  显存: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB')
else:
    print('警告: CUDA不可用，将使用CPU训练（速度较慢）')
" 2>&1 | tee -a "${LOG_FILE}"

# ==================== 步骤2：安装依赖 ====================
echo ""
echo "--------------------------------------------"
echo "[Step 2/5] 安装项目依赖"
echo "--------------------------------------------"
pip install -r "${PROJECT_ROOT}/requirements.txt" 2>&1 | tee -a "${LOG_FILE}"
echo "依赖安装完成"

# ==================== 步骤3：(可选) Baseline Random Forest ====================
echo ""
echo "--------------------------------------------"
echo "[Step 3/5] (可选) 训练Random Forest Baseline"
echo "--------------------------------------------"
echo "运行Baseline用于对比..."
cd "${PROJECT_ROOT}"

python3 "${PROJECT_ROOT}/train.py" \
    --model random_forest \
    2>&1 | tee -a "${LOG_FILE}"

echo "Baseline训练完成（结果见上方）"

# ==================== 步骤4：训练CNN模型（核心） ====================
echo ""
echo "--------------------------------------------"
echo "[Step 4/5] 训练LeNet-5 CNN模型（GPU加速）"
echo "--------------------------------------------"

# 默认参数训练（20 epochs, batch_size=64）
echo ">>> 训练CNN模型..."
cd "${PROJECT_ROOT}"

python3 "${PROJECT_ROOT}/train.py" \
    --model cnn \
    --epochs 20 \
    --batch-size 64 \
    2>&1 | tee -a "${LOG_FILE}"

TRAIN_EXIT_CODE=$?
if [ ${TRAIN_EXIT_CODE} -ne 0 ]; then
    echo "错误: CNN训练失败 (exit code: ${TRAIN_EXIT_CODE})"
    exit 1
fi

echo ""
echo "CNN模型训练完成！"

# ==================== 步骤5：模型验证与结果汇总 ====================
echo ""
echo "--------------------------------------------"
echo "[Step 5/5] 模型验证与结果汇总"
echo "--------------------------------------------"

# 检查模型文件
MODEL_PATH="${PROJECT_ROOT}/models/lenet5_mnist.pth"
if [ -f "${MODEL_PATH}" ]; then
    MODEL_SIZE=$(du -h "${MODEL_PATH}" | cut -f1)
    echo "模型文件: ${MODEL_PATH}"
    echo "模型大小: ${MODEL_SIZE}"
else
    echo "警告: 模型文件未找到 - ${MODEL_PATH}"
fi

# 输出训练日志摘要
echo ""
echo "========== 训练日志摘要 =========="
echo "日志文件: ${LOG_FILE}"
echo ""
echo "训练配置:"
echo "  - 模型: LeNet-5 风格CNN"
echo "  - 优化器: Adam (lr=0.001)"
echo "  - Dropout: 0.5"
echo "  - 数据增强: 随机旋转(±10°) + 随机平移(±10%)"
echo "  - Batch Size: 64"
echo "  - Epochs: 20"
echo "  - 学习率调度: ReduceLROnPlateau"
echo ""
echo "预期结果:"
echo "  - Baseline (Random Forest): ~96.36%"
echo "  - CNN + GPU (本方案):  99.2% ~ 99.5%"
echo ""
echo "完成时间: $(date)"
echo "===================================="

# ==================== 可选扩展训练 ====================
# 如需更高精度，可以取消注释以下命令进行更长时间训练
# echo ""
# echo ">>> [可选] 长时间训练（40 epochs, 预期99.4%+）"
# python3 "${PROJECT_ROOT}/train.py" \
#     --model cnn \
#     --epochs 40 \
#     --batch-size 64 \
#     2>&1 | tee -a "${LOG_DIR}/train_long_${TIMESTAMP}.log"