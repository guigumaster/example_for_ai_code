#!/bin/bash
# =============================================================================
# MNIST Digit Recognizer — LeNet-5 优化版 CNN + GPU
# 全流程：训练 → 验证 → 测试 (held-out)
#
# 项目根目录（绝对路径）
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/0077bbc1-dff2-48f8-8d51-3da94a692c57/example_for_ai_code/code/5665dffd-c182-4d91-a342-fac8d6bc2f4a/example_for_ai_code"
# =============================================================================

set -e          # 遇到错误立即退出
set -o pipefail # 管道中出错也退出

RUN_LOG_DIR="${PROJECT_ROOT}/run_log"
mkdir -p "${RUN_LOG_DIR}"

echo "========================================================"
echo " MNIST Digit Recognizer — LeNet-5 CNN 优化版 + GPU"
echo " Project Root: ${PROJECT_ROOT}"
echo "========================================================"
echo ""

# -----------------------------------------------------------
# 0. 环境检查
# -----------------------------------------------------------
echo "[Step 0] 检查 Python 与 PyTorch 环境..."
python3 --version

# 检查 PyTorch 是否可用及 CUDA 状态
python3 -c "
import torch
print(f'PyTorch version: {torch.__version__}')
print(f'CUDA available:  {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA version:     {torch.version.cuda}')
    print(f'GPU device:       {torch.cuda.get_device_name(0)}')
    print(f'GPU count:        {torch.cuda.device_count()}')
    # 检查是否支持混合精度
    cap = torch.cuda.get_device_capability(0)
    print(f'GPU compute cap:  {cap[0]}.{cap[1]}')
    if cap[0] >= 7:
        print(f'AMP support:      Yes (compute >= 7.0)')
    else:
        print(f'AMP support:      No (compute < 7.0)')
"
echo ""

# -----------------------------------------------------------
# 1. 安装依赖
# -----------------------------------------------------------
echo "[Step 1] 安装项目依赖..."
cd "${PROJECT_ROOT}"
pip install -r requirements.txt --quiet
echo "依赖安装完成。"
echo ""

# -----------------------------------------------------------
# 2. 训练 + 验证 + 测试全流程
# -----------------------------------------------------------
echo "[Step 2] 开始训练/验证/测试全流程..."
echo ""

# 使用绝对路径调用训练脚本
python3 "${PROJECT_ROOT}/train.py" 2>&1 | tee "${RUN_LOG_DIR}/training_output.log"

echo ""
echo "训练/验证/测试完成，日志已保存至: ${RUN_LOG_DIR}/training_output.log"
echo ""

# -----------------------------------------------------------
# 3. 独立验证（加载保存的模型，重新评估验证集）
# -----------------------------------------------------------
echo "[Step 3] 独立验证保存的模型..."
echo ""

python3 -c "
import sys
sys.path.insert(0, '${PROJECT_ROOT}')
import torch
import numpy as np
from src.data import load_and_split_data
from src.models import LeNet5
from src.utils import print_evaluation_results
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载并拆分数据
X_train, y_train, X_val, y_val, X_test, y_test = load_and_split_data(
    '${PROJECT_ROOT}/data/train.csv',
    '${PROJECT_ROOT}/data/val.csv',
    test_size=0.5,
    normalize=True,
    random_state=42,
)

# 加载保存的模型
checkpoint = torch.load('${PROJECT_ROOT}/output/models/lenet5_mnist.pth',
                         map_location=device)
model = LeNet5(num_classes=10).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f'  加载的模型: 验证集准确率={checkpoint[\"val_accuracy\"]:.2f}%, '
      f'测试集准确率={checkpoint[\"test_accuracy\"]:.2f}%')
print(f'  训练轮数:    {checkpoint[\"epochs_trained\"]}')
print(f'  训练耗时:    {checkpoint[\"training_time\"]:.2f}s')
print()

def evaluate_split(model, X, y, name):
    X_tensor = torch.tensor(X.reshape(-1, 1, 28, 28), dtype=torch.float32).to(device)
    with torch.no_grad():
        outputs = model(X_tensor)
        _, predicted = torch.max(outputs, 1)
    y_pred = predicted.cpu().numpy()
    acc = accuracy_score(y, y_pred)
    print(f'{name} 准确率: {acc:.4f} ({100*acc:.2f}%)')
    print(f'分类报告 ({name}):')
    print(classification_report(y, y_pred, digits=4))
    print(f'混淆矩阵 ({name}):')
    print(confusion_matrix(y, y_pred))
    print()

# 分别评估三个数据集
evaluate_split(model, X_train, y_train, '训练集')
evaluate_split(model, X_val, y_val, '验证集')
evaluate_split(model, X_test, y_test, '测试集(held-out)')
" 2>&1 | tee "${RUN_LOG_DIR}/validation_output.log"

echo ""
echo "独立验证完成，日志已保存至: ${RUN_LOG_DIR}/validation_output.log"
echo ""

# -----------------------------------------------------------
# 4. （可选）预测测试集并生成提交文件
# -----------------------------------------------------------
if [ -f "${PROJECT_ROOT}/data/test.csv" ]; then
    echo "[Step 4] 预测测试集并生成提交文件..."
    echo ""

    python3 -c "
import sys
sys.path.insert(0, '${PROJECT_ROOT}')
import torch
import numpy as np
import pandas as pd
from src.models import LeNet5

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载测试数据
df_test = pd.read_csv('${PROJECT_ROOT}/data/test.csv')
X_test = df_test.values.astype(np.float32) / 255.0

# 加载模型
checkpoint = torch.load('${PROJECT_ROOT}/output/models/lenet5_mnist.pth',
                         map_location=device)
model = LeNet5(num_classes=10).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 推理 (支持批量预测)
batch_size = 256
n_samples = len(X_test)
all_preds = []
for i in range(0, n_samples, batch_size):
    batch = X_test[i:i+batch_size]
    X_tensor = torch.tensor(batch.reshape(-1, 1, 28, 28), dtype=torch.float32).to(device)
    with torch.no_grad():
        outputs = model(X_tensor)
        _, predicted = torch.max(outputs, 1)
    all_preds.append(predicted.cpu().numpy())

y_pred = np.concatenate(all_preds)

# 生成提交文件
submission = pd.DataFrame({
    'ImageId': np.arange(1, len(y_pred) + 1),
    'Label': y_pred
})
submission.to_csv('${PROJECT_ROOT}/output/submission.csv', index=False)
print(f'提交文件已生成: {PROJECT_ROOT}/output/submission.csv')
print(submission.head(10))
" 2>&1 | tee "${RUN_LOG_DIR}/submission_output.log"

    echo ""
    echo "测试推理完成，提交文件已保存至: ${PROJECT_ROOT}/output/submission.csv"
else
    echo "[Step 4] 跳过测试推理 (未发现 data/test.csv)"
fi

echo ""
echo "========================================================"
echo " 全部流程执行完毕！"
echo "========================================================"
echo " 模型权重:   ${PROJECT_ROOT}/output/models/lenet5_mnist.pth"
echo " 训练日志:   ${RUN_LOG_DIR}/training_output.log"
echo " 验证日志:   ${RUN_LOG_DIR}/validation_output.log"
echo "========================================================"
echo ""
echo "优化特性一览:"
echo "  ✅ 数据增强 (随机仿射变换)"
echo "  ✅ 混合精度训练 (AMP)"
echo "  ✅ ReLU + BatchNorm (更快收敛)"
echo "  ✅ Dropout 正则化 (防过拟合)"
echo "  ✅ ReduceLROnPlateau 自适应学习率"
echo "  ✅ Early Stopping 早停机制"
echo "  ✅ 训练/验证/测试 三阶段全流程"
echo "========================================================"