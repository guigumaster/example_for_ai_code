#!/bin/bash
# =============================================================================
# MNIST Digit Recognizer — LeNet-5 CNN with GPU 训练/验证/测试脚本
#
# 项目根目录（绝对路径）
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/0077bbc1-dff2-48f8-8d51-3da94a692c57/example_for_ai_code/code/5665dffd-c182-4d91-a342-fac8d6bc2f4a/example_for_ai_code"
# =============================================================================

set -e          # 遇到错误立即退出
set -o pipefail # 管道中出错也退出

echo "========================================================"
echo " MNIST Digit Recognizer — LeNet-5 CNN with GPU"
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
# 2. 训练 LeNet-5 模型 (GPU 加速)
# -----------------------------------------------------------
echo "[Step 2] 开始训练 LeNet-5 CNN..."
cd "${PROJECT_ROOT}"

# 训练脚本会输出到 stdout 并自动保存模型到 output/models/lenet5_mnist.pth
# 使用 timeout 避免卡死 (可选: 3600s = 1h)
# timeout 3600 python3 train.py | tee run_log/training_output.log
python3 train.py | tee run_log/training_output.log

echo ""
echo "训练完成，日志已保存至: ${PROJECT_ROOT}/run_log/training_output.log"
echo ""

# -----------------------------------------------------------
# 3. 验证模型 (重新加载保存的权重并评估验证集)
# -----------------------------------------------------------
echo "[Step 3] 验证保存的模型..."
cd "${PROJECT_ROOT}"

python3 -c "
import sys
sys.path.insert(0, '${PROJECT_ROOT}')
import torch
import numpy as np
from src.data import load_mnist_data
from src.models import LeNet5
from src.utils import print_evaluation_results

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 加载验证数据
_, _, X_val, y_val = load_mnist_data(
    '${PROJECT_ROOT}/data/train.csv',
    '${PROJECT_ROOT}/data/val.csv',
    normalize=True
)

# 加载模型权重
model = LeNet5(num_classes=10).to(device)
state_dict = torch.load('${PROJECT_ROOT}/output/models/lenet5_mnist.pth',
                         map_location=device)
model.load_state_dict(state_dict)
model.eval()

# 推理
X_tensor = torch.tensor(X_val.reshape(-1, 1, 28, 28), dtype=torch.float32).to(device)
with torch.no_grad():
    outputs = model(X_tensor)
    _, predicted = torch.max(outputs, 1)
y_pred = predicted.cpu().numpy()

# 评估
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
acc = accuracy_score(y_val, y_pred)
print(f'\\n验证集准确率: {acc:.4f} ({100*acc:.2f}%)')
print('\\n分类报告:')
print(classification_report(y_val, y_pred))
print('\\n混淆矩阵:')
print(confusion_matrix(y_val, y_pred))
" | tee run_log/validation_output.log

echo ""
echo "验证完成，日志已保存至: ${PROJECT_ROOT}/run_log/validation_output.log"
echo ""

# -----------------------------------------------------------
# 4. （可选）预测测试集并生成提交文件
# -----------------------------------------------------------
# 如果存在 test.csv，则执行推理并生成 submission.csv
if [ -f "${PROJECT_ROOT}/data/test.csv" ]; then
    echo "[Step 4] 预测测试集并生成提交文件..."
    cd "${PROJECT_ROOT}"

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
model = LeNet5(num_classes=10).to(device)
state_dict = torch.load('${PROJECT_ROOT}/output/models/lenet5_mnist.pth',
                         map_location=device)
model.load_state_dict(state_dict)
model.eval()

# 推理
X_tensor = torch.tensor(X_test.reshape(-1, 1, 28, 28), dtype=torch.float32).to(device)
with torch.no_grad():
    outputs = model(X_tensor)
    _, predicted = torch.max(outputs, 1)

# 生成提交文件
submission = pd.DataFrame({
    'ImageId': np.arange(1, len(predicted) + 1),
    'Label': predicted.cpu().numpy()
})
submission.to_csv('${PROJECT_ROOT}/output/submission.csv', index=False)
print(f'提交文件已生成: {PROJECT_ROOT}/output/submission.csv')
print(submission.head(10))
" | tee run_log/submission_output.log

    echo ""
    echo "测试完成，提交文件已保存至: ${PROJECT_ROOT}/output/submission.csv"
else
    echo "[Step 4] 跳过测试推理 (未发现 data/test.csv)"
fi

echo ""
echo "========================================================"
echo " 全部流程执行完毕！"
echo "========================================================"
echo " 模型权重:   ${PROJECT_ROOT}/output/models/lenet5_mnist.pth"
echo " 训练日志:   ${PROJECT_ROOT}/run_log/training_output.log"
echo " 验证日志:   ${PROJECT_ROOT}/run_log/validation_output.log"
echo "========================================================"