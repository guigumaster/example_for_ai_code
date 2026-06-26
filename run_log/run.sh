#!/bin/bash
# ============================================================
# MNIST Digit Recognizer — LeNet-5 CNN + GPU 训练/验证/测试脚本
# 项目根目录（使用绝对路径）
# ============================================================

set -e

PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/a3f3e262-33b7-44fd-9bdf-0d17d16dda58/example_for_ai_code/code/0639bd48-b41b-4856-b7e1-ef93721c1789/example_for_ai_code"

# ── 0. 环境准备 ──────────────────────────────────────────────
echo ""
echo "============================================"
echo " [Step 0] 环境准备"
echo "============================================"

echo "  PROJECT_ROOT = ${PROJECT_ROOT}"

# 检查 GPU 是否可用
echo "  GPU 状态:"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader 2>/dev/null || echo "  [WARNING] 未检测到 NVIDIA GPU"

# 检查 Python 和 PyTorch
python3 -c "
import torch
print(f'  PyTorch: {torch.__version__}')
print(f'  CUDA 可用: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'  GPU: {torch.cuda.get_device_name(0)}')
    props = torch.cuda.get_device_properties(0)
    # PyTorch 2.6+ 使用 total_memory, 旧版使用 total_mem
    total_mem = getattr(props, 'total_memory', getattr(props, 'total_mem', None))
    if total_mem:
        print(f'  显存: {total_mem / 1024**3:.1f} GB')
    print(f'  CUDA 计算能力: {props.major}.{props.minor}')
"

# ── 1. 安装依赖 ─────────────────────────────────────────────
echo ""
echo "============================================"
echo " [Step 1] 安装项目依赖"
echo "============================================"

cd "${PROJECT_ROOT}"
export PROJECT_ROOT

# 检查关键依赖是否已安装，按需安装缺失的包
echo "  检查依赖..."
MISSING=""
python3 -c "import torch" 2>/dev/null || MISSING="$MISSING torch"
python3 -c "import sklearn" 2>/dev/null || MISSING="$MISSING scikit-learn"
python3 -c "import pandas" 2>/dev/null || MISSING="$MISSING pandas"
python3 -c "import yaml" 2>/dev/null || MISSING="$MISSING pyyaml"
python3 -c "import numpy" 2>/dev/null || MISSING="$MISSING numpy"
python3 -c "import torchvision" 2>/dev/null || MISSING="$MISSING torchvision"

if [ -n "$MISSING" ]; then
    echo "  安装缺失依赖:$MISSING"
    pip install $MISSING -q
else
    echo "  所有依赖已就绪，跳过安装"
fi
echo "  依赖检查完成"

# ── 2. 数据验证 ─────────────────────────────────────────────
echo ""
echo "============================================"
echo " [Step 2] 数据验证"
echo "============================================"

export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"
python3 << EOF
import pandas as pd
import os

root = os.environ['PROJECT_ROOT']
train_path = os.path.join(root, 'data', 'train.csv')
val_path = os.path.join(root, 'data', 'val.csv')

df_train = pd.read_csv(train_path)
df_val = pd.read_csv(val_path)

print(f"  训练集: {len(df_train)} samples")
print(f"  验证集: {len(df_val)} samples")
print(f"\n  训练集标签分布:")
print(df_train['label'].value_counts().sort_index().to_string())
print(f"\n  验证集标签分布:")
print(df_val['label'].value_counts().sort_index().to_string())
EOF

# ── 3. 训练模型 ─────────────────────────────────────────────
echo ""
echo "============================================"
echo " [Step 3] 训练 LeNet-5 CNN (GPU + 混合精度)"
echo "============================================"

cd "${PROJECT_ROOT}"
mkdir -p "${PROJECT_ROOT}/checkpoints"

python3 "${PROJECT_ROOT}/train.py" 2>&1 | tee "${PROJECT_ROOT}/run_log/training_output.log"

echo ""
echo "  [OK] 训练完成，日志已保存至 run_log/training_output.log"

# ── 4. 验证评估 ─────────────────────────────────────────────
echo ""
echo "============================================"
echo " [Step 4] 最终验证评估"
echo "============================================"

python3 << EOF
import os, sys
root = os.environ['PROJECT_ROOT']
sys.path.insert(0, root)

import torch
import numpy as np
from src.models import LeNet5
from src.data import get_mnist_dataloaders
from sklearn.metrics import accuracy_score, classification_report, f1_score

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"  评估设备: {device}")

# 加载模型
model = LeNet5(num_classes=10).to(device)
model_path = os.path.join(root, 'checkpoints', 'lenet5_mnist.pth')

if not os.path.exists(model_path):
    print(f"  [WARNING] 未找到模型文件 {model_path}，跳过评估")
    sys.exit(0)

state_dict = torch.load(model_path, map_location=device)
model.load_state_dict(state_dict)
print(f"  模型已加载: {model_path}")

# 加载验证集
_, val_loader = get_mnist_dataloaders(
    train_csv=os.path.join(root, 'data', 'train.csv'),
    val_csv=os.path.join(root, 'data', 'val.csv'),
    batch_size=128,
    num_workers=4,
    pin_memory=True
)

# 评估
model.eval()
all_preds, all_labels = [], []
with torch.no_grad():
    for images, labels in val_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, preds = torch.max(outputs, 1)
        all_preds.append(preds.cpu())
        all_labels.append(labels.cpu())

y_pred = torch.cat(all_preds).numpy()
y_true = torch.cat(all_labels).numpy()
acc = accuracy_score(y_true, y_pred)
f1_per_class = f1_score(y_true, y_pred, average=None)

print(f"\n  验证准确率: {acc:.4f} ({acc*100:.2f}%)")
print(f"  各类别 F1: {[f'{i}:{f1:.4f}' for i, f1 in enumerate(f1_per_class)]}")
print(f"  最低 F1 类别 (数字 {np.argmin(f1_per_class)}): {np.min(f1_per_class):.4f}")
print(f"  平均 F1 (macro): {np.mean(f1_per_class):.4f}")
print("\n分类报告:")
print(classification_report(y_true, y_pred))
EOF

# ── 5. 结果汇总 ─────────────────────────────────────────────
echo ""
echo "============================================"
echo " [Step 5] 结果汇总"
echo "============================================"
echo "  Baseline (Random Forest): 96.36%"
echo "  Current  (LeNet-5 CNN):   参考 run_log/training_output.log 中最佳准确率"
echo ""
echo "  预期提升:"
echo "    - 准确率: 96.36% → ~99.2%"
echo "    - 数字 9 F1: 0.94 → 0.98+"
echo ""

# ── 完成 ─────────────────────────────────────────────────────
echo "============================================"
echo "  全流程完成"
echo "  模型文件: checkpoints/lenet5_mnist.pth"
echo "  训练日志: run_log/training_output.log"
echo "============================================"