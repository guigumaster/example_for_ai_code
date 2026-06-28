"""
MNIST Digit Recognizer - 测试推理脚本

用法:
    python scripts/predict.py --input data/test.csv --output submission.csv

输入 CSV 格式: 无 label 列，784 个 pixel0~pixel783 列
输出 CSV 格式: ImageId,Label
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
import numpy as np
import torch

from src.models import LeNet5Classifier


def predict(input_path, output_path, checkpoint_path=None):
    """加载模型并对测试数据进行预测"""
    print(f"Loading test data from {input_path}...")
    df = pd.read_csv(input_path)
    X_test = df.values.astype(np.float32) / 255.0

    print(f"  Loaded {len(X_test)} samples")

    # 初始化模型（仅用于预测）
    model = LeNet5Classifier(num_classes=10)
    # 创建模型并加载权重（如果有 checkpoint）
    from src.models.lenet5 import LeNet5
    net = LeNet5(num_classes=10).to(model.device)
    if checkpoint_path and Path(checkpoint_path).exists():
        print(f"  Loading checkpoint from {checkpoint_path}")
        net.load_state_dict(torch.load(checkpoint_path, map_location=model.device))
    else:
        print("  Warning: No checkpoint provided. Training a fresh model for inference...")
        # 如果无 checkpoint，提示用户先训练
        print("  Please run train.py first to generate a trained model.")
        return

    net.eval()
    X_tensor = torch.tensor(X_test, dtype=torch.float32).reshape(-1, 1, 28, 28)
    X_tensor = X_tensor.to(model.device)

    print("Running inference...")
    with torch.no_grad():
        outputs = net(X_tensor)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()

    # 保存结果
    submission = pd.DataFrame({
        'ImageId': np.arange(1, len(preds) + 1),
        'Label': preds
    })
    submission.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
    print(f"  Predicted labels: {np.bincount(preds)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MNIST LeNet-5 Inference")
    parser.add_argument('--input', type=str, default='data/test.csv',
                        help='Path to test CSV (no label column)')
    parser.add_argument('--output', type=str, default='submission.csv',
                        help='Path to output submission CSV')
    parser.add_argument('--checkpoint', type=str,
                        default=str(Path(__file__).resolve().parent.parent / 'checkpoints' / 'lenet5_mnist.pth'),
                        help='Path to model checkpoint (.pth)')
    args = parser.parse_args()

    predict(args.input, args.output, args.checkpoint)