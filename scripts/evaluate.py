"""
MNIST 模型独立评估脚本
用于加载已训练好的模型并对验证集进行独立评估
"""

import sys
import os
from pathlib import Path

# 添加项目根目录到系统路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import create_dataloader, load_mnist_data
from src.models import CNNModel
from src.utils import print_evaluation_results


def main():
    project_root = Path(__file__).parent.parent
    val_csv = str(project_root / 'data' / 'val.csv')
    model_path = str(project_root / 'outputs' / 'lenet5_mnist.pth')

    print("=" * 60)
    print("MNIST Model Independent Evaluation")
    print("=" * 60)

    # 1. 检查模型文件是否存在
    if not os.path.exists(model_path):
        print(f"\n[ERROR] Model file not found: {model_path}")
        print("Please run train.py first to train a model.")
        sys.exit(1)

    # 2. 加载模型
    print(f"\n[1] Loading model from {model_path}...")
    model = CNNModel()
    model.load(model_path)
    print(f"    Device: {model.device}")

    # 3. 加载验证集
    print(f"\n[2] Loading validation data from {val_csv}...")
    val_loader = create_dataloader(
        val_csv,
        batch_size=64,
        shuffle=False,
        num_workers=0
    )
    print(f"    Val batches: {len(val_loader)}")

    # 4. 评估
    print("\n[3] Running evaluation...")
    results = model.evaluate(val_loader)
    print_evaluation_results(results)

    # 5. 输出摘要
    print("\n" + "=" * 60)
    print(f"  FINAL VALIDATION ACCURACY: {results['accuracy_pct']:.2f}%")
    print("=" * 60)

    return results['accuracy']


if __name__ == "__main__":
    main()