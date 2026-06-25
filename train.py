"""
MNIST Digit Recognizer - 训练脚本
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_mnist_data
from src.models import RandomForestClassifierModel
from src.utils import print_evaluation_results


def main():
    print("="*50)
    print("MNIST Digit Recognizer")
    print("="*50)

    # 加载数据
    X_train, y_train, X_val, y_val = load_mnist_data(
        'data/train.csv',
        'data/val.csv',
        normalize=True
    )
    print(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples\n")

    # 训练
    model = RandomForestClassifierModel(n_estimators=100, random_state=42)
    model.train(X_train, y_train)

    # 评估
    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    return results['accuracy']


if __name__ == "__main__":
    main()
