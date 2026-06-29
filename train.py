"""
MNIST Digit Recognizer - 训练入口

支持三种模式:
  - baseline:      在原始数据上训练基线 RandomForest 模型
  - augmented:     在增强数据上训练 RandomForest 模型
  - compare:       完整对比实验（含归因分析、特征选择、模型优化）
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).parent)
sys.path.insert(0, PROJECT_ROOT)

from src.data import load_mnist_data
from src.models import RandomForestClassifierModel
from src.utils import print_evaluation_results


def train_baseline():
    """在原始数据上训练基线模型"""
    print("=" * 50)
    print("MNIST Digit Recognizer - Baseline (Original Data)")
    print("=" * 50)

    X_train, y_train, X_val, y_val = load_mnist_data(
        os.path.join(PROJECT_ROOT, 'data', 'original', 'train.csv'),
        os.path.join(PROJECT_ROOT, 'data', 'original', 'val.csv'),
        normalize=True
    )
    print(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples\n")

    model = RandomForestClassifierModel(n_estimators=100, random_state=42)
    model.train(X_train, y_train)

    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    return results['accuracy']


def train_augmented():
    """在增强数据上训练模型"""
    print("=" * 50)
    print("MNIST Digit Recognizer - Augmented Data")
    print("=" * 50)

    X_train, y_train, X_val, y_val = load_mnist_data(
        os.path.join(PROJECT_ROOT, 'data', 'augmented', 'train.csv'),
        os.path.join(PROJECT_ROOT, 'data', 'augmented', 'val.csv'),
        normalize=True
    )
    print(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples\n")

    model = RandomForestClassifierModel(n_estimators=100, random_state=42)
    model.train(X_train, y_train)

    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    return results['accuracy']


def main():
    import argparse

    parser = argparse.ArgumentParser(description='MNIST Digit Recognizer')
    parser.add_argument('--mode', type=str, default='baseline',
                        choices=['baseline', 'augmented', 'compare'],
                        help='运行模式: baseline(原始数据), augmented(增强数据), compare(完整对比实验)')
    args = parser.parse_args()

    if args.mode == 'compare':
        # 完整对比实验：导入并运行 compare_experiment.py 中的 main
        from compare_experiment import main as compare_main
        compare_main()
    elif args.mode == 'augmented':
        train_augmented()
    else:
        train_baseline()


if __name__ == '__main__':
    main()