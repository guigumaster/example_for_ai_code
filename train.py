"""
MNIST Digit Recognizer - 训练入口

支持五种模式:
  - baseline:      在原始数据上训练基线 RandomForest 模型
  - augmented:     在增强数据上训练 RandomForest 模型
  - optimized:     在合并数据上训练优化模型（每类别特征选择）
  - compare:       完整对比实验（含归因分析、特征选择、模型优化）
  - stacking:      XGBoost多策略交叉验证Stacking集成学习方案
"""

import sys
import os
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).parent)
sys.path.insert(0, PROJECT_ROOT)

from src.data import load_mnist_data, load_combined_data
from src.models import RandomForestClassifierModel
from src.utils import print_evaluation_results, evaluate_model


def train_baseline():
    """在原始数据上训练基线模型 (RF-100, 784d)"""
    print("=" * 50)
    print("MNIST Digit Recognizer - Baseline (Original Data)")
    print("=" * 50)

    X_train, y_train, X_val, y_val = load_mnist_data(
        os.path.join(PROJECT_ROOT, 'data', 'original', 'train.csv'),
        os.path.join(PROJECT_ROOT, 'data', 'original', 'val.csv'),
        normalize=True
    )
    print(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples\n")

    model = RandomForestClassifierModel(n_estimators=100, random_state=42, class_weight='balanced')
    model.train(X_train, y_train)

    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    return results['accuracy']


def train_augmented():
    """在增强数据上训练模型 (RF-100, 784d)"""
    print("=" * 50)
    print("MNIST Digit Recognizer - Augmented Data")
    print("=" * 50)

    X_train, y_train, X_val, y_val = load_mnist_data(
        os.path.join(PROJECT_ROOT, 'data', 'augmented', 'train.csv'),
        os.path.join(PROJECT_ROOT, 'data', 'augmented', 'val.csv'),
        normalize=True
    )
    print(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples\n")

    model = RandomForestClassifierModel(n_estimators=100, random_state=42, class_weight='balanced')
    model.train(X_train, y_train)

    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    return results['accuracy']


def train_optimized():
    """
    在合并数据上训练优化模型
    - 使用合并的 original + augmented 训练数据
    - RF-200, balanced weights
    - 全特征 (784d)
    """
    print("=" * 50)
    print("MNIST Digit Recognizer - Optimized Model")
    print("=" * 50)

    X_train, y_train, X_val, y_val, X_test, y_test = load_combined_data(
        normalize=True
    )
    print(f"Train: {len(X_train)} samples (combined), Val: {len(X_val)} samples")
    if X_test is not None:
        print(f"Test:  {len(X_test)} samples")
    print()

    model = RandomForestClassifierModel(
        n_estimators=200,
        random_state=42,
        max_depth=None,
        class_weight='balanced'
    )
    model.train(X_train, y_train)

    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    # 测试集评估
    if X_test is not None:
        print("\n" + "=" * 50)
        print("Test Set Evaluation")
        print("=" * 50)
        test_results = model.evaluate(X_test, y_test)
        print_evaluation_results(test_results)

    return results['accuracy']


def train_stacking():
    """Stacking 集成模型训练入口"""
    print("=" * 50)
    print("MNIST Digit Recognizer - Stacking Ensemble")
    print("=" * 50)
    from train_stacking import main as stacking_main
    # 传入空参数列表，让 stacking_main 使用默认参数
    import sys as _sys
    _sys.argv = ['train_stacking.py', '--mode', 'stacking']
    stacking_main()


def main():
    import argparse

    parser = argparse.ArgumentParser(description='MNIST Digit Recognizer')
    parser.add_argument('--mode', type=str, default='baseline',
                        choices=['baseline', 'augmented', 'optimized', 'compare', 'stacking'],
                        help='运行模式: baseline(原始数据), augmented(增强数据), '
                             'optimized(合并数据优化), compare(完整对比实验), '
                             'stacking(XGBoost多策略Stacking集成)')
    args = parser.parse_args()

    if args.mode == 'compare':
        # 完整对比实验：导入并运行 compare_experiment.py 中的 main
        from compare_experiment import main as compare_main
        compare_main()
    elif args.mode == 'optimized':
        train_optimized()
    elif args.mode == 'augmented':
        train_augmented()
    elif args.mode == 'stacking':
        train_stacking()
    else:
        train_baseline()


if __name__ == '__main__':
    main()