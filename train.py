"""
MNIST Digit Recognizer — 训练入口
支持 Random Forest (baseline) 与 Lightweight CNN + GPU 加速

优化特性:
  ✓ AMP 混合精度训练 (float16)
  ✓ 梯度裁剪
  ✓ 最佳 Checkpoint 保存 + 早停
  ✓ 独立的测试集评估
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_mnist_data, load_mnist_data_single, get_data_loaders, create_test_loader
from src.models import RandomForestClassifierModel, LightweightCNNModel
from src.utils import print_evaluation_results


def parse_args():
    parser = argparse.ArgumentParser(
        description='MNIST Digit Recognizer — CNN + GPU 加速版本'
    )
    parser.add_argument(
        '--model', type=str, default='cnn',
        choices=['rf', 'cnn'],
        help='模型类型: rf (Random Forest) / cnn (轻量级 CNN, 默认)'
    )
    parser.add_argument(
        '--mode', type=str, default='train',
        choices=['train', 'evaluate', 'test'],
        help='运行模式: train (训练+评估) / evaluate (仅评估验证集) / test (测试集评估)'
    )
    parser.add_argument(
        '--epochs', type=int, default=15,
        help='CNN 训练轮数 (默认 15)'
    )
    parser.add_argument(
        '--batch-size', type=int, default=64,
        help='CNN 批次大小 (默认 64)'
    )
    parser.add_argument(
        '--lr', type=float, default=0.001,
        help='CNN 学习率 (默认 0.001)'
    )
    parser.add_argument(
        '--augment', action='store_true',
        help='CNN 是否启用数据增强 (随机仿射变换)'
    )
    parser.add_argument(
        '--save-path', type=str, default='models/mnist_cnn.pth',
        help='CNN 模型保存路径 (默认 models/mnist_cnn.pth)'
    )
    parser.add_argument(
        '--load-path', type=str, default=None,
        help='加载已有模型路径 (用于 evaluate/test 模式)'
    )
    parser.add_argument(
        '--no-amp', action='store_true',
        help='禁用 AMP 混合精度'
    )
    parser.add_argument(
        '--train-csv', type=str, default='data/train.csv',
        help='训练集 CSV 路径 (默认 data/train.csv)'
    )
    parser.add_argument(
        '--val-csv', type=str, default='data/val.csv',
        help='验证集 CSV 路径 (默认 data/val.csv)'
    )
    parser.add_argument(
        '--test-csv', type=str, default=None,
        help='测试集 CSV 路径 (可选，用于 test 模式)'
    )
    return parser.parse_args()


def run_rf(args):
    """Random Forest 训练与评估"""
    X_train, y_train, X_val, y_val = load_mnist_data(
        args.train_csv,
        args.val_csv,
        normalize=True
    )
    print(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples\n")

    model = RandomForestClassifierModel(n_estimators=100, random_state=42)
    model.train(X_train, y_train)
    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)
    return results['accuracy']


def run_cnn_train(args):
    """CNN 训练与评估"""
    train_loader, val_loader = get_data_loaders(
        args.train_csv,
        args.val_csv,
        batch_size=args.batch_size,
        augment=args.augment,
    )
    print(f"Train: {len(train_loader.dataset)} samples, "
          f"Val: {len(val_loader.dataset)} samples, "
          f"Batch: {args.batch_size}\n")

    model = LightweightCNNModel(use_amp=not args.no_amp)
    model.train(
        train_loader,
        val_loader,
        epochs=args.epochs,
        lr=args.lr,
    )

    # 保存最佳模型
    model.save(args.save_path)

    # 在验证集上评估（使用 DataLoader 更精确）
    results = model.evaluate_loader(val_loader)
    print_evaluation_results(results)
    return results['accuracy']


def run_cnn_evaluate(args):
    """加载已训练的 CNN 并在验证集上评估"""
    load_path = args.load_path or args.save_path
    X_val, y_val = load_mnist_data_single(args.val_csv, normalize=True)

    model = LightweightCNNModel(use_amp=False)
    model.load(load_path)
    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)
    return results['accuracy']


def run_cnn_test(args):
    """加载已训练的 CNN 并在测试集上评估"""
    load_path = args.load_path or args.save_path
    if args.test_csv is None:
        print("[错误] test 模式需要指定 --test-csv 路径")
        return 0.0

    test_loader = create_test_loader(
        args.test_csv,
        batch_size=args.batch_size,
    )
    print(f"Test samples: {len(test_loader.dataset)}, Batch: {args.batch_size}\n")

    model = LightweightCNNModel(use_amp=False)
    model.load(load_path)
    results = model.evaluate_loader(test_loader)
    print_evaluation_results(results)
    return results['accuracy']


def main():
    args = parse_args()

    print("=" * 55)
    print("  MNIST Digit Recognizer — Lightweight CNN + GPU")
    print("=" * 55)

    if args.model == 'rf':
        run_rf(args)
    elif args.model == 'cnn':
        if args.mode == 'train':
            run_cnn_train(args)
        elif args.mode == 'evaluate':
            run_cnn_evaluate(args)
        elif args.mode == 'test':
            run_cnn_test(args)


if __name__ == "__main__":
    main()