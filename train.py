"""
MNIST Digit Recognizer - 训练入口

支持两种模型:
  1. Random Forest (baseline)   — 使用 sklearn，numpy 数据
  2. LeNet-5 CNN (改进方案)     — 使用 PyTorch，GPU (CUDA) 加速

用法:
  python train.py                                          # 默认使用 LeNet-5 CNN
  python train.py --model random_forest                    # 使用 Random Forest baseline
  python train.py --model lenet5_cnn --epochs 30           # CNN 训练 30 个 epoch
  python train.py --test_path data/test.csv                 # 训练后在独立测试集上评估
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_mnist_data, create_data_loaders
from src.models import RandomForestClassifierModel, LeNet5Classifier
from src.utils import print_evaluation_results


def parse_args():
    parser = argparse.ArgumentParser(description="MNIST Digit Recognizer")
    parser.add_argument('--model', type=str, default='lenet5_cnn',
                        choices=['random_forest', 'lenet5_cnn'],
                        help='模型类型 (默认: lenet5_cnn)')
    parser.add_argument('--epochs', type=int, default=20,
                        help='CNN 训练轮数 (仅 lenet5_cnn 有效)')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小 (仅 lenet5_cnn 有效)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='学习率 (仅 lenet5_cnn 有效)')
    parser.add_argument('--device', type=str, default=None,
                        help='训练设备 (cuda / cpu，默认自动检测)')
    parser.add_argument('--save_model', type=str, default=None,
                        help='模型保存路径 (仅 lenet5_cnn 有效)')
    parser.add_argument('--test_path', type=str, default=None,
                        help='测试集 CSV 路径 (训练后自动在测试集上评估)')
    args = parser.parse_args()
    return args


def train_random_forest():
    """训练 Random Forest baseline"""
    print("\n>>> 使用 Random Forest (Baseline) <<<\n")
    X_train, y_train, X_val, y_val = load_mnist_data(
        'data/train.csv',
        'data/val.csv',
        normalize=True
    )
    print(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples\n")

    model = RandomForestClassifierModel(n_estimators=100, random_state=42)
    model.train(X_train, y_train)

    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)
    return results['accuracy'], None


def train_lenet5_cnn(args):
    """训练 LeNet-5 CNN with GPU acceleration

    Returns:
        acc (float): 验证集准确率
        trained_model (LeNet5Classifier): 训练好的模型对象
    """
    print("\n>>> 使用 LeNet-5 CNN + GPU 加速 (改进方案) <<<\n")

    # 创建 DataLoader（自动处理数据加载、归一化、reshape）
    train_loader, val_loader = create_data_loaders(
        train_path='data/train.csv',
        val_path='data/val.csv',
        batch_size=args.batch_size,
        normalize=True,
        num_workers=0,         # 数据已全部在内存中
        pin_memory=True,
    )

    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}\n")

    model = LeNet5Classifier(
        num_classes=10,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        device=args.device,
    )

    model.train(train_loader, val_loader=val_loader)

    results = model.evaluate(val_loader)
    print_evaluation_results(results)

    # 保存模型
    if args.save_model:
        model.save(args.save_model)

    return results['accuracy'], model


def test_on_test_set(args, trained_model):
    """在独立测试集上评估已训练的模型"""
    if args.model == 'random_forest':
        print("\n[SKIP] Random Forest 暂不支持独立测试集评估")
        return None

    if args.test_path is None:
        print("\n[SKIP] 未指定 --test_path，跳过测试集评估")
        return None

    test_path = Path(args.test_path)
    if not test_path.exists():
        print(f"\n[SKIP] 测试集文件不存在: {test_path}")
        print("  -> 请先运行: python scripts/split_val_test.py")
        return None

    print("\n" + "=" * 50)
    print(">>> 独立测试集评估 (模型训练全程未见过此数据) <<<")
    print("=" * 50)
    print(f"Test data: {test_path}")

    # 创建测试 DataLoader
    test_loader, _ = create_data_loaders(
        train_path=str(test_path),
        val_path=str(test_path),
        batch_size=args.batch_size,
        normalize=True,
        num_workers=0,
        pin_memory=True,
    )

    print(f"Test batches: {len(test_loader)}, "
          f"Total samples: {len(test_loader.dataset)}\n")

    results = trained_model.evaluate(test_loader)
    print_evaluation_results(results)
    print(f">>> 测试集准确率: {results['accuracy']:.4f} ({results['accuracy_pct']:.2f}%) <<<")
    return results['accuracy']


def main():
    print("=" * 50)
    print("MNIST Digit Recognizer")
    print("=" * 50)

    args = parse_args()

    if args.model == 'random_forest':
        acc, _ = train_random_forest()
    else:
        val_acc, trained_model = train_lenet5_cnn(args)
        acc = val_acc

        # 训练完成后自动在独立测试集上评估
        if args.test_path:
            test_on_test_set(args, trained_model)

    print(f"\nFinal Validation Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    return acc


if __name__ == "__main__":
    main()