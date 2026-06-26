"""
MNIST Digit Recognizer — 训练入口

支持两种模型:
  1) random_forest — sklearn RandomForest (baseline, CPU)
  2) cnn          — 轻量级 CNN + GPU (CUDA) 加速 (改进方案)

用法:
  # 默认使用 CNN + GPU 训练
  python train.py

  # 指定模型
  python train.py --model random_forest
  python train.py --model cnn

  # CNN 超参数
  python train.py --model cnn --epochs 15 --batch_size 128 --lr 0.001
"""

import sys
import argparse
from pathlib import Path

# 将项目根目录加入 sys.path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_mnist_data, load_mnist_dataloaders
from src.models import RandomForestClassifierModel, CNNMnistModel
from src.utils import print_evaluation_results


def parse_args():
    parser = argparse.ArgumentParser(
        description='MNIST Digit Recognizer — 训练脚本'
    )
    parser.add_argument(
        '--model', type=str, default='cnn',
        choices=['random_forest', 'cnn'],
        help='模型类型 (默认: cnn)'
    )
    parser.add_argument(
        '--train_path', type=str,
        default=str(PROJECT_ROOT / 'data' / 'train.csv'),
        help='训练数据路径'
    )
    parser.add_argument(
        '--val_path', type=str,
        default=str(PROJECT_ROOT / 'data' / 'val.csv'),
        help='验证数据路径'
    )
    # CNN 超参数
    parser.add_argument('--epochs', type=int, default=20, help='训练轮数 (CNN, 默认 20)')
    parser.add_argument('--batch_size', type=int, default=128, help='批次大小 (CNN, 默认 128)')
    parser.add_argument('--lr', type=float, default=0.001, help='学习率 (CNN)')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='L2 正则化 (CNN)')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader worker 数量 (CNN)')
    parser.add_argument('--no-amp', action='store_true', help='禁用自动混合精度训练')
    parser.add_argument('--no-compile', action='store_true', help='禁用 torch.compile 模型编译')
    parser.add_argument('--gradient_clip', type=float, default=5.0, help='梯度裁剪阈值 (CNN)')
    parser.add_argument('--patience', type=int, default=5, help='早停耐心值 (CNN, 默认 5)')
    parser.add_argument('--no-augment', action='store_true', help='禁用数据增强')
    # RandomForest 超参数
    parser.add_argument('--n_estimators', type=int, default=100, help='决策树数量 (RF)')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 50)
    print("MNIST Digit Recognizer")
    print("=" * 50)

    if args.model == 'random_forest':
        # === Random Forest Baseline (CPU) ===
        X_train, y_train, X_val, y_val = load_mnist_data(
            args.train_path, args.val_path, normalize=True
        )
        print(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples\n")

        model = RandomForestClassifierModel(
            n_estimators=args.n_estimators,
            random_state=args.seed
        )
        model.train(X_train, y_train)

        results = model.evaluate(X_val, y_val)
        print_evaluation_results(results)
        return results['accuracy']

    else:
        # === CNN + GPU 加速训练（AMP + Compile + 早停） ===
        train_loader, val_loader, (X_val_raw, y_val_raw) = load_mnist_dataloaders(
            args.train_path, args.val_path,
            batch_size=args.batch_size,
            normalize=True,
            num_workers=args.num_workers,
            use_augmentation=not args.no_augment
        )
        print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}\n")

        model = CNNMnistModel(
            lr=args.lr,
            batch_size=args.batch_size,
            epochs=args.epochs,
            weight_decay=args.weight_decay,
            use_amp=not args.no_amp,
            use_compile=not args.no_compile,
            gradient_clip=args.gradient_clip,
            early_stopping_patience=args.patience,
        )

        # 训练
        model.train(train_loader, val_loader)

        # 评估
        results = model.evaluate(X_val_raw, y_val_raw)
        print_evaluation_results(results)

        return results['accuracy']


if __name__ == "__main__":
    main()