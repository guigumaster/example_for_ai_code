"""
MNIST Digit Recognizer - 训练脚本 (CNN LeNet-5)
将展平的784维像素向量恢复为28×28×1二维图像张量，用CNN端到端训练
"""

import sys
import os
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import create_dataloader, MNISTCSVDataset
from src.models import CNNModel
from src.utils import print_evaluation_results


def parse_args():
    parser = argparse.ArgumentParser(description='MNIST LeNet-5 CNN Training')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--epochs', type=int, default=15, help='Number of training epochs')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--dropout', type=float, default=0.5, help='Dropout rate')
    parser.add_argument('--train_csv', type=str, default=None, help='Path to train CSV')
    parser.add_argument('--val_csv', type=str, default=None, help='Path to val CSV')
    parser.add_argument('--output_dir', type=str, default=None, help='Output directory for model')
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("MNIST Digit Recognizer - LeNet-5 CNN")
    print("=" * 60)

    # 配置参数
    project_root = Path(__file__).parent
    train_csv = args.train_csv or str(project_root / 'data' / 'train.csv')
    val_csv = args.val_csv or str(project_root / 'data' / 'val.csv')
    output_dir = Path(args.output_dir or (project_root / 'outputs'))
    batch_size = args.batch_size
    epochs = args.epochs
    learning_rate = args.lr
    dropout_rate = args.dropout

    # 1. 创建DataLoader (图像reshape + 归一化)
    print("\n[1] Loading data with image reshape (784 -> 28x28x1)...")
    train_loader = create_dataloader(
        train_csv,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0
    )
    val_loader = create_dataloader(
        val_csv,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )
    print(f"    Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    # 2. 初始化CNN模型 (LeNet-5架构)
    print("\n[2] Initializing LeNet-5 CNN model...")
    model = CNNModel(
        num_classes=10,
        learning_rate=learning_rate,
        batch_size=batch_size,
        epochs=epochs,
        dropout_rate=dropout_rate
    )
    print(f"    Device: {model.device}")
    print(f"    Model parameters: {sum(p.numel() for p in model.model.parameters()):,}")

    # 3. 端到端训练
    print("\n[3] Training (Adam optimizer + CrossEntropyLoss)...")
    model.train(train_loader, val_loader)

    # 4. 评估验证集
    print("\n[4] Evaluating on validation set...")
    results = model.evaluate(val_loader)
    print_evaluation_results(results)

    # 5. 保存模型
    output_dir.mkdir(exist_ok=True)
    model_path = output_dir / 'lenet5_mnist.pth'
    model.save(str(model_path))
    print(f"\nModel saved to {model_path}")

    return results['accuracy']


if __name__ == "__main__":
    main()