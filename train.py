"""
MNIST Digit Recognizer - 训练/验证/测试脚本 (CNN 改进版)
使用 LeNet-5 风格 CNN + Dropout + LR Scheduler
包含完整的训练、验证、测试流程
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_mnist_data
from src.models import CNNClassifier
from src.utils import print_evaluation_results


def parse_args():
    parser = argparse.ArgumentParser(description='MNIST CNN Training')
    parser.add_argument('--train', type=str, default='data/train.csv',
                        help='训练数据路径')
    parser.add_argument('--val', type=str, default='data/val.csv',
                        help='验证数据路径')
    parser.add_argument('--test', type=str, default='data/test.csv',
                        help='测试数据路径')
    parser.add_argument('--epochs', type=int, default=20,
                        help='训练轮数')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-3,
                        help='学习率')
    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout 比例')
    parser.add_argument('--output', type=str, default='output/lenet5_mnist.pth',
                        help='模型保存路径')
    return parser.parse_args()


def main():
    args = parse_args()
    project_dir = Path(__file__).parent

    # 构建绝对路径
    train_path = project_dir / args.train
    val_path = project_dir / args.val
    test_path = project_dir / args.test

    print("=" * 55)
    print("MNIST Digit Recognizer - CNN (LeNet-5 Improved)")
    print("=" * 55)

    # ========== 1. 加载数据 ==========
    print("\n[Step 1] Loading data ...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_data(
        str(train_path),
        str(val_path),
        test_path=str(test_path) if test_path.exists() else None,
        normalize=True,
        as_tensor=True,
    )
    print(f"  Train: {len(X_train)} samples, shape: {list(X_train.shape)}")
    print(f"  Val:   {len(X_val)} samples, shape: {list(X_val.shape)}")
    if X_test is not None:
        print(f"  Test:  {len(X_test)} samples, shape: {list(X_test.shape)}")
    else:
        print(f"  Test:  (not found at {test_path}, skipping)")
    print()

    # ========== 2. 训练 CNN ==========
    print("[Step 2] Training CNN ...")
    model = CNNClassifier(
        num_classes=10,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        num_epochs=args.epochs,
        dropout_rate=args.dropout,
    )
    # 传入验证集监控训练过程
    model.train(X_train, y_train, X_val=X_val, y_val=y_val)

    # ========== 3. 验证集评估 ==========
    print("\n[Step 3] Evaluating on Validation Set ...")
    val_results = model.evaluate(X_val, y_val)
    print_evaluation_results(val_results)

    val_acc = val_results['accuracy']

    # ========== 4. 测试集评估 ==========
    if X_test is not None:
        print("\n[Step 4] Evaluating on Test Set (unseen data) ...")
        test_results = model.evaluate(X_test, y_test)
        print_evaluation_results(test_results)
        test_acc = test_results['accuracy']
    else:
        test_acc = None
        print("\n[Step 4] No test set available, skipping test evaluation.")

    # ========== 5. 保存模型 ==========
    print("[Step 5] Saving model ...")
    output_dir = project_dir / Path(args.output).parent
    output_dir.mkdir(exist_ok=True)
    model.save(str(project_dir / args.output))

    # ========== 6. 结果汇总 ==========
    print("\n" + "=" * 55)
    print("Training Pipeline Complete - Summary")
    print("=" * 55)
    print(f"  Training time:  {model.training_time:.2f}s")
    print(f"  Final train acc: {model.train_acc_history[-1]:.4f} ({model.train_acc_history[-1]*100:.2f}%)")
    print(f"  Validation acc:  {val_acc:.4f} ({val_acc*100:.2f}%)")
    if test_acc is not None:
        print(f"  Test acc:       {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"  Model saved to:  {project_dir / args.output}")
    print("=" * 55)

    return val_acc


if __name__ == "__main__":
    main()