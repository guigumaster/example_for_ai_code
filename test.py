"""
MNIST Digit Recognizer - 测试脚本

在独立测试集 (test.csv) 上评估已训练的 LeNet-5 CNN 模型。
测试集在训练全程不可见，用于评估模型的泛化能力。

用法:
  python test.py                                          # 默认从 models/lenet5_mnist.pth 加载
  python test.py --model_path models/lenet5_mnist_30epochs.pth
  python test.py --test_data data/test.csv --batch_size 128 --device cuda
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import create_data_loaders
from src.models import LeNet5Classifier
from src.utils import print_evaluation_results


def parse_args():
    parser = argparse.ArgumentParser(description="MNIST Digit Recognizer - Test")
    parser.add_argument('--model_path', type=str, default='models/lenet5_mnist.pth',
                        help='训练好的模型权重路径')
    parser.add_argument('--test_data', type=str, default='data/test.csv',
                        help='测试集 CSV 路径')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='批次大小')
    parser.add_argument('--device', type=str, default=None,
                        help='设备 (cuda / cpu，默认自动检测)')
    args = parser.parse_args()
    return args


def main():
    print("=" * 50)
    print("MNIST Digit Recognizer - Test Evaluation")
    print("=" * 50)

    args = parse_args()

    # 检查测试集是否存在
    test_path = Path(args.test_data)
    if not test_path.exists():
        print(f"\n[ERROR] Test file not found: {test_path}")
        print("Please run 'python scripts/split_val_test.py' first to create test.csv.")
        sys.exit(1)

    # 检查模型文件是否存在
    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"\n[ERROR] Model file not found: {model_path}")
        print("Please train the model first using 'python train.py'.")
        sys.exit(1)

    # 创建测试 DataLoader
    print(f"\n>>> Loading test data from {test_path} <<<")
    test_loader, _ = create_data_loaders(
        train_path=str(test_path),
        val_path=str(test_path),
        batch_size=args.batch_size,
        normalize=True,
        num_workers=0,
        pin_memory=True,
    )
    print(f"Test batches: {len(test_loader)}, "
          f"Total test samples: {len(test_loader.dataset)}")

    # 加载模型
    print(f"\n>>> Loading saved model from {model_path} <<<")
    model = LeNet5Classifier(
        num_classes=10,
        device=args.device,
    )
    model.load(str(model_path))
    print(f"    Model device: {model.device}")
    print(f"    Model parameters: {sum(p.numel() for p in model.model.parameters()):,}")

    # 在测试集上评估
    print("\n>>> Running evaluation on independent test set... <<<\n")
    results = model.evaluate(test_loader)
    print_evaluation_results(results)

    print(f"\n{'=' * 50}")
    print(f">>> FINAL TEST ACCURACY: {results['accuracy']:.4f} ({results['accuracy_pct']:.2f}%) <<<")
    print(f"{'=' * 50}")

    return results['accuracy']


if __name__ == "__main__":
    main()