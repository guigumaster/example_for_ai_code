"""
模型评估脚本
支持在验证集或测试集上评估已训练的 CNN 模型

用法:
  python scripts/evaluate.py --mode val    [--load-path models/mnist_cnn.pth]
  python scripts/evaluate.py --mode test   [--load-path models/mnist_cnn_best.pth]
"""
import sys
import argparse
from pathlib import Path

# 将项目根目录加入 sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_mnist_data_single, create_test_loader
from src.models import LightweightCNNModel
from src.utils import print_evaluation_results


def parse_args():
    parser = argparse.ArgumentParser(description='MNIST CNN 模型评估')
    parser.add_argument(
        '--mode', type=str, default='val',
        choices=['val', 'test'],
        help='评估模式: val (验证集) / test (测试集)'
    )
    parser.add_argument(
        '--load-path', type=str,
        default=str(PROJECT_ROOT / 'models/mnist_cnn.pth'),
        help='模型 checkpoint 路径'
    )
    parser.add_argument(
        '--batch-size', type=int, default=64,
        help='批次大小'
    )
    parser.add_argument(
        '--csv', type=str, default=None,
        help='评估数据集 CSV 路径 (覆盖 mode 的默认路径)'
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 55)
    print("  MNIST CNN 模型评估")
    print("=" * 55)

    model = LightweightCNNModel(use_amp=False)
    model.load(args.load_path)

    if args.csv is not None:
        csv_path = Path(args.csv)
    elif args.mode == 'val':
        csv_path = PROJECT_ROOT / 'data' / 'val.csv'
    else:
        csv_path = PROJECT_ROOT / 'data' / 'test.csv'

    if not csv_path.exists():
        print(f"[错误] 数据文件不存在: {csv_path}")
        return

    print(f"[数据] 使用: {csv_path}")
    print()

    # 使用 DataLoader 评估（更快、更精确）
    test_loader = create_test_loader(
        str(csv_path),
        batch_size=args.batch_size,
    )
    print(f"样本数: {len(test_loader.dataset)}")

    results = model.evaluate_loader(test_loader)
    print_evaluation_results(results)
    print(f"评估模式: {'验证集' if args.mode == 'val' else '测试集'}")


if __name__ == "__main__":
    main()