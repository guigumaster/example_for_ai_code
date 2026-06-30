"""
MNIST Digit Recognizer — 训练脚本 (CNN + CUDA)
完整流水线: 训练 (train) → 验证 (val) → 测试 (test)
支持: 早停 / 模型保存 / 学习率调度
"""

import sys
import argparse
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_mnist_data
from src.models import CNNClassifierModel
from src.utils import print_evaluation_results


def main():
    parser = argparse.ArgumentParser(description="MNIST CNN Training (CNN + CUDA)")
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='配置文件路径')
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练轮数 (覆盖配置文件)')
    parser.add_argument('--batch_size', type=int, default=None,
                        help='批次大小 (覆盖配置文件)')
    parser.add_argument('--lr', type=float, default=None,
                        help='学习率 (覆盖配置文件)')
    parser.add_argument('--device', type=str, default=None,
                        help='设备 (cuda / cpu)')
    parser.add_argument('--no_test', action='store_true',
                        help='跳过测试集评估')
    parser.add_argument('--no_save', action='store_true',
                        help='不保存模型')
    parser.add_argument('--load_model', type=str, default=None,
                        help='加载已有模型路径 (跳过训练直接评估)')
    args = parser.parse_args()

    # 加载配置
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    epochs = args.epochs or config['training']['epochs']
    batch_size = args.batch_size or config['training']['batch_size']
    lr = args.lr or config['training']['learning_rate']
    device = args.device or config['training'].get('device', 'auto')
    normalize = config['training']['normalize']
    early_stop = config['training'].get('early_stop_patience', 5)
    weight_decay = config['training'].get('weight_decay', 1e-4)
    dropout_rate = config['model'].get('dropout_rate', 0.3)

    print("=" * 50)
    print("MNIST Digit Recognizer — CNN + CUDA")
    print("=" * 50)

    # 加载数据 (train / val / test)
    train_path = config['data']['train_path']
    val_path = config['data']['val_path']
    test_path = config['data'].get('test_path', None)

    data_result = load_mnist_data(
        train_path, val_path, test_path=test_path,
        batch_size=batch_size, normalize=normalize
    )

    if test_path:
        train_loader, val_loader, test_loader, train_dataset, val_dataset, test_dataset = data_result
        print(f"Train: {len(train_dataset)} samples, "
              f"Val: {len(val_dataset)} samples, "
              f"Test: {len(test_dataset)} samples")
    else:
        train_loader, val_loader, train_dataset, val_dataset = data_result
        test_loader = None
        print(f"Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    print(f"Batch size: {batch_size}, Epochs: {epochs}\n")

    # --- 加载已有模型 (跳过训练) ---
    if args.load_model:
        print(f"Loading pre-trained model from {args.load_model} ...")
        model = CNNClassifierModel(
            num_classes=config['model']['num_classes'],
            learning_rate=lr,
            device=device,
            weight_decay=weight_decay,
            dropout_rate=dropout_rate
        )
        model.load(args.load_model)
    else:
        # 创建模型
        model = CNNClassifierModel(
            num_classes=config['model']['num_classes'],
            learning_rate=lr,
            device=device,
            weight_decay=weight_decay,
            dropout_rate=dropout_rate
        )

        # 训练
        model.train(
            train_loader, val_loader,
            epochs=epochs,
            save_best=not args.no_save,
            save_dir=config.get('checkpoint_dir', 'checkpoints'),
            early_stop_patience=early_stop
        )

    # --- 验证集评估 ---
    print("\n" + "=" * 50)
    print("Validation Set Evaluation")
    print("=" * 50)
    val_results = model.evaluate(val_loader, dataset_name="Validation")
    print_evaluation_results(val_results)

    # --- 测试集评估 ---
    if test_loader is not None and not args.no_test:
        print("\n" + "=" * 50)
        print("Test Set Evaluation (Final)")
        print("=" * 50)
        test_results = model.evaluate(test_loader, dataset_name="Test")
        print_evaluation_results(test_results)
        return test_results['accuracy']

    return val_results['accuracy']


if __name__ == "__main__":
    main()