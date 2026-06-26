"""
MNIST Digit Recognizer — 训练入口

支持两种模式:
  1. CNN (LeNet-5) + PyTorch CUDA GPU 加速 (默认, 推荐)
  2. Random Forest 基线 (--baseline)

用法:
  python train.py                    # CNN + GPU 训练
  python train.py --baseline         # Random Forest 基线训练
  python train.py --epochs 30        # 自定义 epoch 数
  python train.py --batch-size 128   # 自定义 batch size
"""

import sys
import argparse
from pathlib import Path

# 确保项目根目录在 Python 路径中
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
import yaml

from src.data import load_mnist_data, create_dataloaders
from src.models import LeNet5CNN, CNNTrainer, RandomForestClassifierModel
from src.utils import (
    print_evaluation_results,
    print_gpu_info,
    print_model_summary
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="MNIST Digit Recognizer — CNN + GPU 训练"
    )
    parser.add_argument('--baseline', action='store_true',
                        help='使用 Random Forest 基线 (而不是 CNN)')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='配置文件路径 (默认: configs/config.yaml)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='训练 epoch 数 (覆盖配置文件)')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size (覆盖配置文件)')
    parser.add_argument('--lr', type=float, default=None,
                        help='学习率 (覆盖配置文件)')
    parser.add_argument('--no-cuda', action='store_true',
                        help='强制使用 CPU (即使 CUDA 可用)')
    return parser.parse_args()


def load_config(config_path):
    """加载 YAML 配置文件"""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def train_cnn(config, args):
    """
    LeNet-5 CNN + PyTorch CUDA GPU 训练流程
    """
    print("\n" + "="*60)
    print("  MNIST Digit Recognizer — LeNet-5 CNN + CUDA GPU")
    print("="*60)

    # 设备选择
    if args.no_cuda:
        device = torch.device('cpu')
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print_gpu_info()

    # 超参数
    batch_size = args.batch_size or config['training']['batch_size']
    epochs = args.epochs or config['training']['epochs']
    lr = args.lr or config['training']['learning_rate']
    weight_decay = config['training']['weight_decay']
    num_workers = config['training']['num_workers']

    train_csv = config['data']['train_path']
    val_csv = config['data']['val_path']

    print(f"Data:")
    print(f"  Train: {train_csv}")
    print(f"  Val:   {val_csv}")
    print(f"Hyperparameters:")
    print(f"  Batch size: {batch_size}")
    print(f"  Epochs:     {epochs}")
    print(f"  Learning rate: {lr}")
    print(f"  Weight decay:  {weight_decay}")
    print(f"  Device:        {device}")
    print()

    # 1. 加载数据
    print("Loading data...")
    train_loader, val_loader = create_dataloaders(
        train_csv=train_csv,
        val_csv=val_csv,
        batch_size=batch_size,
        num_workers=num_workers
    )
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")
    print(f"  Train samples: {len(train_loader.dataset)}")
    print(f"  Val samples:   {len(val_loader.dataset)}")
    print()

    # 2. 创建模型
    cnn_config = config['model']['cnn']
    model = LeNet5CNN(
        num_classes=cnn_config['num_classes'],
        use_batchnorm=cnn_config['use_batchnorm'],
        dropout_rate=cnn_config['dropout_rate']
    )
    print_model_summary(model)

    # 3. 创建训练器
    trainer = CNNTrainer(
        model=model,
        device=device,
        lr=lr,
        weight_decay=weight_decay
    )

    # 4. 训练
    history = trainer.fit(train_loader, val_loader, epochs=epochs)

    # 5. 最终评估
    print("Running final evaluation on validation set...")
    results = trainer.evaluate(val_loader)
    print_evaluation_results(results)

    # 6. 保存模型
    save_dir = Path('models')
    save_dir.mkdir(exist_ok=True)
    model_path = save_dir / 'lenet5_mnist.pth'
    trainer.save(str(model_path))
    print(f"Model saved to {model_path}")

    # 7. 汇总
    print("\n" + "="*60)
    print("  Summary")
    print("="*60)
    print(f"  Model:              LeNet-5 CNN ({device.type.upper()})")
    print(f"  Best val accuracy:  {history['best_val_acc']:.2f}%")
    print(f"  Training time:      {history['training_time']:.2f}s")
    print(f"  Epochs trained:     {epochs}")
    print(f"  Batch size:         {batch_size}")
    print(f"  Learning rate:      {lr}")
    print(f"  Model saved:        {model_path}")
    print("="*60 + "\n")

    return results


def train_baseline(config):
    """
    Random Forest 基线训练 (与原始 baseline 保持一致)
    """
    print("\n" + "="*60)
    print("  MNIST Digit Recognizer — Random Forest Baseline")
    print("="*60)

    rf_config = config['random_forest']
    train_csv = config['data']['train_path']
    val_csv = config['data']['val_path']

    X_train, y_train, X_val, y_val = load_mnist_data(
        train_csv, val_csv, normalize=rf_config['normalize']
    )

    model = RandomForestClassifierModel(
        n_estimators=rf_config['n_estimators'],
        random_state=rf_config['random_state']
    )
    model.train(X_train, y_train)
    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    print("\n" + "="*60)
    print("  Summary")
    print("="*60)
    print(f"  Model:              Random Forest ({rf_config['n_estimators']} trees)")
    print(f"  Validation acc:     {results['accuracy_pct']:.2f}%")
    print(f"  Training time:      {model.training_time:.2f}s")
    print("="*60 + "\n")

    return results


def main():
    args = parse_args()
    config = load_config(args.config)

    if args.baseline:
        results = train_baseline(config)
    else:
        results = train_cnn(config, args)

    return results['accuracy']


if __name__ == "__main__":
    main()