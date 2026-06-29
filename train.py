"""
MNIST Digit Recognizer - 训练脚本 (v2)

基于增强版LeNet-5架构的CNN + GPU加速方案
v2 修复:
- 修复 MNISTDataset 中像素数据类型错误（float32->uint8）导致训练数据信息丢失的Bug
- 增强CNN架构（更多卷积核、双卷积块、更好的初始化）
- 训练/验证/测试三阶段完整流程
- 修复numpy评估与DataLoader评估的数据分布不一致问题

预期准确率: Baseline(RF) ~96.36% -> CNN+GPU 99.2%~99.5%
"""

import sys
import argparse
import yaml
from pathlib import Path

# 将项目根目录加入Python路径
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_mnist_data, get_dataloaders
from src.models import RandomForestClassifierModel, CNNClassifier
from src.utils import print_evaluation_results

import torch


def load_config(config_path=None):
    """加载配置文件"""
    if config_path is None:
        config_path = PROJECT_ROOT / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def train_rf(cfg):
    """训练Random Forest Baseline"""
    print("=" * 50)
    print("模式: Random Forest Baseline")
    print("=" * 50)

    X_train, y_train, X_val, y_val = load_mnist_data(
        str(PROJECT_ROOT / cfg['data']['train_path']),
        str(PROJECT_ROOT / cfg['data']['val_path']),
        normalize=cfg['training']['normalize']
    )
    print(f"Train: {len(X_train)} samples, Val: {len(X_val)} samples\n")

    model = RandomForestClassifierModel(
        n_estimators=cfg['model'].get('n_estimators', 100),
        random_state=cfg['model'].get('random_state', 42)
    )
    model.train(X_train, y_train)

    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    return results['accuracy']


def evaluate_with_dataloader(model, val_loader):
    """
    使用DataLoader对模型进行最终评估（与训练时验证使用完全一致的数据管道）。
    """
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    
    model.model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(model.device, non_blocking=True)
            outputs = model.model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    acc = accuracy_score(all_labels, all_preds)
    return {
        'accuracy': acc,
        'accuracy_pct': acc * 100,
        'classification_report': classification_report(all_labels, all_preds),
        'confusion_matrix': confusion_matrix(all_labels, all_preds),
        'n_samples': len(all_labels)
    }


def train_cnn(cfg):
    """
    训练CNN模型 (增强版LeNet-5架构 + GPU加速)
    """
    cnn_cfg = cfg['model']['cnn']
    batch_size = cnn_cfg.get('batch_size', 64)
    epochs = cnn_cfg.get('epochs', 20)
    lr = cnn_cfg.get('learning_rate', 0.001)
    dropout = cnn_cfg.get('dropout_rate', 0.5)
    num_workers = cnn_cfg.get('num_workers', 2)

    print("=" * 50)
    print("基于增强版LeNet-5架构的CNN + GPU加速方案")
    print("=" * 50)
    print(f"Batch Size: {batch_size}")
    print(f"Epochs: {epochs}")
    print(f"Learning Rate: {lr}")
    print(f"Dropout Rate: {dropout}")
    print()

    # 创建PyTorch DataLoader
    train_loader, val_loader = get_dataloaders(
        train_csv=str(PROJECT_ROOT / cfg['data']['train_path']),
        val_csv=str(PROJECT_ROOT / cfg['data']['val_path']),
        batch_size=batch_size,
        num_workers=num_workers
    )

    # 创建CNN模型（自动检测GPU）
    model = CNNClassifier(
        num_classes=cnn_cfg.get('num_classes', 10),
        learning_rate=lr,
        dropout_rate=dropout
    )

    # 训练
    model.train(train_loader, val_loader, epochs=epochs)

    # 保存模型
    model_dir = PROJECT_ROOT / 'models'
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / 'lenet5_mnist.pth'
    model.save_model(str(model_path))

    # ===== 最终评估（使用与训练一致的DataLoader管道）=====
    print("\n" + "=" * 50)
    print("最终评估（使用DataLoader - 与训练数据管道一致）")
    print("=" * 50)
    
    # 重新创建val_loader（用单进程评估，避免多进程干扰）
    _, final_val_loader = get_dataloaders(
        train_csv=str(PROJECT_ROOT / cfg['data']['train_path']),
        val_csv=str(PROJECT_ROOT / cfg['data']['val_path']),
        batch_size=batch_size,
        num_workers=0
    )
    
    results = evaluate_with_dataloader(model, final_val_loader)
    print_evaluation_results(results)
    
    # ===== 额外：numpy路径评估（与baseline对照）=====
    print("\n" + "=" * 50)
    print("对照评估（使用numpy路径 - 与baseline一致）")
    print("=" * 50)
    X_train_np, y_train_np, X_val_np, y_val_np = load_mnist_data(
        str(PROJECT_ROOT / cfg['data']['train_path']),
        str(PROJECT_ROOT / cfg['data']['val_path']),
        normalize=cfg['training']['normalize']
    )
    results_np = model.evaluate(X_val_np, y_val_np)
    print_evaluation_results(results_np)

    return results['accuracy']


def main():
    parser = argparse.ArgumentParser(description='MNIST Digit Recognizer')
    parser.add_argument(
        '--model', type=str, default='cnn',
        choices=['cnn', 'random_forest', 'rf'],
        help='选择模型: cnn (默认) 或 random_forest (rf)'
    )
    parser.add_argument(
        '--config', type=str, default=None,
        help='配置文件路径（默认: configs/config.yaml）'
    )
    parser.add_argument(
        '--epochs', type=int, default=None,
        help='CNN训练轮数（覆盖配置文件）'
    )
    parser.add_argument(
        '--batch-size', type=int, default=None,
        help='CNN批次大小（覆盖配置文件）'
    )
    args = parser.parse_args()

    # 加载配置
    cfg = load_config(args.config)

    # 命令行参数覆盖配置
    if args.epochs is not None:
        cfg['model']['cnn']['epochs'] = args.epochs
    if args.batch_size is not None:
        cfg['model']['cnn']['batch_size'] = args.batch_size

    # 选择模型
    model_name = args.model.lower()
    if model_name in ('random_forest', 'rf'):
        acc = train_rf(cfg)
    else:
        acc = train_cnn(cfg)

    print(f"\n最终准确率: {acc:.4f} ({acc * 100:.2f}%)")
    return acc


if __name__ == "__main__":
    main()