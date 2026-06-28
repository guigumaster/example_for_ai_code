"""
MNIST Digit Recognizer - 训练/测试脚本

支持两种模型：
  1. random_forest : Baseline (scikit-learn) — 约 96.4%
  2. cnn           : 改进方案 (PyTorch) — 预期 99.2%+

用法:
  python train.py                          # 训练 + 测试 (使用 config.yaml 默认模型)
  python train.py --model random_forest    # 训练 + 测试随机森林
  python train.py --model cnn              # 训练 + 测试 CNN
  python train.py --model cnn --epochs 20  # 自定义 epoch
  python train.py --test                   # 仅测试（加载已保存模型）
"""

import os
import sys
import json
import argparse
import pickle
import yaml
from pathlib import Path
from datetime import datetime

import numpy as np

# 将项目根目录加入 sys.path，确保 import 正确
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_mnist_data, load_mnist_dataloaders
from src.models import RandomForestClassifierModel, CNNClassifierModel
from src.utils import print_evaluation_results


def load_config():
    """加载 config.yaml 配置"""
    config_path = PROJECT_ROOT / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def ensure_dir(path):
    """确保目录存在"""
    os.makedirs(path, exist_ok=True)


def train_random_forest(config):
    """训练随机森林 Baseline，保存模型并测试"""
    print("=" * 50)
    print("  Baseline: Random Forest Classifier")
    print("=" * 50)

    rf_cfg = config['rf']
    data_cfg = config['data']

    # 加载数据 (numpy 格式)
    X_train, y_train, X_val, y_val = load_mnist_data(
        str(PROJECT_ROOT / data_cfg['train_path']),
        str(PROJECT_ROOT / data_cfg['val_path']),
        normalize=config['training']['normalize']
    )
    print(f"Train: {len(X_train)} samples, Val (用作 Test): {len(X_val)} samples\n")

    # 训练
    model = RandomForestClassifierModel(
        n_estimators=rf_cfg['n_estimators'],
        random_state=rf_cfg['random_state']
    )
    model.train(X_train, y_train)

    # 在验证集上评估（作为测试结果）
    print("\n" + "=" * 50)
    print("  Test Results (on val.csv)")
    print("=" * 50)
    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    # 保存模型
    save_dir = PROJECT_ROOT / 'models'
    ensure_dir(save_dir)
    model_path = save_dir / 'random_forest_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to: {model_path}")

    # 保存测试指标到 JSON
    metrics = {
        'model_type': 'random_forest',
        'accuracy': float(results['accuracy']),
        'accuracy_pct': float(results['accuracy_pct']),
        'n_samples': int(results['n_samples']),
        'training_time_sec': float(model.training_time),
        'n_estimators': rf_cfg['n_estimators']
    }
    metrics_path = save_dir / 'random_forest_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to: {metrics_path}")

    return results['accuracy']


def train_cnn(config):
    """训练轻量级 CNN（改进方案），保存模型并测试"""
    print("=" * 50)
    print("  Improved: Lightweight CNN (PyTorch)")
    print("=" * 50)

    cnn_cfg = config['cnn']
    data_cfg = config['data']

    # 加载数据 (DataLoader 格式)
    # 注意：我们使用 train.csv 训练，val.csv 作为最终测试集
    train_loader, val_loader = load_mnist_dataloaders(
        train_path=str(PROJECT_ROOT / data_cfg['train_path']),
        val_path=str(PROJECT_ROOT / data_cfg['val_path']),
        batch_size=cnn_cfg['batch_size'],
        num_workers=cnn_cfg['num_workers'],
        augment_train=cnn_cfg['augment_train']
    )

    # 统计样本数
    n_train = len(train_loader.dataset)
    n_val = len(val_loader.dataset)
    print(f"Train: {n_train} samples, Val (用作 Test): {n_val} samples\n")

    # 构建模型
    model = CNNClassifierModel(
        num_classes=cnn_cfg['num_classes'],
        learning_rate=cnn_cfg['learning_rate']
    )
    print(f"Device: {model.device}")

    # 创建保存目录
    save_dir = PROJECT_ROOT / 'models'
    ensure_dir(save_dir)

    # 训练（内部会做 train/val 拆分进行验证，val_loader 作为最终测试）
    model.train(
        train_loader,
        val_loader,
        epochs=cnn_cfg['epochs'],
        save_dir=save_dir
    )

    # 在测试集上评估（val.csv）
    print("\n" + "=" * 50)
    print("  Test Results (on val.csv)")
    print("=" * 50)
    results = model.evaluate(val_loader)
    print_evaluation_results(results)

    # 保存测试指标到 JSON
    metrics = {
        'model_type': 'lightweight_cnn',
        'accuracy': float(results['accuracy']),
        'accuracy_pct': float(results['accuracy_pct']),
        'n_samples': int(results['n_samples']),
        'training_time_sec': float(model.training_time),
        'epochs': cnn_cfg['epochs'],
        'learning_rate': cnn_cfg['learning_rate'],
        'batch_size': cnn_cfg['batch_size'],
        'num_params': sum(p.numel() for p in model.model.parameters())
    }
    metrics_path = save_dir / 'cnn_metrics.json'
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to: {metrics_path}")

    return results['accuracy']


def test_model(config, model_type):
    """
    加载已保存的模型并在测试集上评估

    Args:
        config: 配置字典
        model_type: 'random_forest' 或 'cnn'
    """
    data_cfg = config['data']
    save_dir = PROJECT_ROOT / 'models'

    print("=" * 50)
    print(f"  Testing {model_type} model...")
    print("=" * 50)

    if model_type == 'random_forest':
        model_path = save_dir / 'random_forest_model.pkl'
        if not model_path.exists():
            print(f"Error: No saved model found at {model_path}")
            print("Please run training first: python train.py --model random_forest")
            return None

        with open(model_path, 'rb') as f:
            model = pickle.load(f)

        # 加载测试数据
        _, _, X_test, y_test = load_mnist_data(
            str(PROJECT_ROOT / data_cfg['train_path']),
            str(PROJECT_ROOT / data_cfg['val_path']),
            normalize=config['training']['normalize']
        )

        results = model.evaluate(X_test, y_test)

    elif model_type == 'cnn':
        model_path = save_dir / 'cnn_best_model.pth'
        if not model_path.exists():
            print(f"Error: No saved model found at {model_path}")
            print("Please run training first: python train.py --model cnn")
            return None

        cnn_cfg = config['cnn']
        model = CNNClassifierModel(
            num_classes=cnn_cfg['num_classes'],
            learning_rate=cnn_cfg['learning_rate']
        )
        model.load(model_path)

        # 加载测试 DataLoader
        _, test_loader = load_mnist_dataloaders(
            train_path=str(PROJECT_ROOT / data_cfg['train_path']),
            val_path=str(PROJECT_ROOT / data_cfg['val_path']),
            batch_size=cnn_cfg['batch_size'],
            num_workers=cnn_cfg['num_workers'],
            augment_train=False
        )

        results = model.evaluate(test_loader)

    else:
        raise ValueError(f"Unknown model type: {model_type}")

    print_evaluation_results(results)
    return results['accuracy']


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='MNIST Digit Recognizer')
    parser.add_argument(
        '--model', type=str, default=None,
        choices=['random_forest', 'cnn'],
        help='模型类型 (默认使用 config.yaml 中的 setting)'
    )
    parser.add_argument(
        '--epochs', type=int, default=None,
        help='CNN 训练轮数 (覆盖 config.yaml)'
    )
    parser.add_argument(
        '--test', action='store_true',
        help='仅测试模式：加载已保存模型并在测试集上评估'
    )
    args = parser.parse_args()

    # 加载配置
    config = load_config()

    # 确定模型类型
    model_type = args.model if args.model else config['training']['model_type']

    # 如果命令行指定了 epochs，覆盖 config
    if args.epochs is not None:
        config['cnn']['epochs'] = args.epochs

    print("=" * 50)
    print("  MNIST Digit Recognizer")
    print(f"  Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 50)

    if args.test:
        # 仅测试模式
        acc = test_model(config, model_type)
    else:
        # 训练 + 测试模式
        if model_type == 'random_forest':
            acc = train_random_forest(config)
        elif model_type == 'cnn':
            acc = train_cnn(config)
        else:
            raise ValueError(f"Unknown model type: {model_type}")

    if acc is not None:
        print(f"\nFinal Test Accuracy: {acc:.4f} ({acc * 100:.2f}%)")
    return acc


if __name__ == "__main__":
    main()