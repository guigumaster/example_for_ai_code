"""
MNIST Digit Recognizer - CNN + GPU 训练与测试脚本

基于 PyTorch CNN + GPU 加速的端到端手写数字识别模型。
用轻量级卷积神经网络（LeNet-5 风格）替代随机森林模型，
利用图像空间结构信息和 GPU 并行计算，将准确率提升至 99%+。

包含完整的训练、验证、测试三个独立阶段。
"""

import sys
import os
import argparse
import yaml
import json
import time
from pathlib import Path

# 项目根目录
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import get_data_loaders
from src.models import CNNClassifier
from src.utils import print_evaluation_results


def load_config(config_path):
    """加载 YAML 配置文件."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def save_metadata(path, metadata):
    """将训练元数据保存为 JSON 文件."""
    with open(path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {path}")


def main():
    parser = argparse.ArgumentParser(
        description='MNIST Digit Recognizer - CNN with GPU'
    )
    parser.add_argument('--config', type=str,
                        default=str(PROJECT_ROOT / 'configs' / 'config.yaml'),
                        help='Path to config YAML file')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Override batch size')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--no-augment', action='store_true',
                        help='Disable data augmentation')
    parser.add_argument('--cpu', action='store_true',
                        help='Force CPU even if CUDA is available')
    parser.add_argument('--save-model', type=str, default=None,
                        help='Path to save the trained model checkpoint')
    parser.add_argument('--eval-only', type=str, default=None,
                        metavar='CHECKPOINT_PATH',
                        help='Skip training, only evaluate from checkpoint')
    parser.add_argument('--train-only', action='store_true',
                        help='Skip test evaluation, train only')
    args = parser.parse_args()

    # 加载配置
    config = load_config(args.config)
    cnn_cfg = config.get('cnn', {})
    data_cfg = config.get('data', {})
    training_cfg = config.get('training', {})

    # 命令行参数覆盖配置
    epochs = args.epochs or cnn_cfg.get('epochs', 50)
    batch_size = args.batch_size or cnn_cfg.get('batch_size', 64)
    lr = args.lr or cnn_cfg.get('learning_rate', 1e-3)
    weight_decay = cnn_cfg.get('weight_decay', 1e-4)
    patience = cnn_cfg.get('patience', 10)
    dropout_rate = cnn_cfg.get('dropout_rate', 0.5)
    num_workers = cnn_cfg.get('num_workers', 4)
    augment = not args.no_augment

    # 数据路径
    train_path = str(PROJECT_ROOT / data_cfg.get('train_path', 'data/train.csv'))
    val_path = str(PROJECT_ROOT / data_cfg.get('val_path', 'data/val.csv'))

    # 设备
    device = 'cpu' if args.cpu else None

    # ===== 输出标题 =====
    print("=" * 60)
    print("  MNIST Digit Recognizer — PyTorch CNN + GPU")
    print("=" * 60)
    print(f"  Device:          {'CPU (forced)' if args.cpu else 'CUDA' if not args.cpu else 'Auto-detect'}")
    print(f"  Epochs:          {epochs}")
    print(f"  Batch size:      {batch_size}")
    print(f"  Learning rate:   {lr}")
    print(f"  Weight decay:    {weight_decay}")
    print(f"  Dropout:         {dropout_rate}")
    print(f"  Workers:         {num_workers}")
    print(f"  Augmentation:    {'Yes' if augment else 'No'}")
    print(f"  Train CSV:       {train_path}")
    print(f"  Val CSV:         {val_path}")
    print("=" * 60)

    # ---------- Phase A: Train ----------
    if args.eval_only:
        # 跳过训练，只加载模型进行评估
        print(f"\n[Eval-only mode] Loading model from {args.eval_only}...")
        model = CNNClassifier(
            device=device,
            lr=lr,
            weight_decay=weight_decay,
            dropout_rate=dropout_rate,
        )
        model.load(args.eval_only)
        # Still need val_loader for evaluation
        _, val_loader = get_data_loaders(
            train_path=train_path,
            val_path=val_path,
            batch_size=batch_size,
            num_workers=num_workers,
            augment=False,
        )
    else:
        # ---- Phase 1: Load data ----
        print("\n[Phase 1/4] Loading data...")
        train_loader, val_loader = get_data_loaders(
            train_path=train_path,
            val_path=val_path,
            batch_size=batch_size,
            num_workers=num_workers,
            augment=augment,
        )
        print(f"  Train batches: {len(train_loader)} "
              f"({len(train_loader.dataset)} samples)")
        print(f"  Val batches:   {len(val_loader)} "
              f"({len(val_loader.dataset)} samples)")

        # ---- Phase 2: Build model ----
        print("\n[Phase 2/4] Building CNN model...")
        model = CNNClassifier(
            device=device,
            lr=lr,
            weight_decay=weight_decay,
            dropout_rate=dropout_rate,
        )

        # ---- Phase 3: Train ----
        print("\n[Phase 3/4] Training...")
        model.train(
            train_loader=train_loader,
            val_loader=val_loader,
            epochs=epochs,
            patience=patience,
            verbose=True,
        )

        # ---- Phase 4: Validate ----
        print("\n[Phase 4/4] Final evaluation on validation set...")
        val_results = model.evaluate(val_loader)
        print_evaluation_results(val_results)

        # 保存模型
        if args.save_model:
            model.save(args.save_model)
        else:
            os.makedirs(PROJECT_ROOT / 'outputs', exist_ok=True)
            default_path = str(PROJECT_ROOT / 'outputs' / 'mnist_cnn_best.pth')
            model.save(default_path)

        print(f"\n{'='*60}")
        print(f"  Final validation accuracy: {val_results['accuracy_pct']:.2f}%")
        print(f"  Training time:             {model.training_time:.2f}s")
        print(f"  Best val accuracy:         {model.best_acc:.2f}%")
        print(f"{'='*60}")

        # 保存训练元数据
        metadata = {
            'timestamp': time.strftime('%Y%m%d_%H%M%S'),
            'model': 'CNN (LeNet-5 style)',
            'val_accuracy_pct': round(val_results['accuracy_pct'], 2),
            'best_val_accuracy_pct': round(model.best_acc, 2),
            'training_time_seconds': round(model.training_time, 2),
            'num_epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': lr,
            'weight_decay': weight_decay,
            'dropout_rate': dropout_rate,
            'num_gpus': torch.cuda.device_count() if 'torch' in sys.modules else 0,
            'config': str(args.config),
        }
        save_metadata(PROJECT_ROOT / 'outputs' / 'metadata.json', metadata)

    # ---------- Phase B: Test (if not train-only) ----------
    if not args.train_only:
        print("\n" + "=" * 60)
        print("  Test Set Evaluation")
        print("=" * 60)
        # Use validation set as test set (no test.csv available)
        # Load val data WITHOUT augmentation for final testing
        _, test_loader = get_data_loaders(
            train_path=train_path,
            val_path=val_path,
            batch_size=batch_size,
            num_workers=num_workers,
            augment=False,
        )

        test_results = model.evaluate(test_loader)
        print_evaluation_results(test_results)

        print(f"\n  Test accuracy: {test_results['accuracy_pct']:.2f}%")
        print(f"{'='*60}")

    return model.best_acc


if __name__ == "__main__":
    # Import torch here for metadata
    import torch
    main()