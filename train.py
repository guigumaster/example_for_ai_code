"""
MNIST Digit Recognizer - ResNet + SE 深度 CNN 训练与测试脚本

基于改进的 ResNet-SE 架构（含残差连接 + 通道注意力），
配合增强型数据增强、标签平滑、Mixup、TTA、学习率预热等策略，
全面提升手写数字识别准确率与鲁棒性。

包含完整的训练、验证、测试三个独立阶段。
"""

import sys
import os
import argparse
import yaml
import json
import time
from pathlib import Path
import torch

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
        description=(
            'MNIST Digit Recognizer - ResNet+SE CNN with GPU. '
            'Features: residual blocks, SE attention, label smoothing, '
            'Mixup, TTA, warmup + cosine LR.'
        )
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
    parser.add_argument('--no-tta', action='store_true',
                        help='Disable Test-Time Augmentation')
    parser.add_argument('--no-mixup', action='store_true',
                        help='Disable Mixup regularization')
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
    model_cfg = config.get('model', {})
    data_cfg = config.get('data', {})
    training_cfg = config.get('training', {})

    # 命令行参数覆盖配置
    epochs = args.epochs or model_cfg.get('epochs', 80)
    batch_size = args.batch_size or model_cfg.get('batch_size', 128)
    lr = args.lr or model_cfg.get('learning_rate', 1e-3)
    weight_decay = model_cfg.get('weight_decay', 1e-4)
    patience = model_cfg.get('patience', 10)
    dropout_rate = model_cfg.get('dropout_rate', 0.3)
    num_workers = model_cfg.get('num_workers', 4)
    augment = not args.no_augment
    tta_enabled = (not args.no_tta) and model_cfg.get('tta_enabled', True)
    mixup_alpha = 0.0 if args.no_mixup else model_cfg.get('mixup_alpha', 0.2)
    label_smoothing = model_cfg.get('label_smoothing', 0.1)
    warmup_epochs = model_cfg.get('warmup_epochs', 5)
    min_lr = model_cfg.get('min_lr', 1e-6)

    # 模型架构参数
    base_channels = model_cfg.get('base_channels', 32)
    block_counts = tuple(model_cfg.get('block_counts', [4, 4, 4]))
    se_ratio = model_cfg.get('se_ratio', 4)

    # 增强参数
    rotation_degrees = model_cfg.get('rotation_degrees', 10)
    translate = model_cfg.get('translate', 0.1)
    shear_degrees = model_cfg.get('shear_degrees', 5)
    random_erasing_prob = model_cfg.get('random_erasing_prob', 0.25)
    elastic_alpha = model_cfg.get('elastic_alpha', 36.0)
    elastic_sigma = model_cfg.get('elastic_sigma', 6.0)

    # TTA 参数
    tta_cfg = model_cfg.get('tta_transforms', {})
    tta_translate = (
        tta_cfg.get('translate_pixels', [0, 2])
        if isinstance(tta_cfg, dict) else [0, 2]
    )
    tta_rotations = (
        tta_cfg.get('rotation_degrees', [0, 5])
        if isinstance(tta_cfg, dict) else [0, 5]
    )

    # ===== GPU / CNN 优化设置 =====
    if not args.cpu and torch.cuda.is_available():
        # 启用 cuDNN auto-tuner：为当前卷积配置选择最快算法
        torch.backends.cudnn.benchmark = True
        # 启用 TF32 精度（Ampere 及更新 GPU），提升性能
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # 设置 GPU 设备
        torch.cuda.set_device(0)
        # channels_last 内存格式优化：对卷积操作有显著加速效果
        if hasattr(torch, '_channels_last'):
            torch.backends.cudnn.deterministic = False
        print(f"  CUDA available: {torch.cuda.device_count()} GPU(s)")
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        # 启用 cuDNN 融合模式（Ampere+ 架构）
        torch.backends.cudnn.allow_tf32 = True
        # 设置 float32 矩阵乘法精度为 'high'，在 H20 GPU 上获得最佳性能
        torch.set_float32_matmul_precision('high')
    else:
        # CPU 优化：限制线程数以减少开销
        cpu_count = os.cpu_count() or 4
        torch.set_num_threads(min(cpu_count, 8))

    # 数据路径
    train_path = str(PROJECT_ROOT / data_cfg.get('train_path', 'data/train.csv'))
    val_path = str(PROJECT_ROOT / data_cfg.get('val_path', 'data/val.csv'))

    # 设备
    device = 'cpu' if args.cpu else None

    # ===== 输出标题 =====
    print("=" * 64)
    print("  MNIST Digit Recognizer — ResNet + SE Attention CNN")
    print("=" * 64)
    print(f"  Device:            {'CPU (forced)' if args.cpu else 'CUDA' if not args.cpu else 'Auto-detect'}")
    print(f"  Epochs:            {epochs}")
    print(f"  Batch size:        {batch_size}")
    print(f"  Learning rate:     {lr}")
    print(f"  Weight decay:      {weight_decay}")
    print(f"  Dropout:           {dropout_rate}")
    print(f"  Workers:           {num_workers}")
    print(f"  Augmentation:      {'Yes' if augment else 'No'}")
    print(f"  TTA:               {'Yes' if tta_enabled else 'No'}")
    print(f"  Mixup alpha:       {mixup_alpha}")
    print(f"  Label smoothing:   {label_smoothing}")
    print(f"  Warmup epochs:     {warmup_epochs}")
    print(f"  Base channels:     {base_channels}")
    print(f"  Block counts:      {block_counts}")
    print(f"  SE ratio:          {se_ratio}")
    print(f"  Train CSV:         {train_path}")
    print(f"  Val CSV:           {val_path}")
    print("=" * 64)

    # ---------- Phase A: Train ----------
    if args.eval_only:
        # 跳过训练，只加载模型进行评估
        print(f"\n[Eval-only mode] Loading model from {args.eval_only}...")
        model = CNNClassifier(
            device=device,
            lr=lr,
            weight_decay=weight_decay,
            dropout_rate=dropout_rate,
            base_channels=base_channels,
            block_counts=block_counts,
            se_ratio=se_ratio,
            label_smoothing=label_smoothing,
            mixup_alpha=mixup_alpha,
            warmup_epochs=warmup_epochs,
            min_lr=min_lr,
            tta_enabled=tta_enabled,
            tta_translate_pixels=tta_translate,
            tta_rotation_degrees=tta_rotations,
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
        print("\n[Phase 1/4] Loading data (enhanced augmentation)...")
        train_loader, val_loader = get_data_loaders(
            train_path=train_path,
            val_path=val_path,
            batch_size=batch_size,
            num_workers=num_workers,
            augment=augment,
            rotation_degrees=rotation_degrees,
            translate=translate,
            shear_degrees=shear_degrees,
            random_erasing_prob=random_erasing_prob,
            elastic_alpha=elastic_alpha,
            elastic_sigma=elastic_sigma,
        )
        print(f"  Train batches: {len(train_loader)} "
              f"({len(train_loader.dataset)} samples)")
        print(f"  Val batches:   {len(val_loader)} "
              f"({len(val_loader.dataset)} samples)")

        # ---- Phase 2: Build model ----
        print("\n[Phase 2/4] Building ResNet-SE model...")
        model = CNNClassifier(
            device=device,
            lr=lr,
            weight_decay=weight_decay,
            dropout_rate=dropout_rate,
            base_channels=base_channels,
            block_counts=block_counts,
            se_ratio=se_ratio,
            label_smoothing=label_smoothing,
            mixup_alpha=mixup_alpha,
            warmup_epochs=warmup_epochs,
            min_lr=min_lr,
            tta_enabled=tta_enabled,
            tta_translate_pixels=tta_translate,
            tta_rotation_degrees=tta_rotations,
        )

        # ---- Phase 3: Train ----
        print("\n[Phase 3/4] Training (with warmup + cosine LR)...")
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
            default_path = str(
                PROJECT_ROOT / 'outputs' / 'mnist_cnn_se_best.pth'
            )
            model.save(default_path)

        print(f"\n{'='*64}")
        print(f"  Final validation accuracy: {val_results['accuracy_pct']:.2f}%")
        print(f"  Training time:             {model.training_time:.2f}s")
        print(f"  Best val accuracy:         {model.best_acc:.2f}%")
        print(f"{'='*64}")

        # 保存训练元数据
        metadata = {
            'timestamp': time.strftime('%Y%m%d_%H%M%S'),
            'model': 'ResNet-SE (ResNet + Squeeze-and-Excitation)',
            'base_channels': base_channels,
            'block_counts': list(block_counts),
            'se_ratio': se_ratio,
            'val_accuracy_pct': round(val_results['accuracy_pct'], 2),
            'best_val_accuracy_pct': round(model.best_acc, 2),
            'training_time_seconds': round(model.training_time, 2),
            'num_epochs': epochs,
            'batch_size': batch_size,
            'learning_rate': lr,
            'weight_decay': weight_decay,
            'dropout_rate': dropout_rate,
            'label_smoothing': label_smoothing,
            'mixup_alpha': mixup_alpha,
            'warmup_epochs': warmup_epochs,
            'tta_enabled': tta_enabled,
            'num_gpus': torch.cuda.device_count()
                if 'torch' in sys.modules else 0,
            'config': str(args.config),
        }
        save_metadata(PROJECT_ROOT / 'outputs' / 'metadata.json', metadata)

    # ---------- Phase B: Test (if not train-only) ----------
    if not args.train_only:
        print("\n" + "=" * 64)
        print("  Test Set Evaluation")
        print("=" * 64)
        # Use validation set as test set (no test.csv available)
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
        print(f"{'='*64}")

    return model.best_acc


if __name__ == "__main__":
    main()