"""
MNIST Digit Recognizer — PyTorch LeNet-5 CNN + GPU 加速训练脚本

改进：
- 使用 PyTorch LeNet-5 变体 CNN 替换 Random Forest
- 784 维向量 reshape 为 (1,28,28) 2D 图像
- 两个卷积层提取空间特征 + 三个全连接层分类
- Adam 优化器，batch_size=128，训练 15 epochs
- 数据增强：随机旋转 ±10°, 随机平移 ±0.1
- GPU 加速 (.to('cuda')) + 混合精度 (AMP)
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import yaml
from src.data import get_mnist_dataloaders
from src.models import CNNClassifier
from src.utils import print_evaluation_results


def main():
    print("=" * 60)
    print("MNIST Digit Recognizer — LeNet-5 CNN + GPU")
    print("=" * 60)

    # 加载配置
    config_path = Path(__file__).parent / 'configs' / 'config.yaml'
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    data_cfg = config['data']
    model_cfg = config['model']
    train_cfg = config['training']

    print(f"Data: {data_cfg['train_path']}, {data_cfg['val_path']}")

    # ── 1. 加载数据 ──────────────────────────────────────────
    print("\n[1/4] Loading data with DataLoader...")
    train_loader, val_loader = get_mnist_dataloaders(
        train_csv=data_cfg['train_path'],
        val_csv=data_cfg['val_path'],
        batch_size=train_cfg['batch_size'],
        num_workers=train_cfg.get('num_workers', 4),
        pin_memory=train_cfg.get('pin_memory', True),
    )
    print(f"  Train batches: {len(train_loader)}")
    print(f"  Val batches:   {len(val_loader)}")

    # ── 2. 创建模型 ──────────────────────────────────────────
    print("\n[2/4] Initializing LeNet-5 CNN...")
    model = CNNClassifier(
        num_classes=model_cfg['num_classes'],
        lr=model_cfg['learning_rate'],
        device=model_cfg.get('device', None),
        use_amp=model_cfg.get('use_amp', True),
    )

    # ── 3. 训练 ──────────────────────────────────────────────
    print("\n[3/4] Training...")
    history = model.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=train_cfg['epochs'],
    )

    # ── 4. 最终评估 ──────────────────────────────────────────
    print("\n[4/4] Final evaluation...")
    results = model.evaluate(val_loader)
    print_evaluation_results(results)

    # ── 保存模型 ─────────────────────────────────────────────
    save_dir = Path(__file__).parent / 'checkpoints'
    save_dir.mkdir(exist_ok=True)
    model_path = save_dir / 'lenet5_mnist.pth'
    torch_save = __import__('torch').save
    torch_save(model.model.state_dict(), model_path)
    print(f"\nModel saved to: {model_path}")

    return results['accuracy']


if __name__ == "__main__":
    main()