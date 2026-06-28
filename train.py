"""
MNIST Digit Recognizer - 训练脚本（使用 LeNet-5 CNN）
优化功能:
  - 每个 epoch 打印 loss（不在每个 epoch 中做验证，只在最后评估以节省时间）
  - 学习率调度 (StepLR)
  - CPU 多线程加速
  - 训练结束后保存 checkpoint
"""

import sys
import os
import time
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import torch

from src.data import load_mnist_data
from src.models import LeNet5Classifier
from src.utils import print_evaluation_results


def load_config(config_path="configs/config.yaml"):
    """加载 YAML 配置文件"""
    config_path = Path(__file__).parent / config_path
    if config_path.exists():
        with open(config_path, "r") as f:
            return yaml.safe_load(f)
    return {}


def main():
    print("=" * 50)
    print("MNIST Digit Recognizer - LeNet-5 CNN")
    print("=" * 50)

    # 加载配置
    config = load_config()
    train_cfg = config.get("training", {})

    # CPU 优化：设置多线程（使用合理线程数，避免过多线程导致开销）
    cpu_count = min(os.cpu_count() or 4, 16)
    torch.set_num_threads(cpu_count)

    # 检测设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print(f"[INFO] Using CPU with {cpu_count} threads")

    # 加载数据
    data_dir = Path(__file__).parent / "data"
    X_train, y_train, X_val, y_val = load_mnist_data(
        str(data_dir / "train.csv"),
        str(data_dir / "val.csv"),
        normalize=True
    )

    # 训练 LeNet-5（每个 epoch 打印 loss，不在训练中验证以节省时间）
    model = LeNet5Classifier(
        num_classes=config.get("model", {}).get("num_classes", 10),
        learning_rate=train_cfg.get("learning_rate", 1e-3),
        batch_size=train_cfg.get("batch_size", 128),
        num_epochs=train_cfg.get("num_epochs", 10),
        device=device,
    )

    # 训练（不传验证集，以节省 CPU 时间。验证在最后单独做）
    train_start = time.time()
    model.train(X_train, y_train)
    train_total = time.time() - train_start
    print(f"\nTotal training time: {train_total:.2f}s")

    # 在验证集上最终评估
    print("\n" + "=" * 50)
    print("Final Evaluation on Validation Set")
    print("=" * 50)
    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    return results["accuracy"]


if __name__ == "__main__":
    main()