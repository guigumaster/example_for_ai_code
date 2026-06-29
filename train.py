"""
MNIST Digit Recognizer - 训练脚本 (CNN + GPU 加速版)

基于 PyTorch 的轻量级 CNN，利用 CUDA GPU 加速，
预期准确率 99.2%~99.5%，训练时间 < 20s (GPU)。
"""

import sys
import yaml
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_mnist_data_tensor
from src.models import CNNClassifier
from src.utils import print_evaluation_results


def load_config(config_path="configs/config.yaml"):
    """加载 YAML 配置文件"""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def main():
    print("=" * 50)
    print("MNIST Digit Recognizer - CNN + GPU")
    print("=" * 50)

    # 加载配置
    config = load_config()
    data_cfg = config["data"]
    model_cfg = config["model"]
    train_cfg = config["training"]

    # 加载数据（重塑为图像格式: N, 1, 28, 28）
    X_train, y_train, X_val, y_val = load_mnist_data_tensor(
        data_cfg["train_path"],
        data_cfg["val_path"],
        normalize=train_cfg.get("normalize", True),
    )
    print(f"Train: {len(X_train)} samples, shape: {X_train.shape}")
    print(f"Val:   {len(X_val)} samples, shape: {X_val.shape}\n")

    # 构建 CNN 模型
    model = CNNClassifier(
        batch_size=model_cfg.get("batch_size", 128),
        epochs=model_cfg.get("epochs", 12),
        learning_rate=model_cfg.get("learning_rate", 1e-3),
        weight_decay=model_cfg.get("weight_decay", 1e-4),
        random_state=model_cfg.get("random_state", 42),
    )
    print(f"Device: {model.device}")
    print()

    # 训练
    model.train(X_train, y_train)

    # 评估
    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    # 保存模型
    output_dir = Path("models")
    output_dir.mkdir(exist_ok=True)
    model_path = output_dir / "cnn_mnist.pth"
    model.save(str(model_path))

    return results["accuracy"]


if __name__ == "__main__":
    main()