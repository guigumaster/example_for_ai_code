"""
MNIST Digit Recognizer — 模型评估脚本

加载已训练的 CNN 模型并在验证集上评估性能。

用法:
  python evaluate.py                              # 使用默认模型路径
  python evaluate.py --model-path models/lenet5_mnist.pth
  python evaluate.py --baseline                   # 运行 Random Forest 基线
"""

import sys
import argparse
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml

from src.data import load_mnist_data, create_dataloaders
from src.models import LeNet5CNN, CNNTrainer, RandomForestClassifierModel
from src.utils import print_evaluation_results, print_gpu_info, print_model_summary


def parse_args():
    parser = argparse.ArgumentParser(description="MNIST 模型评估")
    parser.add_argument('--model-path', type=str, default='models/lenet5_mnist.pth',
                        help='训练好的模型权重路径')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='配置文件路径')
    parser.add_argument('--baseline', action='store_true',
                        help='运行 Random Forest 基线评估')
    parser.add_argument('--no-cuda', action='store_true',
                        help='强制使用 CPU')
    return parser.parse_args()


def evaluate_cnn(args, config):
    """加载训练好的 CNN 模型并评估"""
    device = torch.device('cpu') if args.no_cuda else \
             torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print_gpu_info()

    val_csv = config['data']['val_path']
    batch_size = config['training']['batch_size']
    num_workers = config['training']['num_workers']

    # 加载数据
    _, val_loader = create_dataloaders(
        train_csv=config['data']['train_path'],
        val_csv=val_csv,
        batch_size=batch_size,
        num_workers=num_workers
    )

    # 创建模型并加载权重
    cnn_config = config['model']['cnn']
    model = LeNet5CNN(
        num_classes=cnn_config['num_classes'],
        use_batchnorm=cnn_config['use_batchnorm'],
        dropout_rate=cnn_config['dropout_rate']
    )

    trainer = CNNTrainer(model, device=device)
    trainer.load(args.model_path)

    print_model_summary(model)

    # 评估
    results = trainer.evaluate(val_loader)
    print_evaluation_results(results)

    print(f"\nModel: {args.model_path}")
    print(f"Best val accuracy (from training): {trainer.best_val_acc:.2f}%")

    return results


def evaluate_baseline(config):
    """运行 Random Forest 基线评估"""
    rf_config = config['random_forest']
    X_train, y_train, X_val, y_val = load_mnist_data(
        config['data']['train_path'],
        config['data']['val_path'],
        normalize=rf_config['normalize']
    )

    model = RandomForestClassifierModel(
        n_estimators=rf_config['n_estimators'],
        random_state=rf_config['random_state']
    )
    model.train(X_train, y_train)
    results = model.evaluate(X_val, y_val)
    print_evaluation_results(results)

    print(f"\nBaseline accuracy: {results['accuracy_pct']:.2f}%")
    return results


def main():
    args = parse_args()
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if args.baseline:
        results = evaluate_baseline(config)
    else:
        if not Path(args.model_path).exists():
            print(f"Model not found: {args.model_path}")
            print("Please train the model first: python train.py")
            sys.exit(1)
        results = evaluate_cnn(args, config)

    return results['accuracy']


if __name__ == "__main__":
    main()