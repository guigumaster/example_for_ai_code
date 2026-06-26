"""
MNIST Digit Recognizer — 训练/验证/测试全流程 (PyTorch LeNet-5 优化版 + GPU)

包含:
  1. 加载数据并拆分训练/验证/测试集
  2. LeNet-5 优化版 CNN 训练 (含数据增强、混合精度、LR Scheduler、Early Stopping)
  3. 验证集评估
  4. 最终在 held-out 测试集上评估 (真正的测试)
  5. 模型保存
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_and_split_data
from src.models import PyTorchCNNModel
from src.utils import print_evaluation_results


def main():
    print("=" * 60)
    print(" MNIST Digit Recognizer — LeNet-5 CNN Optimized + GPU")
    print("=" * 60)

    project_root = Path(__file__).parent

    # ========== 1. 加载数据并拆分训练/验证/测试集 ==========
    print("\n" + "=" * 50)
    print(" [Step 1] 加载数据并拆分训练/验证/测试集")
    print("=" * 50)
    X_train, y_train, X_val, y_val, X_test, y_test = load_and_split_data(
        str(project_root / 'data' / 'train.csv'),
        str(project_root / 'data' / 'val.csv'),
        test_size=0.5,       # 原 val.csv (8400) → val (4200) + test (4200)
        normalize=True,
        random_state=42,
    )

    # ========== 2. 训练 LeNet-5 优化版 CNN ==========
    print("\n" + "=" * 50)
    print(" [Step 2] 训练 LeNet-5 优化版 CNN")
    print("=" * 50)
    model = PyTorchCNNModel(
        learning_rate=1e-3,
        batch_size=64,
        epochs=20,
        random_state=42,
        weight_decay=1e-4,
        use_augmentation=True,
        use_mixed_precision=True,
        early_stopping_patience=5,
    )
    model.train(X_train, y_train, X_val, y_val)

    # ========== 3. 验证集评估 ==========
    print("\n" + "=" * 50)
    print(" [Step 3] 验证集评估")
    print("=" * 50)
    val_results = model.evaluate(X_val, y_val)
    print_evaluation_results(val_results, title="验证集")

    # ========== 4. 测试集评估 (真正的 held-out 测试) ==========
    print("\n" + "=" * 50)
    print(" [Step 4] 测试集评估 (held-out)")
    print("=" * 50)
    test_results = model.evaluate(X_test, y_test)
    print_evaluation_results(test_results, title="测试集")

    # ========== 5. 保存模型 ==========
    print("\n" + "=" * 50)
    print(" [Step 5] 保存模型")
    print("=" * 50)
    import torch
    save_dir = project_root / "output" / "models"
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / "lenet5_mnist.pth"
    # 保存完整模型 (含结构) 以便推理时无需重新定义
    torch.save({
        'model_state_dict': model.model.state_dict(),
        'val_accuracy': val_results['accuracy_pct'],
        'test_accuracy': test_results['accuracy_pct'],
        'training_time': model.training_time,
        'epochs_trained': model.stopped_epoch,
    }, save_path)
    print(f"  模型已保存至: {save_path}")

    # ========== 最终报告 ==========
    print("\n" + "=" * 60)
    print(" 📊 最终报告")
    print("=" * 60)
    print(f"  训练设备:        {model.device}")
    print(f"  混合精度:        {'启用' if model.amp_enabled else '未启用'}")
    print(f"  数据增强:        {'启用' if model.use_augmentation else '未启用'}")
    print(f"  训练耗时:        {model.training_time:.2f}s")
    print(f"  训练轮数:        {model.stopped_epoch}/{model.epochs}")
    print(f"  验证集准确率:    {val_results['accuracy_pct']:.2f}%")
    print(f"  测试集准确率:    {test_results['accuracy_pct']:.2f}%")
    print("=" * 60)

    return test_results['accuracy']


if __name__ == "__main__":
    main()