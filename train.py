"""
MNIST Digit Recognizer - 改进版训练脚本
基于 HOG 特征工程 + 随机森林集成学习
包含：训练、验证、测试全流程 + 模型保存
"""

import sys
import os
import json
import pickle
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_mnist_data
from src.models import RandomForestClassifierModel
from src.utils import print_evaluation_results


def main():
    print("=" * 50)
    print("MNIST Digit Recognizer - HOG + Random Forest")
    print("=" * 50)

    project_root = Path(__file__).parent
    data_dir = project_root / 'data'
    model_dir = project_root / 'models'
    os.makedirs(model_dir, exist_ok=True)

    # ====================== 1. 加载训练/验证数据 ======================
    print("\n[Phase 1] Loading training and validation data...")
    X_train, y_train, X_val, y_val = load_mnist_data(
        str(data_dir / 'train.csv'),
        str(data_dir / 'val.csv'),
        normalize=True,
        use_hog=True,
        hog_kwargs=dict(pixels_per_cell=(7, 7),
                        cells_per_block=(2, 2),
                        orientations=9)
    )
    print(f"Feature dimension: {X_train.shape[1]}")

    # ====================== 2. 训练随机森林（优化参数 + HOG 特征）======================
    print("\n[Phase 2] Training Random Forest with optimized params + HOG features...")
    model = RandomForestClassifierModel(use_grid_search=False, random_state=42)
    model.train(X_train, y_train)

    # ====================== 3. 在验证集上评估 ======================
    print("\n[Phase 3] Evaluating on validation set...")
    val_results = model.evaluate(X_val, y_val)
    print_evaluation_results(val_results)
    print(f"Best hyperparameters: {val_results.get('best_params', 'N/A')}")

    # ====================== 4. 保存模型 ======================
    print("\n[Phase 4] Saving model...")
    model_path = model_dir / 'random_forest_mnist.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model.model, f)
    print(f"  Model saved to: {model_path}")

    # 保存最佳参数
    params_path = model_dir / 'best_params.json'
    best_params_serializable = {
        k: int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else str(v)
        for k, v in model.best_params_.items()
    }
    with open(params_path, 'w') as f:
        json.dump(best_params_serializable, f, indent=2)
    print(f"  Best params saved to: {params_path}")

    # ====================== 5. 拆分测试集（从 val 中拆分 50% 作为测试集）======================
    print("\n[Phase 5] Split val set into val+test for final evaluation...")
    from sklearn.model_selection import train_test_split
    X_test, X_val_final, y_test, y_val_final = train_test_split(
        X_val, y_val, test_size=0.5, random_state=42, stratify=y_val
    )
    print(f"  Final validation set: {len(X_val_final)} samples")
    print(f"  Test set:            {len(X_test)} samples")

    # 在最终验证集上评估
    print("\n[Phase 6] Final evaluation on validation set...")
    final_val_results = model.evaluate(X_val_final, y_val_final)
    print_evaluation_results(final_val_results)

    # 在测试集上评估
    print("\n[Phase 7] Final evaluation on test set...")
    test_results = model.evaluate(X_test, y_test)
    print_evaluation_results(test_results)

    print(f"\n{'=' * 50}")
    print(f"Training complete!")
    print(f"  Val accuracy:   {final_val_results['accuracy']:.4f} ({final_val_results['accuracy_pct']:.2f}%)")
    print(f"  Test accuracy:  {test_results['accuracy']:.4f} ({test_results['accuracy_pct']:.2f}%)")
    print(f"  Model saved to: {model_path}")
    print(f"{'=' * 50}")

    return test_results['accuracy']


if __name__ == "__main__":
    main()