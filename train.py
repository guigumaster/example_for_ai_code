"""
MNIST Digit Recognizer - 训练脚本（优化版）

Key improvements over baseline:
  1. Fix: 修复数据加载中重复除以 255 的 bug（CSV 数据已归一化到 [0,1]）
  2. Speed: 并行 HOG 特征提取（joblib.Parallel），加速 2x+
  3. Info: PCA 组件数提升至 200，保留 91%+ 方差（原 80%）
  4. Accuracy: 优化 LightGBM 超参数（更慢学习率、更多轮次、正则化）
  5. Completeness: 模型序列化（pickle + booster txt）
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_mnist_data
from src.models import HOGPCALightGBMModel
from src.utils import print_evaluation_results


def main():
    print("=" * 58)
    print("  MNIST Digit Recognizer — HOG + PCA + LightGBM (Optimized)")
    print("=" * 58)

    # ======================== 1. 加载数据 ========================
    print("\n" + "-" * 50)
    print("Step 1: Load data")
    print("-" * 50)
    X_train, y_train, X_val, y_val = load_mnist_data(
        'data/train.csv',
        'data/val.csv',
        normalize=True
    )
    print(f"  Train: {len(X_train)} samples")
    print(f"  Val:   {len(X_val)} samples")

    # ======================== 2. 训练模型 ========================
    print("\n" + "-" * 50)
    print("Step 2: Train HOG + PCA + LightGBM")
    print("-" * 50)

    model = HOGPCALightGBMModel(
        # HOG 参数
        hog_orientations=9,
        hog_pixels_per_cell=(4, 4),
        hog_cells_per_block=(2, 2),
        # PCA 参数：提升到 200 以保留更多信息（原 120 仅保留 ~80%）
        pca_components=200,
        # LightGBM 参数
        lgb_n_estimators=500,
        lgb_learning_rate=0.05,
        lgb_num_leaves=47,
        lgb_subsample=0.8,
        lgb_colsample_bytree=0.8,
        lgb_min_child_samples=20,
        lgb_reg_alpha=0.1,
        lgb_reg_lambda=0.1,
        lgb_random_state=42,
        n_jobs=-1,
    )

    t_start = time.time()
    model.train(X_train, y_train, X_val, y_val)
    total_time = time.time() - t_start

    # ======================== 3. 保存模型 ========================
    print("\n" + "-" * 50)
    print("Step 3: Save model")
    print("-" * 50)
    model_path = model.save_model('models')

    # ======================== 4. 验证集评估 ========================
    print("\n" + "-" * 50)
    print("Step 4: Validation evaluation")
    print("-" * 50)
    val_results = model.evaluate(X_val, y_val)
    print_evaluation_results(val_results)

    # ======================== 5. 汇总 ========================
    print("\n" + "=" * 58)
    print("  Summary")
    print("=" * 58)
    print(f"  Total time:              {total_time:.2f}s")
    print(f"  HOG feature extraction:  {val_results['feature_time']:.2f}s")
    print(f"  LightGBM training:       {val_results['training_time']:.2f}s")
    print(f"  HOG feature dimension:   {val_results['hog_feature_dim']}")
    print(f"  PCA reduced dimension:   {val_results['pca_feature_dim']}")
    print(f"  Validation accuracy:     {val_results['accuracy_pct']:.2f}%")
    print(f"  Model saved to:          {model_path}")
    print("=" * 58)

    return val_results['accuracy']


if __name__ == "__main__":
    main()