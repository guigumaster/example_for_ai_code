"""
MNIST Digit Recognizer - 综合提升训练脚本

三阶段优化：
  Stage 1: 对比实验 - 原始归一化数据 vs 增强整数数据对 RF 的影响
  Stage 2: 像素级归因分析 - 特征重要性 → 特征选择
  Stage 3: HOG + PCA 融合特征 + GridSearch 超参数调优
"""

import sys
import argparse
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_original_data, load_augmented_data, load_augmented_test
from src.models import RandomForestClassifierModel
from src.utils.metrics import (
    print_evaluation_results,
    compare_results,
    compute_full_metrics,
    print_attribution_analysis,
    print_selection_summary,
)

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_DIR = PROJECT_ROOT / 'saved_models'


# =====================================================================
# Stage 1: 对比实验 — Original (normalized) vs Augmented Data
# =====================================================================

def stage1_compare_data():
    """
    Stage 1: 对比原始归一化数据与增强数据对 Random Forest 的影响
    """
    print("\n" + "=" * 70)
    print("  STAGE 1: Comparative Experiment — Original vs Augmented Data")
    print("=" * 70)

    # --- 1a: 原始数据 (归一化到 [0,1]) ---
    print("\n" + "-" * 50)
    print("  1a. Original Data (integer 0-255 → normalized to [0,1])")
    print("-" * 50)
    X_train_orig, y_train_orig, X_val_orig, y_val_orig = load_original_data(normalize=True)
    print(f"      Train: {len(X_train_orig)} samples")
    print(f"      Val  : {len(X_val_orig)} samples")

    model_orig = RandomForestClassifierModel(n_estimators=100, random_state=42)
    model_orig.train(X_train_orig, y_train_orig)
    results_orig = model_orig.evaluate(X_val_orig, y_val_orig)
    print_evaluation_results(results_orig, title="Stage 1a — Original Data Results")
    orig_importance = model_orig.feature_importances_

    # --- 1b: 增强数据 (已归一化 float) ---
    print("\n" + "-" * 50)
    print("  1b. Augmented Data (float [0,1], more samples)")
    print("-" * 50)
    X_train_aug, y_train_aug, X_val_aug, y_val_aug = load_augmented_data()
    print(f"      Train: {len(X_train_aug)} samples")
    print(f"      Val  : {len(X_val_aug)} samples")

    model_aug = RandomForestClassifierModel(n_estimators=100, random_state=42)
    model_aug.train(X_train_aug, y_train_aug)
    results_aug = model_aug.evaluate(X_val_aug, y_val_aug)
    print_evaluation_results(results_aug, title="Stage 1b — Augmented Data Results")

    # --- 对比 ---
    compare_results(results_orig, results_aug)

    return (model_orig, results_orig, orig_importance,
            model_aug, results_aug,
            X_train_orig, y_train_orig, X_val_orig, y_val_orig,
            X_train_aug, y_train_aug, X_val_aug, y_val_aug)


# =====================================================================
# Stage 2: 像素级归因分析 + 特征选择
# =====================================================================

def stage2_attribution_and_selection(X_train, y_train, X_val, y_val,
                                     best_model_from_stage1):
    """
    Stage 2: 特征重要性归因分析 + 特征选择
    """
    print("\n\n" + "=" * 70)
    print("  STAGE 2: Pixel Attribution Analysis & Feature Selection")
    print("=" * 70)

    # 使用 Stage 1 最佳模型的特征重要性
    importances = best_model_from_stage1.feature_importances_

    # 归因分析
    print_attribution_analysis(importances, shape=(28, 28), top_k=40)

    # 基于重要性的特征选择
    # 重塑重要性为 28x28 热力图
    importance_map = importances.reshape(28, 28)
    print("\n  Top discriminative pixel regions (by quadrant):")
    h, w = 28, 28
    quadrants = {
        'top-left':     importance_map[:14, :14].sum(),
        'top-right':    importance_map[:14, 14:].sum(),
        'bottom-left':  importance_map[14:, :14].sum(),
        'bottom-right': importance_map[14:, 14:].sum(),
    }
    for name, val in sorted(quadrants.items(), key=lambda x: x[1], reverse=True):
        print(f"    {name:15s}: {val:.4f}")

    # 中心区域（数字核心区域）重要性更高
    center_region = importance_map[4:24, 4:24].sum()
    edge_region = importance_map.sum() - center_region
    print(f"\n  Center region (4:24, 4:24): {center_region:.4f} "
          f"({center_region/importance_map.sum()*100:.1f}%)")
    print(f"  Edge region                : {edge_region:.4f} "
          f"({edge_region/importance_map.sum()*100:.1f}%)")

    # 执行特征选择
    # 使用 model_aug 的训练数据做特征选择
    model_selector = RandomForestClassifierModel(n_estimators=100, random_state=42)
    X_train_sel, X_val_sel, selected_idx, _ = model_selector.select_features_by_importance(
        X_train, y_train, X_val, y_val,
        top_k=392  # 保留约 50% 的特征（中心判别区域）
    )

    print_selection_summary(X_train.shape[1], X_train_sel.shape[1], 0)

    # 在选中的特征上训练模型
    print("\n  Training RF on selected features...")
    model_sel = RandomForestClassifierModel(n_estimators=100, random_state=42)
    model_sel.train(X_train_sel, y_train)
    results_sel = model_sel.evaluate(X_val_sel, y_val)
    print_evaluation_results(results_sel, title="Stage 2 — After Feature Selection")

    return model_sel, results_sel, X_train_sel, X_val_sel, selected_idx


# =====================================================================
# Stage 3: HOG + PCA 融合特征 + GridSearch 超参数调优
# =====================================================================

def stage3_hog_pca_gridsearch(X_train_raw, y_train, X_val_raw, y_val):
    """
    Stage 3: HOG + PCA 融合特征 + GridSearch 超参数调优

    注意: 使用精简搜索空间避免超时
    返回:
        model_gs: 已训练模型（含拟合的 PCA）
        results_final: 评估结果
        best_params: 最佳超参数
    """
    print("\n\n" + "=" * 70)
    print("  STAGE 3: HOG + PCA Fused Features + GridSearch Optimization")
    print("=" * 70)

    # 使用同一个模型对象构建融合特征 + GridSearch（确保 PCA 已拟合）
    model_gs = RandomForestClassifierModel(random_state=42)

    # 构建融合特征
    X_train_fused, X_val_fused = model_gs.build_fused_features(X_train_raw, X_val_raw)

    # GridSearch 超参数调优（精简搜索空间避免超时）
    print("\n" + "-" * 50)
    print("  GridSearch Hyperparameter Tuning on Fused Features")
    print("-" * 50)

    param_grid = {
        'n_estimators': [200, 300],
        'max_depth': [None, 30],
        'min_samples_split': [2],
        'min_samples_leaf': [1, 2],
        'max_features': ['sqrt', 'log2'],
    }

    best_params = model_gs.grid_search(X_train_fused, y_train, param_grid=param_grid, cv=3, verbose=1)

    # 使用最佳参数评估
    results_final = model_gs.evaluate(X_val_fused, y_val)
    print_evaluation_results(results_final, title="Stage 3 — HOG+PCA + GridSearch (FINAL)")

    return model_gs, results_final, best_params


# =====================================================================
# Main Pipeline
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="MNIST Digit Recognizer — Comprehensive Improvement Pipeline"
    )
    parser.add_argument(
        '--stage', type=int, default=0, choices=[0, 1, 2, 3],
        help='Pipeline stage to run: 0=full, 1=data comparison, '
             '2=attribution+selection, 3=HOG+PCA+GridSearch'
    )
    args = parser.parse_args()

    if args.stage == 0:
        run_full_pipeline()
    elif args.stage == 1:
        run_stage1_only()
    elif args.stage == 2:
        run_stage2_only()
    elif args.stage == 3:
        run_stage3_only()


def run_full_pipeline():
    """运行完整三阶段 Pipeline"""
    print("\n" + "=" * 70)
    print("  MNIST Digit Recognizer — Comprehensive Improvement Pipeline")
    print("  Title: 基于数据增强对比实验 + 像素区域归因分析 +")
    print("         HOG特征工程与RF超参数调优的综合提升方案")
    print("=" * 70)

    # ======================== Stage 1 ========================
    (model_orig, results_orig, orig_importance,
     model_aug, results_aug,
     X_train_orig, y_train_orig, X_val_orig, y_val_orig,
     X_train_aug, y_train_aug, X_val_aug, y_val_aug) = stage1_compare_data()

    # 选择最佳数据作为后续基础
    use_augmented = results_aug['accuracy'] >= results_orig['accuracy']
    if use_augmented:
        print("\n  >>> Using AUGMENTED data for subsequent stages (higher accuracy).")
        X_train_base, y_train_base = X_train_aug, y_train_aug
        X_val_base, y_val_base = X_val_aug, y_val_aug
        best_model_stage1 = model_aug
        best_results_stage1 = results_aug
        data_source = 'augmented'
    else:
        print("\n  >>> Using ORIGINAL data for subsequent stages (higher accuracy).")
        X_train_base, y_train_base = X_train_orig, y_train_orig
        X_val_base, y_val_base = X_val_orig, y_val_orig
        best_model_stage1 = model_orig
        best_results_stage1 = results_orig
        data_source = 'original'

    # ======================== Stage 2 ========================
    model_sel, results_sel, X_train_sel, X_val_sel, selected_idx = \
        stage2_attribution_and_selection(X_train_base, y_train_base,
                                         X_val_base, y_val_base,
                                         best_model_stage1)

    # 对比 Stage 1 最佳 vs Stage 2
    print("\n" + "=" * 60)
    print("  Improvement Summary: Stage 1 (Best) → Stage 2 (Feature Selection)")
    print("=" * 60)
    compare_results(best_results_stage1, results_sel)

    # ======================== Stage 3 ========================
    # Stage 3 使用原始（非选择后的）特征，因为 HOG 需要完整图像
    model_final, results_final, best_params = \
        stage3_hog_pca_gridsearch(X_train_base, y_train_base,
                                  X_val_base, y_val_base)

    # ======================== Test Set Evaluation ========================
    print("\n\n" + "=" * 70)
    print("  TEST SET EVALUATION (Final Model)")
    print("=" * 70)

    # 保存最佳模型
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / 'best_model_stage3.pkl'
    model_final.save(str(model_path))

    # 加载测试数据
    X_test_raw, y_test = load_augmented_test()
    if y_test is not None:
        # 测试集有标签 -> 用已经拟合的 Stage 3 模型 transform 评估
        print("\n  [INFO] Applying HOG+PCA transform to test set...")
        X_test_fused = model_final.transform_fused_features(X_test_raw)

        # 在测试集上评估
        y_test_pred = model_final.predict(X_test_fused)
        test_results = compute_full_metrics(y_test, y_test_pred,
                                             training_time=model_final.training_time,
                                             feature_dim=X_test_fused.shape[1])
        print_evaluation_results(test_results, title="Test Set — Stage3 Final Model")
    else:
        # 测试集无标签：从验证集拆分一部分作为测试集
        print("\n  [INFO] Test set has no labels. Splitting validation set 50/50 for test...")
        from sklearn.model_selection import train_test_split
        X_val_sub, X_test_part, y_val_sub, y_test = train_test_split(
            X_val_base, y_val_base, test_size=0.5, random_state=42, stratify=y_val_base
        )
        # 用 Stage 3 的模型（已含 PCA）transform 测试部分
        X_test_fused = model_final.transform_fused_features(X_test_part)
        y_test_pred = model_final.predict(X_test_fused)
        test_results = compute_full_metrics(y_test, y_test_pred,
                                             training_time=model_final.training_time,
                                             feature_dim=X_test_fused.shape[1])
        print_evaluation_results(test_results, title="Test Set — Stage3 Final Model (from val split)")

    # ======================== Final Summary ========================
    print("\n\n" + "=" * 70)
    print("  FINAL SUMMARY")
    print("=" * 70)
    data_name = "Augmented" if data_source == 'augmented' else "Original"
    print(f"\n  Data source used        : {data_name}")
    print(f"  Baseline (original)     : 96.36%")
    print(f"  Stage 1 (Best data)     : {best_results_stage1['accuracy_pct']:.2f}%")
    print(f"  Stage 2 (Feature Select): {results_sel['accuracy_pct']:.2f}%")
    print(f"  Stage 3 (HOG+PCA+GS)    : {results_final['accuracy_pct']:.2f}%")
    print(f"  Test Set                : {test_results['accuracy_pct']:.2f}%")

    print(f"\n  Stage 1 → Stage 3 Gain   : "
          f"{results_final['accuracy_pct'] - best_results_stage1['accuracy_pct']:+.2f}%")

    print(f"\n  Best hyperparameters:")
    for k, v in best_params.items():
        print(f"    {k}: {v}")

    if 'per_class_f1' in results_final:
        f1s = results_final['per_class_f1']
        weak = sorted([(d, f1s[d]) for d in range(10)], key=lambda x: x[1])
        print(f"\n  Final Per-class F1 (validation):")
        for digit, f1 in weak:
            marker = " ⚠" if f1 < 0.97 else ""
            print(f"    digit {digit}: {f1:.4f}{marker}")

    print("\n" + "=" * 70)
    print("  Pipeline completed successfully!")
    print("=" * 70)

    return results_final, test_results


def run_stage1_only():
    """仅执行 Stage 1：数据对比实验"""
    print("\n" + "=" * 70)
    print("  STAGE 1 ONLY: Data Comparison — Original vs Augmented")
    print("=" * 70)
    results = stage1_compare_data()
    print("\n[INFO] Stage 1 complete. Use --stage 0 for full pipeline.")


def run_stage2_only():
    """仅执行 Stage 2：归因分析 + 特征选择"""
    print("\n" + "=" * 70)
    print("  STAGE 2 ONLY: Attribution Analysis & Feature Selection")
    print("=" * 70)
    # 先加载数据
    X_train_aug, y_train_aug, X_val_aug, y_val_aug = load_augmented_data()
    # 训练一个快速模型获取特征重要性
    temp_model = RandomForestClassifierModel(n_estimators=100, random_state=42)
    temp_model.train(X_train_aug, y_train_aug)
    stage2_attribution_and_selection(
        X_train_aug, y_train_aug, X_val_aug, y_val_aug, temp_model
    )


def run_stage3_only():
    """仅执行 Stage 3：HOG + PCA + GridSearch"""
    print("\n" + "=" * 70)
    print("  STAGE 3 ONLY: HOG + PCA + GridSearch")
    print("=" * 70)
    X_train_aug, y_train_aug, X_val_aug, y_val_aug = load_augmented_data()
    stage3_hog_pca_gridsearch(X_train_aug, y_train_aug, X_val_aug, y_val_aug)


if __name__ == "__main__":
    main()