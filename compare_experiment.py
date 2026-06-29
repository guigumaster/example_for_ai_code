#!/usr/bin/env python3
"""
基于特征重要性归因分析的对比实验与模型优化

流程：
  1. 分别用原始数据 (original) 和增强数据 (augmented) 训练 RandomForest
  2. 提取并可视化 784 维像素重要性热力图，聚焦短板类别 3/5/8/9
  3. 对比两类数据的准确率与各类别 F1 分数
  4. 基于归因结果保留 Top-K (150~200) 重要像素，构建降维特征集
  5. 在增强数据上训练更高效、抗噪的随机森林模型
  6. 完整对比：original baseline vs augmented baseline vs optimized (降维)
"""

import os
import sys
import time
import numpy as np

# ── 项目根目录 ──────────────────────────────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data import load_data_by_type, get_feature_names
from src.models import RandomForestClassifierModel
from src.utils import (
    print_evaluation_results,
    train_and_extract_importance,
    plot_importance_heatmap,
    plot_side_by_side_heatmap,
    select_top_k_features,
    plot_retention_curve,
    evaluate_model,
    print_comparison_results,
    print_dimension_reduction_results,
    plot_confusion_matrix,
    plot_f1_comparison,
    plot_accuracy_comparison,
)

# ── 路径定义 ────────────────────────────────────────────────────────
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)
HEATMAP_DIR = os.path.join(OUTPUT_DIR, 'heatmaps')
os.makedirs(HEATMAP_DIR, exist_ok=True)

# 模型超参数
N_ESTIMATORS = 100
RANDOM_STATE = 42
TOP_K = 180  # 保留 Top-180 重要像素


# ============================================================
# Step 1: 训练基线模型
# ============================================================

def train_baseline(data_type):
    """
    在指定数据类型上训练基线 RandomForest 模型

    Args:
        data_type: 'original' 或 'augmented'

    Returns:
        model, results_dict, X_train, y_train, X_val, y_val
    """
    print("\n" + "=" * 70)
    print(f"[Step 1] Training Baseline on {data_type.upper()} data")
    print("=" * 70)

    X_train, y_train, X_val, y_val, X_test, y_test = load_data_by_type(
        data_type, normalize=True
    )
    print(f"  Train: {len(X_train)} samples, Val: {len(X_val)} samples")

    model = RandomForestClassifierModel(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
    start = time.time()
    model.train(X_train, y_train)
    train_time = time.time() - start

    results = evaluate_model(model.model, X_val, y_val)
    results['train_time'] = train_time
    print_evaluation_results(results)

    # 保存混淆矩阵
    cm_path = os.path.join(OUTPUT_DIR, f'cm_{data_type}_baseline.png')
    plot_confusion_matrix(
        results['confusion_matrix'],
        title=f'Confusion Matrix - {data_type.title()} Data Baseline',
        save_path=cm_path
    )

    return model, results, X_train, y_train, X_val, y_val


# ============================================================
# Step 2: 归因分析
# ============================================================

def attribution_analysis(model_orig, model_aug, X_train_aug, y_train_aug):
    """
    Step 2: 归因分析 —— 提取并可视化 784 维像素重要性热力图
    并聚焦短板类别 (3, 5, 8, 9) 进行专项分析
    """
    print("\n" + "=" * 70)
    print("[Step 2] Attribution Analysis - Feature Importance Heatmaps")
    print("=" * 70)

    imp_orig = model_orig.model.feature_importances_
    imp_aug = model_aug.model.feature_importances_
    feature_names = get_feature_names()

    # 2a: 全局热力图
    plot_importance_heatmap(
        imp_orig,
        title='Global Pixel Importance - Original Data',
        save_path=os.path.join(HEATMAP_DIR, 'global_importance_original.png'),
    )
    plot_importance_heatmap(
        imp_aug,
        title='Global Pixel Importance - Augmented Data',
        save_path=os.path.join(HEATMAP_DIR, 'global_importance_augmented.png'),
    )

    # 2b: 并排对比
    plot_side_by_side_heatmap(
        imp_orig, imp_aug,
        label1='Original Data', label2='Augmented Data',
        title='Importance Comparison: Original vs Augmented',
        save_path=os.path.join(HEATMAP_DIR, 'importance_comparison.png'),
    )

    # 2c: 累积重要性曲线
    plot_retention_curve(
        imp_aug,
        save_path=os.path.join(HEATMAP_DIR, 'retention_curve_augmented.png'),
    )
    plot_retention_curve(
        imp_orig,
        save_path=os.path.join(HEATMAP_DIR, 'retention_curve_original.png'),
    )

    # 2d: 短板类别 (3, 5, 8, 9) 专项 One-vs-Rest 分析
    weak_classes = [3, 5, 8, 9]
    from sklearn.ensemble import RandomForestClassifier as SKRF

    for cls in weak_classes:
        y_binary = (y_train_aug == cls).astype(int)
        rf_cls = SKRF(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE, n_jobs=-1)
        rf_cls.fit(X_train_aug, y_binary)
        imp_cls = rf_cls.feature_importances_

        plot_importance_heatmap(
            imp_cls,
            title=f'Pixel Importance for Digit {cls} (One-vs-Rest)',
            save_path=os.path.join(HEATMAP_DIR, f'importance_digit_{cls}.png'),
        )

        # 打印 Top-20 像素
        top_idx = np.argsort(imp_cls)[::-1][:20]
        print(f"\n  Top-20 important pixels for digit {cls}:")
        for i, idx in enumerate(top_idx):
            print(f"    {i + 1:2d}. {feature_names[idx]} (importance={imp_cls[idx]:.6f})")

    print(f"\n  All heatmaps saved to {HEATMAP_DIR}")
    return imp_orig, imp_aug, feature_names


# ============================================================
# Step 3: 对比原始 vs 增强
# ============================================================

def comparison_original_vs_augmented(results_orig, results_aug):
    """
    Step 3: 对比原始 vs 增强数据的准确率与各类别 F1 分数
    """
    print("\n" + "=" * 70)
    print("[Step 3] Comparison: Original vs Augmented Data")
    print("=" * 70)

    print_comparison_results(results_orig, results_aug)

    # F1 对比柱状图
    plot_f1_comparison(
        results_orig['f1_per_class'],
        results_aug['f1_per_class'],
        label_orig='Original',
        label_aug='Augmented',
        title='Per-class F1: Original vs Augmented Data',
        save_path=os.path.join(OUTPUT_DIR, 'f1_comparison_orig_vs_aug.png'),
    )

    # 准确率对比
    plot_accuracy_comparison(
        {'Original': results_orig['accuracy_pct'],
         'Augmented': results_aug['accuracy_pct']},
        title='Accuracy: Original vs Augmented Data',
        save_path=os.path.join(OUTPUT_DIR, 'accuracy_comparison_orig_vs_aug.png'),
    )

    print(f"[Done] Comparison plots saved to {OUTPUT_DIR}")


# ============================================================
# Step 4: 特征选择降维 & 优化模型
# ============================================================

def feature_selection_and_optimization(imp_aug, X_train, y_train, X_val, y_val, feature_names):
    """
    Step 4: 基于归因结果保留 Top-K 重要像素，构建降维特征集
    """
    print("\n" + "=" * 70)
    print(f"[Step 4] Feature Selection & Model Optimization (Top-{TOP_K} features)")
    print("=" * 70)

    # 选择 Top-K 特征
    selected_features, selected_indices = select_top_k_features(imp_aug, feature_names, k=TOP_K)
    print(f"  Selected {len(selected_features)} features out of {len(feature_names)}")
    print(f"  Top-10 features: {selected_features[:10]}")

    # 保存选中特征列表
    feat_path = os.path.join(OUTPUT_DIR, 'selected_topk_features.txt')
    with open(feat_path, 'w') as f:
        f.write(f'# Top-{TOP_K} features selected by RandomForest feature_importances_\n')
        f.write(f'# Sorted by importance (descending)\n\n')
        for i, feat in enumerate(selected_features):
            f.write(f'{i + 1},{feat},{imp_aug[selected_indices[i]]:.8f}\n')
    print(f"  Feature list saved to {feat_path}")

    # 构建降维数据集
    X_train_red = X_train[:, selected_indices]
    X_val_red = X_val[:, selected_indices]
    print(f"  Reduced feature shape: train {X_train_red.shape}, val {X_val_red.shape}")

    # 训练优化模型
    model_opt = RandomForestClassifierModel(n_estimators=N_ESTIMATORS, random_state=RANDOM_STATE)
    start = time.time()
    model_opt.train(X_train_red, y_train)
    opt_train_time = time.time() - start

    results_opt = evaluate_model(model_opt.model, X_val_red, y_val)
    results_opt['train_time'] = opt_train_time
    print_evaluation_results(results_opt)

    # 保存混淆矩阵
    plot_confusion_matrix(
        results_opt['confusion_matrix'],
        title=f'Confusion Matrix - Optimized (Top-{TOP_K} Features)',
        save_path=os.path.join(OUTPUT_DIR, 'cm_optimized_topk.png'),
    )

    # 保存模型信息
    info_path = os.path.join(OUTPUT_DIR, 'optimized_model_info.txt')
    with open(info_path, 'w') as f:
        f.write(f'# Optimized Model Info\n')
        f.write(f'# Feature count: {TOP_K}\n')
        f.write(f'# n_estimators: {N_ESTIMATORS}\n')
        f.write(f'# random_state: {RANDOM_STATE}\n')
        f.write(f'# Training time: {opt_train_time:.2f}s\n')
        f.write(f'# Validation accuracy: {results_opt["accuracy_pct"]:.2f}%\n')

    return model_opt, results_opt, selected_features, selected_indices


# ============================================================
# Step 5: 完整对比
# ============================================================

def full_comparison(results_orig, results_aug, results_opt):
    """
    Step 5: 完整对比 —— Original Baseline vs Augmented Baseline vs Optimized
    """
    print("\n" + "=" * 70)
    print("[Step 5] Full Comparison: Original vs Augmented vs Optimized (Top-K)")
    print("=" * 70)

    print_dimension_reduction_results(results_aug, results_opt)

    # 三组准确率对比柱状图
    plot_accuracy_comparison(
        {'Original\nBaseline': results_orig['accuracy_pct'],
         'Augmented\nBaseline': results_aug['accuracy_pct'],
         f'Optimized\n(Top-{TOP_K})': results_opt['accuracy_pct']},
        title='Accuracy Comparison: Three Experiments',
        save_path=os.path.join(OUTPUT_DIR, 'accuracy_comparison_full.png'),
    )

    # F1 对比：Augmented Baseline vs Optimized
    plot_f1_comparison(
        results_aug['f1_per_class'],
        results_opt['f1_per_class'],
        label_orig='Augmented Baseline (784d)',
        label_aug=f'Optimized (Top-{TOP_K})',
        title='Per-class F1: Augmented Baseline vs Optimized',
        save_path=os.path.join(OUTPUT_DIR, 'f1_comparison_full.png'),
    )

    # 打印训练时间对比
    print(f"\nTraining Time Comparison:")
    print(f"  Original Baseline:  {results_orig.get('train_time', 0):.2f}s")
    print(f"  Augmented Baseline: {results_aug.get('train_time', 0):.2f}s")
    print(f"  Optimized (Top-K):  {results_opt.get('train_time', 0):.2f}s")

    # 汇总报告
    summary_path = os.path.join(OUTPUT_DIR, 'comparison_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("Comparison Summary Report\n")
        f.write("=" * 70 + "\n\n")

        header = f"{'Experiment':<35} {'Accuracy(%)':<15} {'Train Time(s)':<15}\n"
        f.write(header)
        f.write("-" * 65 + "\n")

        for name, res in [('Original Baseline (784d)', results_orig),
                          ('Augmented Baseline (784d)', results_aug),
                          (f'Optimized (Top-{TOP_K})', results_opt)]:
            f.write(f"{name:<35} {res['accuracy_pct']:<15.2f} {res.get('train_time', 0):<15.2f}\n")

        f.write("\nPer-class F1 Scores:\n")
        f.write(f"{'Class':<10} {'Original':<15} {'Augmented':<15} {'Optimized':<15}\n")
        f.write("-" * 55 + "\n")
        for i in range(10):
            f.write(f"{i:<10} {results_orig['f1_per_class'][i]:<15.4f} "
                    f"{results_aug['f1_per_class'][i]:<15.4f} "
                    f"{results_opt['f1_per_class'][i]:<15.4f}\n")

    print(f"\n[Summary] Full comparison report saved to {summary_path}")


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("  Feature Importance Attribution Analysis & Model Optimization")
    print("  MNIST Digit Recognizer - RandomForest")
    print("=" * 70)

    # Step 1a: Original Baseline
    model_orig, results_orig, X_train_orig, y_train_orig, X_val_orig, y_val_orig = \
        train_baseline('original')

    # Step 1b: Augmented Baseline
    model_aug, results_aug, X_train_aug, y_train_aug, X_val_aug, y_val_aug = \
        train_baseline('augmented')

    # Step 2: Attribution Analysis
    imp_orig, imp_aug, feature_names = attribution_analysis(
        model_orig, model_aug, X_train_aug, y_train_aug
    )

    # Step 3: Comparison Original vs Augmented
    comparison_original_vs_augmented(results_orig, results_aug)

    # Step 4: Feature Selection & Optimization (on augmented data)
    model_opt, results_opt, selected_features, selected_indices = \
        feature_selection_and_optimization(
            imp_aug, X_train_aug, y_train_aug, X_val_aug, y_val_aug, feature_names
        )

    # Step 5: Full Comparison
    full_comparison(results_orig, results_aug, results_opt)

    print("\n" + "=" * 70)
    print("  All experiments completed successfully!")
    print(f"  Results saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    main()