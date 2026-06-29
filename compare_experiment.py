#!/usr/bin/env python3
"""
基于特征重要性归因分析的对比实验与模型优化（改进版 V2）

改进要点（基于第1轮失败分析）：
  1.【特征选择改进】使用每类别 Top-60 取并集代替全局 Top-180，保留约 400-500 个特征
     —— 确保 3/5/8/9 等短板类别的关键像素不被高频类别淹没
  2.【数据增强】合并原始数据 + 增强数据训练，增大训练样本量
  3.【模型优化】提升 n_estimators=200，使用类别平衡权重，合理限制树深度
  4.【完整评估】使用 test.csv (10,000) 作为独立测试集评估

流程：
  Step 0: 数据准备 - 加载原始、增强、合并数据
  Step 1: 基线模型 (original, 784d, RF-100)
  Step 2: 增强基线模型 (augmented, 784d, RF-100)
  Step 3: 归因分析 - 全局重要性和每类别重要性
  Step 4: 策略A - 全局 Top-400 特征选择 + 合并数据训练
  Step 5: 策略B - 每类别 Top-60 并集特征选择 + 合并数据训练
  Step 6: 策略C - 全特征 + 合并数据 + 增强模型 (RF-200)
  Step 7: 完整对比（6组实验）
"""

import os
import sys
import time
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from src.data import load_data_by_type, get_feature_names, load_combined_data
from src.models import RandomForestClassifierModel
from src.utils import (
    print_evaluation_results,
    train_and_extract_importance,
    plot_importance_heatmap,
    plot_side_by_side_heatmap,
    select_top_k_features,
    compute_per_class_importance,
    select_union_features,
    plot_retention_curve,
    evaluate_model,
    print_comparison_results,
    print_dimension_reduction_results,
    plot_confusion_matrix,
    plot_f1_comparison,
    plot_accuracy_comparison,
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)
HEATMAP_DIR = os.path.join(OUTPUT_DIR, 'heatmaps')
os.makedirs(HEATMAP_DIR, exist_ok=True)

# ── 超参数 ──────────────────────────────────────────────────────────
BASELINE_N_ESTIMATORS = 100    # 基线模型树数（与 baseline.md 一致）
OPTIMIZED_N_ESTIMATORS = 200   # 优化模型树数
RANDOM_STATE = 42

# 特征选择参数
GLOBAL_TOP_K = 400             # 策略A: 全局 Top-400（较上次 180 更保守）
PER_CLASS_TOP_K = 60           # 策略B: 每类别 Top-60


# ============================================================
# Step 0: 数据加载
# ============================================================

def load_all_datasets():
    """加载所有数据集"""
    print("\n" + "=" * 70)
    print("[Step 0] Loading All Datasets")
    print("=" * 70)

    # 原始数据
    print("\n--- Original Data ---")
    X_train_orig, y_train_orig, X_val_orig, y_val_orig, X_test_orig, y_test_orig = \
        load_data_by_type('original', normalize=True)

    # 增强数据
    print("\n--- Augmented Data ---")
    X_train_aug, y_train_aug, X_val_aug, y_val_aug, X_test_aug, y_test_aug = \
        load_data_by_type('augmented', normalize=True)

    # 合并数据 (original + augmented)
    print("\n--- Combined Data (Original + Augmented) ---")
    X_train_comb, y_train_comb, X_val_comb, y_val_comb, X_test_comb, y_test_comb = \
        load_combined_data(normalize=True)

    feature_names = get_feature_names()

    datasets = {
        'original': {
            'X_train': X_train_orig, 'y_train': y_train_orig,
            'X_val': X_val_orig, 'y_val': y_val_orig,
        },
        'augmented': {
            'X_train': X_train_aug, 'y_train': y_train_aug,
            'X_val': X_val_aug, 'y_val': y_val_aug,
        },
        'combined': {
            'X_train': X_train_comb, 'y_train': y_train_comb,
            'X_val': X_val_comb, 'y_val': y_val_comb,
        },
    }

    # 使用 enhanced test set
    if X_test_aug is not None:
        test_set = (X_test_aug, y_test_aug)
        print(f"\n  Using augmented test set: {len(X_test_aug)} samples")
    elif X_test_orig is not None:
        test_set = (X_test_orig, y_test_orig)
        print(f"\n  Using original test set: {len(X_test_orig)} samples")
    else:
        test_set = (X_val_comb, y_val_comb)
        print(f"\n  No test set found, using val set as test set")

    return datasets, test_set, feature_names


# ============================================================
# Step 1 & 2: 基线模型训练
# ============================================================

def train_baseline_model(data_type, X_train, y_train, X_val, y_val,
                         n_estimators=BASELINE_N_ESTIMATORS, label=""):
    """训练基线模型"""
    label_str = f" ({label})" if label else ""
    print("\n" + "=" * 70)
    print(f"[Baseline] Training on {data_type.upper()} data{label_str}")
    print("=" * 70)

    print(f"  Train: {len(X_train)} samples, Val: {len(X_val)} samples")
    print(f"  Features: {X_train.shape[1]}")

    model = RandomForestClassifierModel(
        n_estimators=n_estimators,
        random_state=RANDOM_STATE,
        class_weight='balanced'
    )
    start = time.time()
    model.train(X_train, y_train)
    train_time = time.time() - start

    results = model.evaluate(X_val, y_val)
    results['train_time'] = train_time
    results['n_features'] = X_train.shape[1]
    print_evaluation_results(results)

    cm_path = os.path.join(OUTPUT_DIR, f'cm_{data_type}_{label or "baseline"}.png')
    plot_confusion_matrix(
        results['confusion_matrix'],
        title=f'Confusion Matrix - {data_type.title()} {label or "Baseline"}',
        save_path=cm_path
    )

    return model, results


# ============================================================
# Step 3: 归因分析
# ============================================================

def run_attribution_analysis(X_train_orig, y_train_orig, X_train_aug, y_train_aug,
                             feature_names):
    """归因分析：全局 + 每类别重要性"""
    print("\n" + "=" * 70)
    print("[Step 3] Attribution Analysis - Feature Importance")
    print("=" * 70)

    # 3a. 训练全局重要性模型
    print("\n--- Global Importance (Original Data) ---")
    model_orig_imp, imp_orig = train_and_extract_importance(
        X_train_orig, y_train_orig,
        n_estimators=BASELINE_N_ESTIMATORS, random_state=RANDOM_STATE
    )

    print("\n--- Global Importance (Augmented Data) ---")
    model_aug_imp, imp_aug = train_and_extract_importance(
        X_train_aug, y_train_aug,
        n_estimators=BASELINE_N_ESTIMATORS, random_state=RANDOM_STATE
    )

    # 3b. 全局热力图
    plot_importance_heatmap(
        imp_orig, title='Global Pixel Importance - Original Data',
        save_path=os.path.join(HEATMAP_DIR, 'global_importance_original.png'),
    )
    plot_importance_heatmap(
        imp_aug, title='Global Pixel Importance - Augmented Data',
        save_path=os.path.join(HEATMAP_DIR, 'global_importance_augmented.png'),
    )

    # 3c. 并排对比
    plot_side_by_side_heatmap(
        imp_orig, imp_aug,
        label1='Original Data', label2='Augmented Data',
        title='Importance Comparison: Original vs Augmented',
        save_path=os.path.join(HEATMAP_DIR, 'importance_comparison.png'),
    )

    # 3d. 累积重要性曲线
    plot_retention_curve(
        imp_aug, save_path=os.path.join(HEATMAP_DIR, 'retention_curve_augmented.png'),
    )
    plot_retention_curve(
        imp_orig, save_path=os.path.join(HEATMAP_DIR, 'retention_curve_original.png'),
    )

    # 3e. 每类别重要性分析（核心改进）
    print("\n--- Per-Class Importance (Combined Data) ---")
    # 使用合并数据训练每类别 OvR 模型
    X_comb_for_imp = np.vstack([X_train_orig, X_train_aug[:len(X_train_orig)]])
    y_comb_for_imp = np.concatenate([y_train_orig, y_train_aug[:len(X_train_orig)]])
    class_importances, global_imp_max = compute_per_class_importance(
        X_comb_for_imp, y_comb_for_imp,
        n_estimators=BASELINE_N_ESTIMATORS, random_state=RANDOM_STATE
    )

    # 短板类别 (3, 5, 8, 9) 专项热力图
    weak_classes = [3, 5, 8, 9]
    for cls in weak_classes:
        plot_importance_heatmap(
            class_importances[cls],
            title=f'Pixel Importance for Digit {cls} (OvR)',
            save_path=os.path.join(HEATMAP_DIR, f'importance_digit_{cls}.png'),
        )

    # 可视化每类别 Top-20 特征
    for cls in sorted(class_importances.keys()):
        imp_cls = class_importances[cls]
        top_idx = np.argsort(imp_cls)[::-1][:20]
        print(f"\n  Top-10 pixels for digit {cls}:")
        for i, idx in enumerate(top_idx[:10]):
            print(f"    {i+1:2d}. {feature_names[idx]} (imp={imp_cls[idx]:.6f})")

    return imp_orig, imp_aug, class_importances, global_imp_max


# ============================================================
# Step 4-6: 三种优化策略
# ============================================================

def strategy_a_global_topk(imp_aug, datasets, test_set, feature_names):
    """
    策略A: 全局 Top-K 特征选择 + 合并数据训练
    K=400（比上一轮的 180 更保守，保留约 51% 特征）
    """
    print("\n" + "=" * 70)
    print(f"[Step 4] Strategy A: Global Top-{GLOBAL_TOP_K} Feature Selection")
    print("=" * 70)

    X_train_comb = datasets['combined']['X_train']
    y_train_comb = datasets['combined']['y_train']
    X_val = datasets['original']['X_val']
    y_val = datasets['original']['y_val']

    # 特征选择
    selected_features, selected_indices = select_top_k_features(
        imp_aug, feature_names, k=GLOBAL_TOP_K
    )
    print(f"  Selected {len(selected_features)} features (from 784)")

    # 保存选中特征
    feat_path = os.path.join(OUTPUT_DIR, 'selected_top400_features.txt')
    with open(feat_path, 'w') as f:
        f.write(f'# Top-{GLOBAL_TOP_K} features (global importance)\n')
        for i, feat in enumerate(selected_features):
            f.write(f'{i+1},{feat},{imp_aug[selected_indices[i]]:.8f}\n')

    # 降维
    X_train_red = X_train_comb[:, selected_indices]
    X_val_red = X_val[:, selected_indices]

    # 训练优化模型
    model = RandomForestClassifierModel(
        n_estimators=OPTIMIZED_N_ESTIMATORS,
        random_state=RANDOM_STATE,
        max_depth=30,
        min_samples_split=4,
        class_weight='balanced'
    )
    start = time.time()
    model.train(X_train_red, y_train_comb)
    train_time = time.time() - start

    results = model.evaluate(X_val_red, y_val)
    results['train_time'] = train_time
    results['n_features'] = X_train_red.shape[1]
    print_evaluation_results(results)

    # 测试集评估
    X_test, y_test = test_set
    X_test_red = X_test[:, selected_indices]
    results_test = model.evaluate(X_test_red, y_test)

    plot_confusion_matrix(
        results['confusion_matrix'],
        title=f'Strategy A: Global Top-{GLOBAL_TOP_K} (Val)',
        save_path=os.path.join(OUTPUT_DIR, 'cm_strategy_A.png'),
    )

    return model, results, results_test, selected_indices


def strategy_b_per_class_union(datasets, test_set, feature_names, class_importances):
    """
    策略B: 每类别 Top-K 重要像素取并集 + 合并数据训练
    这是本轮核心改进 —— 确保短板类别的关键特征被保留
    """
    print("\n" + "=" * 70)
    print(f"[Step 5] Strategy B: Per-Class Top-{PER_CLASS_TOP_K} Union Feature Selection")
    print("=" * 70)

    X_train_comb = datasets['combined']['X_train']
    y_train_comb = datasets['combined']['y_train']
    X_val = datasets['original']['X_val']
    y_val = datasets['original']['y_val']

    # 基于每类别重要性取并集
    selected_features, selected_indices = select_union_features(
        class_importances, feature_names, k_per_class=PER_CLASS_TOP_K
    )
    n_selected = len(selected_indices)
    print(f"  Union selected {n_selected} features (from 784)")

    # 保存选中特征
    feat_path = os.path.join(OUTPUT_DIR, 'selected_union_features.txt')
    with open(feat_path, 'w') as f:
        f.write(f'# Per-class Top-{PER_CLASS_TOP_K} union features\n')
        f.write(f'# Total: {n_selected} features\n\n')
        for i, idx in enumerate(selected_indices):
            f.write(f'{i+1},{feature_names[idx]}\n')

    # 降维
    X_train_red = X_train_comb[:, selected_indices]
    X_val_red = X_val[:, selected_indices]

    # 训练优化模型
    model = RandomForestClassifierModel(
        n_estimators=OPTIMIZED_N_ESTIMATORS,
        random_state=RANDOM_STATE,
        max_depth=30,
        min_samples_split=4,
        class_weight='balanced'
    )
    start = time.time()
    model.train(X_train_red, y_train_comb)
    train_time = time.time() - start

    results = model.evaluate(X_val_red, y_val)
    results['train_time'] = train_time
    results['n_features'] = X_train_red.shape[1]
    print_evaluation_results(results)

    # 测试集评估
    X_test, y_test = test_set
    X_test_red = X_test[:, selected_indices]
    results_test = model.evaluate(X_test_red, y_test)

    plot_confusion_matrix(
        results['confusion_matrix'],
        title=f'Strategy B: Per-Class Union ({n_selected} feats)',
        save_path=os.path.join(OUTPUT_DIR, 'cm_strategy_B.png'),
    )

    return model, results, results_test, selected_indices


def strategy_c_full_features_plus(datasets, test_set):
    """
    策略C: 全特征 (784d) + 合并数据 + 增强模型 (RF-200, balanced)
    作为上限参考 —— 看仅靠更多数据和更好的模型能否超越基线
    """
    print("\n" + "=" * 70)
    print("[Step 6] Strategy C: Full Features + Combined Data + Enhanced Model")
    print("=" * 70)

    X_train = datasets['combined']['X_train']
    y_train = datasets['combined']['y_train']
    X_val = datasets['original']['X_val']
    y_val = datasets['original']['y_val']

    model = RandomForestClassifierModel(
        n_estimators=OPTIMIZED_N_ESTIMATORS,
        random_state=RANDOM_STATE,
        max_depth=None,
        class_weight='balanced'
    )
    start = time.time()
    model.train(X_train, y_train)
    train_time = time.time() - start

    results = model.evaluate(X_val, y_val)
    results['train_time'] = train_time
    results['n_features'] = X_train.shape[1]
    print_evaluation_results(results)

    # 测试集评估
    X_test, y_test = test_set
    results_test = model.evaluate(X_test, y_test)

    plot_confusion_matrix(
        results['confusion_matrix'],
        title='Strategy C: Full Features + Combined Data',
        save_path=os.path.join(OUTPUT_DIR, 'cm_strategy_C.png'),
    )

    return model, results, results_test


# ============================================================
# Step 7: 完整对比
# ============================================================

def run_full_comparison(results_dict):
    """完整对比所有实验"""
    print("\n" + "=" * 70)
    print("[Step 7] Full Comparison Report")
    print("=" * 70)

    # 准确率对比
    acc_dict = {}
    for name, res in results_dict.items():
        acc_dict[name] = res['val_accuracy_pct']

    plot_accuracy_comparison(
        acc_dict,
        title='Accuracy Comparison: All Strategies',
        save_path=os.path.join(OUTPUT_DIR, 'accuracy_comparison_full.png'),
    )

    # 选出最佳策略（基于验证集准确率）
    best_name = max(results_dict, key=lambda n: results_dict[n]['val_accuracy_pct'])
    best_res = results_dict[best_name]
    print(f"\n  🏆 Best Strategy: {best_name}")
    print(f"     Validation Accuracy: {best_res['val_accuracy_pct']:.2f}%")
    print(f"     Test Accuracy:       {best_res['test_accuracy_pct']:.2f}%")
    print(f"     Features:            {best_res['n_features']}")
    print(f"     Train Time:          {best_res['train_time']:.2f}s")

    # 汇总报告
    summary_path = os.path.join(OUTPUT_DIR, 'comparison_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 75 + "\n")
        f.write("  [V2] Improved Feature Importance Attribution Analysis\n")
        f.write("  MNIST Digit Recognizer - Full Comparison Report\n")
        f.write("=" * 75 + "\n\n")

        # 实验设置
        f.write("Experiment Settings:\n")
        f.write(f"  - Global Top-K:            {GLOBAL_TOP_K}\n")
        f.write(f"  - Per-class Top-K:         {PER_CLASS_TOP_K}\n")
        f.write(f"  - Baseline estimators:     {BASELINE_N_ESTIMATORS}\n")
        f.write(f"  - Optimized estimators:    {OPTIMIZED_N_ESTIMATORS}\n")
        f.write(f"  - Random state:            {RANDOM_STATE}\n\n")

        # 对比表
        header = f"{'Experiment':<40} {'Val Acc(%)':<12} {'Test Acc(%)':<12} {'#Feat':<8} {'Time(s)':<10}\n"
        f.write(header)
        f.write("-" * 82 + "\n")

        for name in ['Baseline (Original, 784d, RF-100)',
                      'Baseline (Augmented, 784d, RF-100)',
                      f'Strategy A (Global Top-{GLOBAL_TOP_K})',
                      'Strategy B (Per-Class Union)',
                      'Strategy C (Full+Combined+RF-200)']:
            if name in results_dict:
                r = results_dict[name]
                f.write(f"{name:<40} {r['val_accuracy_pct']:<12.2f} "
                       f"{r['test_accuracy_pct']:<12.2f} "
                       f"{r['n_features']:<8} {r['train_time']:<10.2f}\n")

        # F1 对比
        f.write("\n\nPer-class F1 Scores (Validation):\n")
        f.write(f"{'Class':<10}")
        for name in results_dict:
            f.write(f"{name[:25]:<25}")
        f.write("\n" + "-" * (10 + 25 * len(results_dict)) + "\n")
        for i in range(10):
            f.write(f"{i:<10}")
            for name in results_dict:
                r = results_dict[name]
                if 'val_f1' in r and i < len(r['val_f1']):
                    f.write(f"{r['val_f1'][i]:<25.4f}")
                else:
                    f.write(f"{'N/A':<25}")
            f.write("\n")

        f.write(f"\n\n🏆 Best Strategy: {best_name}\n")
        f.write(f"   (based on validation accuracy)\n")

    print(f"\n[Summary] Full report saved to {summary_path}")

    # F1 对比图：基线 vs 最佳策略
    if best_name in results_dict:
        best_f1 = results_dict[best_name].get('val_f1')
        baseline_f1 = results_dict.get('Baseline (Original, 784d, RF-100)', {}).get('val_f1')
        if best_f1 is not None and baseline_f1 is not None:
            plot_f1_comparison(
                baseline_f1, best_f1,
                label_orig='Baseline (Original, 784d)',
                label_aug=best_name,
                title=f'Per-class F1: Baseline vs {best_name}',
                save_path=os.path.join(OUTPUT_DIR, 'f1_comparison_best.png'),
            )


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("  [V2] Feature Importance Attribution Analysis & Optimization")
    print("  MNIST Digit Recognizer - Improved Strategy")
    print("  Key Improvements:")
    print("    1. Per-class feature importance union selection")
    print("    2. Combined original + augmented training data")
    print("    3. Enhanced model (RF-200, balanced weights)")
    print("    4. Conservative feature retention (>50% features)")
    print("=" * 70)

    # Step 0: 加载数据
    datasets, test_set, feature_names = load_all_datasets()

    results_dict = {}

    # Step 1: 原始数据基线
    model_baseline_orig, res_baseline_orig = train_baseline_model(
        'original', datasets['original']['X_train'], datasets['original']['y_train'],
        datasets['original']['X_val'], datasets['original']['y_val'],
        n_estimators=BASELINE_N_ESTIMATORS
    )
    # 测试集评估
    X_test, y_test = test_set
    res_test_orig = model_baseline_orig.evaluate(X_test, y_test)
    results_dict['Baseline (Original, 784d, RF-100)'] = {
        'val_accuracy_pct': res_baseline_orig['accuracy_pct'],
        'test_accuracy_pct': res_test_orig['accuracy_pct'],
        'val_f1': res_baseline_orig.get('f1_per_class', []),
        'n_features': 784,
        'train_time': res_baseline_orig.get('train_time', 0),
    }

    # Step 2: 增强数据基线
    model_baseline_aug, res_baseline_aug = train_baseline_model(
        'augmented', datasets['augmented']['X_train'], datasets['augmented']['y_train'],
        datasets['augmented']['X_val'], datasets['augmented']['y_val'],
        n_estimators=BASELINE_N_ESTIMATORS
    )
    res_test_aug = model_baseline_aug.evaluate(X_test, y_test)
    results_dict['Baseline (Augmented, 784d, RF-100)'] = {
        'val_accuracy_pct': res_baseline_aug['accuracy_pct'],
        'test_accuracy_pct': res_test_aug['accuracy_pct'],
        'val_f1': res_baseline_aug.get('f1_per_class', []),
        'n_features': 784,
        'train_time': res_baseline_aug.get('train_time', 0),
    }

    # Step 3: 归因分析
    imp_orig, imp_aug, class_importances, global_imp_max = run_attribution_analysis(
        datasets['original']['X_train'], datasets['original']['y_train'],
        datasets['augmented']['X_train'], datasets['augmented']['y_train'],
        feature_names
    )

    # Step 4: 策略A - 全局 Top-K
    model_a, res_a_val, res_a_test, idx_a = strategy_a_global_topk(
        imp_aug, datasets, test_set, feature_names
    )
    results_dict[f'Strategy A (Global Top-{GLOBAL_TOP_K})'] = {
        'val_accuracy_pct': res_a_val['accuracy_pct'],
        'test_accuracy_pct': res_a_test['accuracy_pct'],
        'val_f1': res_a_val.get('f1_per_class', []),
        'n_features': len(idx_a),
        'train_time': res_a_val.get('train_time', 0),
    }

    # Step 5: 策略B - 每类别并集（核心改进）
    model_b, res_b_val, res_b_test, idx_b = strategy_b_per_class_union(
        datasets, test_set, feature_names, class_importances
    )
    results_dict['Strategy B (Per-Class Union)'] = {
        'val_accuracy_pct': res_b_val['accuracy_pct'],
        'test_accuracy_pct': res_b_test['accuracy_pct'],
        'val_f1': res_b_val.get('f1_per_class', []),
        'n_features': len(idx_b),
        'train_time': res_b_val.get('train_time', 0),
    }

    # Step 6: 策略C - 全特征增强模型
    model_c, res_c_val, res_c_test = strategy_c_full_features_plus(
        datasets, test_set
    )
    results_dict['Strategy C (Full+Combined+RF-200)'] = {
        'val_accuracy_pct': res_c_val['accuracy_pct'],
        'test_accuracy_pct': res_c_test['accuracy_pct'],
        'val_f1': res_c_val.get('f1_per_class', []),
        'n_features': 784,
        'train_time': res_c_val.get('train_time', 0),
    }

    # Step 7: 完整对比
    run_full_comparison(results_dict)

    print("\n" + "=" * 70)
    print("  All experiments completed successfully!")
    print(f"  Results saved to: {OUTPUT_DIR}")
    print("=" * 70)


if __name__ == '__main__':
    main()