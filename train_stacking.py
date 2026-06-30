#!/usr/bin/env python3
"""
训练入口：基于 XGBoost 多策略交叉验证 Stacking 集成学习方案

方案要点：
  1. 异构多模型 Stacking：XGBoost + LightGBM + Random Forest
  2. 5 折交叉验证生成 OOF 预测概率作为 meta 特征
  3. 基于特征重要性的空间区域聚合特征 (56-dim)
  4. 总计 86 维 meta 输入 → Logistic Regression (L2) 二级学习器
  5. 对比实验 + 归因分析 + 模型优化

用法：
  python train_stacking.py                       # 完整训练+评估+对比
  python train_stacking.py --mode stacking        # 仅 stacking
  python train_stacking.py --mode compare_all     # 完整对比实验
"""

import os
import sys
import time
import warnings
import numpy as np

warnings.filterwarnings('ignore')

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# ── 导入项目模块 ──────────────────────────────────────────────
from src.data import (
    load_data_by_type, get_feature_names, load_combined_data,
    compute_spatial_features, compute_importance_weighted_spatial_features,
)
from src.models import RandomForestClassifierModel, StackingEnsembleModel
from src.utils import (
    print_evaluation_results,
    train_and_extract_importance,
    plot_importance_heatmap,
    plot_side_by_side_heatmap,
    compute_per_class_importance,
    select_union_features,
    plot_retention_curve,
    evaluate_model,
    plot_confusion_matrix,
    plot_f1_comparison,
    plot_accuracy_comparison,
)

OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)
HEATMAP_DIR = os.path.join(OUTPUT_DIR, 'heatmaps')
os.makedirs(HEATMAP_DIR, exist_ok=True)
STACKING_DIR = os.path.join(OUTPUT_DIR, 'stacking')
os.makedirs(STACKING_DIR, exist_ok=True)

RANDOM_STATE = 42
BASELINE_N_ESTIMATORS = 100
OPTIMIZED_N_ESTIMATORS = 200


# ============================================================
# Part 0: 数据加载
# ============================================================

def load_all_datasets():
    """加载所有数据集，为后续实验做准备"""
    print("\n" + "=" * 70)
    print("[Data Loading] Loading All Datasets")
    print("=" * 70)

    datasets = {}
    for dtype in ['original', 'augmented']:
        X_tr, y_tr, X_v, y_v, X_te, y_te = load_data_by_type(dtype, normalize=True)
        datasets[dtype] = {
            'X_train': X_tr, 'y_train': y_tr,
            'X_val': X_v, 'y_val': y_v,
            'X_test': X_te, 'y_test': y_te,
        }
        print(f"  {dtype}: train={len(X_tr)}, val={len(X_v)}, test={len(X_te) if X_te is not None else 0}")

    # 合并数据
    X_tr_c, y_tr_c, X_v_c, y_v_c, X_te_c, y_te_c = load_combined_data(normalize=True)
    datasets['combined'] = {
        'X_train': X_tr_c, 'y_train': y_tr_c,
        'X_val': X_v_c, 'y_val': y_v_c,
        'X_test': X_te_c, 'y_test': y_te_c,
    }

    feature_names = get_feature_names()

    # 使用 augmented 的 test 作为统一测试集
    if datasets['augmented']['X_test'] is not None:
        test_set = (datasets['augmented']['X_test'], datasets['augmented']['y_test'])
    elif datasets['original']['X_test'] is not None:
        test_set = (datasets['original']['X_test'], datasets['original']['y_test'])
    else:
        test_set = (datasets['combined']['X_val'], datasets['combined']['y_val'])

    return datasets, test_set, feature_names


# ============================================================
# Part 1: 归因分析（复用 attribution 模块）
# ============================================================

def compute_feature_importance_analysis(datasets, feature_names):
    """
    计算全局 + 每类别特征重要性，用于指导空间特征聚合

    Returns:
        global_importance: 全局重要性 (784,)
        class_importances: {cls: (784,)} 每类别重要性
    """
    print("\n" + "=" * 70)
    print("[Attribution] Feature Importance Analysis")
    print("=" * 70)

    X_orig = datasets['original']['X_train']
    y_orig = datasets['original']['y_train']

    # 全局重要性（原始数据）
    print("\n--- Global Importance (Original Data) ---")
    _, global_importance = train_and_extract_importance(
        X_orig, y_orig,
        n_estimators=BASELINE_N_ESTIMATORS, random_state=RANDOM_STATE
    )

    # 保存热力图
    plot_importance_heatmap(
        global_importance,
        title='Global Pixel Importance (for Spatial Feature Weighting)',
        save_path=os.path.join(HEATMAP_DIR, 'global_importance_stacking.png'),
    )
    plot_retention_curve(
        global_importance,
        save_path=os.path.join(HEATMAP_DIR, 'retention_curve_stacking.png'),
    )

    # 每类别重要性
    print("\n--- Per-Class Importance ---")
    X_aug = datasets['augmented']['X_train']
    y_aug = datasets['augmented']['y_train']
    X_comb_imp = np.vstack([X_orig, X_aug[:len(X_orig)]])
    y_comb_imp = np.concatenate([y_orig, y_aug[:len(X_orig)]])

    class_importances, _ = compute_per_class_importance(
        X_comb_imp, y_comb_imp,
        n_estimators=BASELINE_N_ESTIMATORS, random_state=RANDOM_STATE
    )

    # 短板类别热力图
    for cls in [3, 5, 8, 9]:
        plot_importance_heatmap(
            class_importances[cls],
            title=f'Pixel Importance for Digit {cls} (OvR) - Stacking',
            save_path=os.path.join(HEATMAP_DIR, f'stacking_importance_digit_{cls}.png'),
        )

    return global_importance, class_importances


# ============================================================
# Part 2: 基线模型（RF-100 original + RF-100 augmented）
# ============================================================

def train_baseline_models(datasets, test_set):
    """训练 baseline 模型用于对比"""
    print("\n" + "=" * 70)
    print("[Baseline] Training Baseline Models")
    print("=" * 70)

    results = {}

    for dtype in ['original', 'augmented']:
        d = datasets[dtype]
        label = f"Baseline ({dtype}, 784d, RF-{BASELINE_N_ESTIMATORS})"
        print(f"\n--- {label} ---")

        model = RandomForestClassifierModel(
            n_estimators=BASELINE_N_ESTIMATORS,
            random_state=RANDOM_STATE,
            class_weight='balanced',
        )
        model.train(d['X_train'], d['y_train'])

        val_res = model.evaluate(d['X_val'], d['y_val'])
        print_evaluation_results(val_res)

        X_test, y_test = test_set
        test_res = model.evaluate(X_test, y_test)

        results[label] = {
            'val_acc': val_res['accuracy_pct'],
            'test_acc': test_res['accuracy_pct'],
            'val_f1': val_res['f1_per_class'],
            'n_features': 784,
            'train_time': model.training_time,
        }

        cm_path = os.path.join(OUTPUT_DIR, f'stacking_cm_baseline_{dtype}.png')
        plot_confusion_matrix(
            val_res['confusion_matrix'],
            title=f'Baseline ({dtype}) - Confusion Matrix',
            save_path=cm_path,
        )

    return results


# ============================================================
# Part 3: Stacking 集成模型训练
# ============================================================

def train_stacking_model(datasets, test_set, global_importance, class_importances):
    """
    训练 Stacking 集成模型：
      - Base: XGBoost, LightGBM, Random Forest
      - Meta: Logistic Regression (L2)
      - Feature: 30 (OOF probs) + 56 (spatial) = 86
    """
    print("\n" + "=" * 70)
    print("[Stacking] Training Stacking Ensemble Model")
    print("=" * 70)

    # 使用合并数据训练
    X_train = datasets['combined']['X_train']
    y_train = datasets['combined']['y_train']
    X_val = datasets['original']['X_val']
    y_val = datasets['original']['y_val']
    X_test, y_test = test_set

    print(f"\n  Training data: combined ({len(X_train)} samples)")
    print(f"  Validation:    original val ({len(X_val)} samples)")
    print(f"  Test:          augmented test ({len(X_test)} samples)")
    print(f"  Features:      784 raw pixels → 30 (probs) + 56 (spatial) = 86 meta dims")
    print(f"  Base models:   XGBoost, LightGBM, Random Forest")
    print(f"  CV folds:      5")
    print(f"  Meta learner:  Logistic Regression (L2, C=1.0)")

    # ── 训练 Stacking 模型 ──────────────────────────────────
    model = StackingEnsembleModel(
        n_folds=5,
        use_spatial_features=True,
        spatial_importance=global_importance,
        class_importances_dict=class_importances,
        lr_C=1.0,
        random_state=RANDOM_STATE,
        verbose=1,
    )

    results = model.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
    )

    # ── 保存混淆矩阵 ────────────────────────────────────────
    if 'val_confusion_matrix' in results:
        plot_confusion_matrix(
            results['val_confusion_matrix'],
            title='Stacking Ensemble - Validation Set',
            save_path=os.path.join(STACKING_DIR, 'cm_stacking_val.png'),
        )
    if 'test_confusion_matrix' in results:
        plot_confusion_matrix(
            results['test_confusion_matrix'],
            title='Stacking Ensemble - Test Set',
            save_path=os.path.join(STACKING_DIR, 'cm_stacking_test.png'),
        )

    # ── 保存结果摘要 ────────────────────────────────────────
    summary_path = os.path.join(STACKING_DIR, 'stacking_results.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("  Stacking Ensemble Results\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Training time:  {results['training_time']:.2f}s\n")
        f.write(f"Meta input dim: {results['meta_input_dim']}\n")
        f.write(f"Base models:    {results['n_base_models']}\n\n")
        if 'val_accuracy_pct' in results:
            f.write(f"Val accuracy:   {results['val_accuracy_pct']:.2f}%\n")
        if 'test_accuracy_pct' in results:
            f.write(f"Test accuracy:  {results['test_accuracy_pct']:.2f}%\n")
        if 'val_f1_per_class' in results:
            f.write(f"\nPer-class F1 (val):\n")
            for i, f1 in enumerate(results['val_f1_per_class']):
                f.write(f"  Class {i}: {f1:.4f}\n")
        if 'val_f1_macro' in results:
            f.write(f"\nMacro F1 (val):  {results['val_f1_macro']:.4f}\n")

    print(f"\n  Results saved to: {summary_path}")

    return model, results


# ============================================================
# Part 4: 完整对比实验
# ============================================================

def run_full_comparison(baseline_results, stacking_results, test_set_results=None):
    """
    对比实验：原始基线 vs 增强基线 vs Stacking 集成
    """
    print("\n" + "=" * 70)
    print("[Comparison] Full Experiment Comparison")
    print("=" * 70)

    # 构建对比字典
    comparison = {}

    for name, res in baseline_results.items():
        comparison[name] = {
            'val_acc': res['val_acc'],
            'test_acc': res['test_acc'],
            'val_f1': res['val_f1'],
        }

    stacking_name = 'Stacking Ensemble (XGB+LGBM+RF → LR)'
    comparison[stacking_name] = {
        'val_acc': stacking_results.get('val_accuracy_pct', 0),
        'test_acc': stacking_results.get('test_accuracy_pct', 0),
        'val_f1': stacking_results.get('val_f1_per_class', []),
    }

    # 准确率对比柱状图
    acc_val = {k: v['val_acc'] for k, v in comparison.items()}
    acc_test = {k: v['test_acc'] for k, v in comparison.items()}

    plot_accuracy_comparison(
        acc_val,
        title='Validation Accuracy Comparison',
        save_path=os.path.join(STACKING_DIR, 'acc_comparison_val.png'),
    )
    plot_accuracy_comparison(
        acc_test,
        title='Test Accuracy Comparison',
        save_path=os.path.join(STACKING_DIR, 'acc_comparison_test.png'),
    )

    # F1 对比图：基线 vs Stacking
    baseline_f1 = baseline_results.get('Baseline (original, 784d, RF-100)', {}).get('val_f1',
                    list(baseline_results.values())[0].get('val_f1', []))
    stacking_f1 = stacking_results.get('val_f1_per_class', [])

    if len(baseline_f1) > 0 and len(stacking_f1) > 0:
        plot_f1_comparison(
            baseline_f1, stacking_f1,
            label_orig='Baseline (Original RF-100)',
            label_aug='Stacking Ensemble',
            title='Per-class F1: Baseline vs Stacking Ensemble',
            save_path=os.path.join(STACKING_DIR, 'f1_comparison_stacking.png'),
        )

    # 打印对比表
    print(f"\n{'Experiment':<50} {'Val Acc(%)':<15} {'Test Acc(%)':<15}")
    print("=" * 80)
    for name, res in comparison.items():
        print(f"{name:<50} {res['val_acc']:<15.2f} {res['test_acc']:<15.2f}")

    # 各类别 F1 对比
    if len(baseline_f1) > 0 and len(stacking_f1) > 0:
        print(f"\n{'Class':<10} {'Baseline F1':<15} {'Stacking F1':<15} {'Improvement':<15}")
        print("-" * 55)
        for i in range(10):
            imp = stacking_f1[i] - baseline_f1[i]
            marker = " ↑" if imp > 0 else " ↓"
            weak_marker = " ★WEAK" if i in [3, 5, 8, 9] else ""
            print(f"{i:<10} {baseline_f1[i]:<15.4f} {stacking_f1[i]:<15.4f} "
                  f"{imp:+.4f}{marker}{weak_marker}")

    # 保存对比摘要
    summary_path = os.path.join(STACKING_DIR, 'comparison_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("=" * 70 + "\n")
        f.write("  Stacking Ensemble - Full Comparison Summary\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"{'Experiment':<50} {'Val Acc(%)':<15} {'Test Acc(%)':<15}\n")
        f.write("-" * 80 + "\n")
        for name, res in comparison.items():
            f.write(f"{name:<50} {res['val_acc']:<15.2f} {res['test_acc']:<15.2f}\n")
        if len(baseline_f1) > 0 and len(stacking_f1) > 0:
            f.write(f"\n{'Class':<10} {'Baseline F1':<15} {'Stacking F1':<15} {'Improvement':<15}\n")
            f.write("-" * 55 + "\n")
            for i in range(10):
                imp = stacking_f1[i] - baseline_f1[i]
                f.write(f"{i:<10} {baseline_f1[i]:<15.4f} {stacking_f1[i]:<15.4f} {imp:+.4f}\n")

    print(f"\n  Summary saved to: {summary_path}")


# ============================================================
# Part 5: 超参数搜索（模型优化）
# ============================================================

def hyperparameter_search(datasets, test_set, global_importance, class_importances):
    """
    对 Stacking 模型进行高效超参数搜索。
    关键优化：基模型 OOF 预测只生成一次，仅搜索 meta learner C 参数。
    """
    print("\n" + "=" * 70)
    print("[Optimization] Hyperparameter Search for Stacking")
    print("=" * 70)

    X_train = datasets['combined']['X_train']
    y_train = datasets['combined']['y_train']
    X_val = datasets['original']['X_val']
    y_val = datasets['original']['y_val']
    X_test, y_test = test_set

    # ── Step 1: 一次性生成 meta 特征（基模型 OOF + 空间特征）──
    #   这是最耗时的步骤，只运行一次
    print("\n  [Step 1] Generating meta features (base model OOF + spatial)...")
    base_model = StackingEnsembleModel(
        n_folds=5,
        use_spatial_features=True,
        spatial_importance=global_importance,
        class_importances_dict=class_importances,
        lr_C=1.0,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    meta_train, meta_val, meta_test = base_model.generate_meta_features(
        X_train, y_train, X_val=X_val, X_test=X_test
    )
    print(f"  Meta train shape: {meta_train.shape}")
    print(f"  Meta test shape:  {meta_test.shape if meta_test is not None else 'N/A'}")

    # ── Step 2: 搜索不同的 L2 正则化参数 ──────────────────────
    #   只训练 meta learner（Logistic Regression），非常快
    C_values = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
    best_C = 1.0
    best_val_acc = 0
    best_results = None

    print(f"\n  [Step 2] Searching meta learner L2 regularization (C values)...")
    print(f"  {'C':<10} {'Val Acc(%)':<15} {'Test Acc(%)':<15}")
    print("-" * 40)

    for C in C_values:
        try:
            results = base_model.train_meta_only(
                meta_train, y_train,
                meta_val=meta_val, y_val=y_val,
                meta_test=meta_test, y_test=y_test,
                lr_C=C,
            )
            val_acc = results.get('val_accuracy_pct', 0)
            test_acc = results.get('test_accuracy_pct', 0)
            print(f"  {C:<10.3f} {val_acc:<15.2f} {test_acc:<15.2f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_C = C
                best_results = results
        except Exception as e:
            print(f"  {C:<10.3f} {'ERROR':<15} {str(e):<15}")

    print(f"\n  Best C: {best_C:.3f} (val acc: {best_val_acc:.2f}%)")
    print(f"  (CV folds fixed at 5 for efficiency)")

    # ── Step 3: 用最优 C 参数的 meta learner 更新模型 ─────────
    #   使用已生成的 meta 特征 + 最优 C 重新训练 meta learner
    print(f"\n  [Step 3] Applying best C={best_C} to meta learner...")
    best_results = base_model.train_meta_only(
        meta_train, y_train,
        meta_val=meta_val, y_val=y_val,
        meta_test=meta_test, y_test=y_test,
        lr_C=best_C,
    )
    print(f"  Best val accuracy: {best_results.get('val_accuracy_pct', 0):.2f}%")
    print(f"  Best test accuracy: {best_results.get('test_accuracy_pct', 0):.2f}%")

    # 使用 base_model 作为 final_model (已经包含了最优 C)
    final_model = base_model
    final_results = best_results

    # 保存最优模型信息
    info_path = os.path.join(STACKING_DIR, 'optimized_stacking_info.txt')
    with open(info_path, 'w') as f:
        f.write("=" * 60 + "\n")
        f.write("  Optimized Stacking Ensemble\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Best meta C:         {best_C}\n")
        f.write(f"CV folds:            5 (standard)\n")
        f.write(f"Val accuracy:        {final_results.get('val_accuracy_pct', 0):.2f}%\n")
        f.write(f"Test accuracy:       {final_results.get('test_accuracy_pct', 0):.2f}%\n")
        f.write(f"Meta input dim:      {final_results.get('meta_input_dim', 86)}\n")
        if 'val_f1_per_class' in final_results:
            f.write(f"\nPer-class F1 (val):\n")
            for i, f1 in enumerate(final_results['val_f1_per_class']):
                f.write(f"  Class {i}: {f1:.4f}\n")
        if 'test_f1_per_class' in final_results:
            f.write(f"\nPer-class F1 (test):\n")
            for i, f1 in enumerate(final_results['test_f1_per_class']):
                f.write(f"  Class {i}: {f1:.4f}\n")

    print(f"\n  Optimized model info saved to: {info_path}")

    return final_model, final_results


# ============================================================
# Main Pipeline
# ============================================================

def main():
    import argparse

    parser = argparse.ArgumentParser(
        description='XGBoost Multi-Strategy CV Stacking Ensemble for MNIST'
    )
    parser.add_argument('--mode', type=str, default='stacking',
                        choices=['stacking', 'compare', 'optimize', 'compare_all'],
                        help='运行模式')
    parser.add_argument('--folds', type=int, default=5, help='CV 折数')
    parser.add_argument('--lr_C', type=float, default=1.0, help='LR 正则化参数')
    args = parser.parse_args()

    print("=" * 70)
    print("  XGBoost Multi-Strategy Cross-Validation Stacking Ensemble")
    print("  MNIST Digit Recognizer")
    print("=" * 70)
    print(f"\n  Mode:     {args.mode}")
    print(f"  Fold:     {args.folds}")
    print(f"  LR C:     {args.lr_C}")
    print(f"  Root:     {PROJECT_ROOT}")

    try:
        # ── 数据加载 ────────────────────────────────────────────
        datasets, test_set, feature_names = load_all_datasets()

        # ── 归因分析 ────────────────────────────────────────────
        global_importance, class_importances = compute_feature_importance_analysis(
            datasets, feature_names
        )

        baseline_results = {}

        if args.mode in ['compare', 'compare_all']:
            # ── 基线模型（用于对比）────────────────────────────
            baseline_results = train_baseline_models(datasets, test_set)

        if args.mode in ['stacking', 'compare', 'compare_all']:
            # ── Stacking 集成模型 ──────────────────────────────
            stacking_model, stacking_results = train_stacking_model(
                datasets, test_set, global_importance, class_importances
            )

            if args.mode in ['compare', 'compare_all']:
                run_full_comparison(baseline_results, stacking_results)

        if args.mode in ['optimize', 'compare_all']:
            # ── 超参数搜索 ────────────────────────────────────
            best_model, best_results = hyperparameter_search(
                datasets, test_set, global_importance, class_importances
            )

            # 重跑完整对比（最优模型）
            if args.mode == 'compare_all':
                if not baseline_results:
                    baseline_results = train_baseline_models(datasets, test_set)
                run_full_comparison(baseline_results, best_results)

        print("\n" + "=" * 70)
        print("  Stacking Ensemble Pipeline Completed!")
        print(f"  Results saved to: {STACKING_DIR}")
        print("=" * 70)
    except Exception as e:
        print(f"\n[FATAL ERROR] Pipeline failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()