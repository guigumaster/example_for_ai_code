"""
特征重要性归因分析模块

利用 RandomForest 的 feature_importances_ 进行归因分析，
识别对每个数字类别判别贡献最大的像素区域。
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix


# ── 1. 训练并提取归因 ──────────────────────────────────────────────

def train_and_extract_importance(X_train, y_train, n_estimators=100, random_state=42):
    """
    训练随机森林并提取 feature_importances_

    Returns:
        model: 训练好的模型
        importances: (784,) 全局重要性
    """
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    return model, model.feature_importances_


# ── 2. 可视化热力图 ────────────────────────────────────────────────

def reshape_to_28x28(vector):
    """将 784 维向量重塑为 28x28 图像"""
    return np.array(vector).reshape(28, 28)


def plot_importance_heatmap(importance, title='Pixel Importance Heatmap',
                            save_path=None, figsize=(8, 7), cmap='hot'):
    """绘制全局特征重要性热力图"""
    heatmap = reshape_to_28x28(importance)

    plt.figure(figsize=figsize)
    plt.imshow(heatmap, cmap=cmap, interpolation='nearest')
    plt.colorbar(label='Importance')
    plt.title(title, fontsize=14)
    plt.xlabel('Pixel column')
    plt.ylabel('Pixel row')

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Save] Heatmap saved to {save_path}")
    plt.close()


def plot_class_conditional_importance(models_dict, class_labels=range(10),
                                      save_dir=None, cmap='hot'):
    """
    绘制每个数字类别的条件重要性热力图 (One-vs-Rest 视角)

    通过遍历每个类别的决策树子集，近似每个类别的特征重要性。

    Args:
        models_dict: dict of {class_label: trained_RF_model}
        save_dir: 保存目录
    """
    for cls in class_labels:
        if cls not in models_dict:
            continue
        imp = models_dict[cls].feature_importances_
        title = f'Pixel Importance for Digit {cls}'
        save_path = None
        if save_dir:
            save_path = os.path.join(save_dir, f'importance_digit_{cls}.png')
        plot_importance_heatmap(imp, title=title, save_path=save_path, cmap=cmap)


def plot_side_by_side_heatmap(imp1, imp2, label1='Original', label2='Augmented',
                              title='Importance Comparison',
                              save_path=None, figsize=(14, 6)):
    """并排对比两个重要性热力图"""
    heatmap1 = reshape_to_28x28(imp1)
    heatmap2 = reshape_to_28x28(imp2)

    vmax = max(imp1.max(), imp2.max())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    im1 = ax1.imshow(heatmap1, cmap='hot', interpolation='nearest', vmin=0, vmax=vmax)
    ax1.set_title(f'{label1}', fontsize=13)
    ax1.set_xlabel('Pixel column')
    ax1.set_ylabel('Pixel row')
    plt.colorbar(im1, ax=ax1, fraction=0.046)

    im2 = ax2.imshow(heatmap2, cmap='hot', interpolation='nearest', vmin=0, vmax=vmax)
    ax2.set_title(f'{label2}', fontsize=13)
    ax2.set_xlabel('Pixel column')
    ax2.set_ylabel('Pixel row')
    plt.colorbar(im2, ax=ax2, fraction=0.046)

    fig.suptitle(title, fontsize=15)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Save] Comparison heatmap saved to {save_path}")
    plt.close()


# ── 3. 特征选择降维 ────────────────────────────────────────────────

def select_top_k_features(importances, feature_names, k=200):
    """
    基于重要性选取 Top-K 特征

    Args:
        importances: (784,) 重要性数组
        feature_names: 784 个特征名列表
        k: 保留的特征数

    Returns:
        selected_features: 选中的特征名列表
        selected_indices: 选中的特征索引
    """
    indices = np.argsort(importances)[::-1]  # 从大到小
    top_k_idx = indices[:k]
    selected_features = [feature_names[i] for i in top_k_idx]
    return selected_features, top_k_idx


def compute_feature_retention_curve(importances, steps=None):
    """
    计算特征保留数量与累积重要性的关系

    Returns:
        n_features_list, cumulative_importance_list
    """
    if steps is None:
        steps = list(range(1, 50)) + list(range(50, 785, 25))
    sorted_imp = np.sort(importances)[::-1]
    cumsum = np.cumsum(sorted_imp)
    total = cumsum[-1]
    return steps, [cumsum[min(n, 783)] / total for n in steps]


def plot_retention_curve(importances, save_path=None, figsize=(10, 6)):
    """绘制特征累积重要性曲线"""
    steps, ratios = compute_feature_retention_curve(importances)

    plt.figure(figsize=figsize)
    plt.plot(steps, ratios, 'b-o', markersize=3, linewidth=1.5)
    plt.axhline(y=0.9, color='r', linestyle='--', alpha=0.7, label='90% importance')
    plt.axhline(y=0.95, color='g', linestyle='--', alpha=0.7, label='95% importance')
    plt.xlabel('Number of Top Features', fontsize=12)
    plt.ylabel('Cumulative Importance Ratio', fontsize=12)
    plt.title('Feature Importance Retention Curve', fontsize=14)
    plt.grid(alpha=0.3)
    plt.legend()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Save] Retention curve saved to {save_path}")
    plt.close()


# ── 4. 对比评估 ────────────────────────────────────────────────────

def evaluate_model(model, X_val, y_val):
    """评估模型并返回详细指标"""
    y_pred = model.predict(X_val)
    acc = accuracy_score(y_val, y_pred)
    f1_per_class = f1_score(y_val, y_pred, average=None)
    report = classification_report(y_val, y_pred, output_dict=True)
    cm = confusion_matrix(y_val, y_pred)

    return {
        'accuracy': acc,
        'accuracy_pct': acc * 100,
        'f1_per_class': f1_per_class,
        'classification_report': report,
        'confusion_matrix': cm,
        'y_pred': y_pred,
        'n_samples': len(y_val),
    }


def print_comparison_results(results_orig, results_aug, label_orig='Original', label_aug='Augmented'):
    """打印原始 vs 增强数据的对比结果"""
    print("\n" + "="*70)
    print("COMPARISON: Original Data vs Augmented Data")
    print("="*70)

    print(f"\n{'Metric':<25} {label_orig:<20} {label_aug:<20}")
    print("-"*65)
    print(f"{'Accuracy':<25} {results_orig['accuracy_pct']:<20.2f} {results_aug['accuracy_pct']:<20.2f}")

    print(f"\nPer-class F1 Scores:")
    print(f"{'Class':<10} {label_orig:<20} {label_aug:<20}")
    print("-"*50)
    for i in range(10):
        print(f"{i:<10} {results_orig['f1_per_class'][i]:<20.4f} {results_aug['f1_per_class'][i]:<20.4f}")

    print("\n" + "="*70)


def print_dimension_reduction_results(results_baseline, results_optimized):
    """打印降维优化对比结果"""
    print("\n" + "="*70)
    print("COMPARISON: Full Features vs Top-K Reduced Features")
    print("="*70)

    print(f"\n{'Metric':<30} {'Full (784d)':<20} {'Reduced (Top-K)':<20}")
    print("-"*70)
    print(f"{'Accuracy':<30} {results_baseline['accuracy_pct']:<20.2f} {results_optimized['accuracy_pct']:<20.2f}")

    print(f"\nPer-class F1 Scores:")
    print(f"{'Class':<15} {'Full (784d)':<20} {'Reduced (Top-K)':<20}")
    print("-"*55)
    for i in range(10):
        print(f"{i:<15} {results_baseline['f1_per_class'][i]:<20.4f} {results_optimized['f1_per_class'][i]:<20.4f}")

    print("\n" + "="*70)