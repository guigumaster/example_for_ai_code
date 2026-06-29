"""
评估指标工具 - 增强版
支持详细分类报告、模型对比、像素归因分析
"""

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score


def print_evaluation_results(results, title="Evaluation Results"):
    """打印评估结果（增强版）"""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)
    print(f"  Accuracy : {results['accuracy']:.4f} ({results['accuracy_pct']:.2f}%)")
    print(f"  Samples  : {results['n_samples']}")
    if 'macro_f1' in results:
        print(f"  Macro F1 : {results['macro_f1']:.4f}")
    if 'weighted_f1' in results:
        print(f"  Weighted F1 : {results['weighted_f1']:.4f}")
    if 'training_time' in results:
        print(f"  Training Time : {results['training_time']:.2f}s")
    if 'feature_dim' in results:
        print(f"  Feature Dim : {results['feature_dim']}")
    print("\n  Classification Report:")
    print(results['classification_report'])
    print("\n  Confusion Matrix:")
    print(results['confusion_matrix'])
    print("=" * 60)

    # 如果有每类 F1，打印薄弱类别
    if 'per_class_f1' in results:
        f1s = results['per_class_f1']
        weak = sorted([(d, f1s[d]) for d in range(10)], key=lambda x: x[1])
        print("\n  Per-class F1 (worst → best):")
        for digit, f1 in weak:
            marker = " ⚠" if f1 < 0.96 else ""
            print(f"    digit {digit}: {f1:.4f}{marker}")
        print("=" * 60)


def compare_results(baseline, improved):
    """对比 baseline 和改进后的结果"""
    print("\n" + "=" * 60)
    print("  Model Comparison")
    print("=" * 60)
    acc_gain = improved['accuracy_pct'] - baseline['accuracy_pct']
    print(f"  Accuracy : {baseline['accuracy_pct']:.2f}% → {improved['accuracy_pct']:.2f}%"
          f"  (Δ = {acc_gain:+.2f}%)")

    if 'macro_f1' in baseline and 'macro_f1' in improved:
        f1_gain = improved['macro_f1'] - baseline['macro_f1']
        print(f"  Macro F1 : {baseline['macro_f1']:.4f} → {improved['macro_f1']:.4f}"
              f"  (Δ = {f1_gain:+.4f})")

    if 'per_class_f1' in baseline and 'per_class_f1' in improved:
        print("\n  Per-class F1 improvement:")
        for d in range(10):
            b_f1 = baseline['per_class_f1'][d]
            i_f1 = improved['per_class_f1'][d]
            delta = i_f1 - b_f1
            sign = "+" if delta >= 0 else ""
            print(f"    digit {d}: {b_f1:.4f} → {i_f1:.4f}  ({sign}{delta:.4f})")

    print("=" * 60)


def compute_full_metrics(y_true, y_pred, training_time=None, feature_dim=None):
    """计算完整的评估指标"""
    report_dict = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    per_class_f1 = np.array([report_dict[str(i)]['f1-score'] for i in range(10)])
    macro_f1 = f1_score(y_true, y_pred, average='macro')
    weighted_f1 = f1_score(y_true, y_pred, average='weighted')
    acc = np.mean(y_true == y_pred)

    results = {
        'accuracy': acc,
        'accuracy_pct': acc * 100,
        'macro_f1': macro_f1,
        'weighted_f1': weighted_f1,
        'per_class_f1': per_class_f1,
        'classification_report': classification_report(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
        'n_samples': len(y_true),
    }
    if training_time is not None:
        results['training_time'] = training_time
    if feature_dim is not None:
        results['feature_dim'] = feature_dim
    return results


def print_attribution_analysis(feature_importances, shape=(28, 28), top_k=50):
    """
    打印像素归因分析结果

    参数:
        feature_importances: 形状为 (n_features,) 或 (n_features,) 的数组
        shape: 图像形状 (h, w)
        top_k: 打印最重要的 top_k 个像素位置
    """
    print("\n" + "=" * 60)
    print("  Pixel Attribution Analysis (Feature Importance)")
    print("=" * 60)

    # 找到最重要的像素
    top_indices = np.argsort(feature_importances)[::-1][:top_k]
    top_values = feature_importances[top_indices]

    print(f"\n  Top {top_k} Most Important Pixels (row, col):")
    for i, (idx, val) in enumerate(zip(top_indices, top_values)):
        row = idx // shape[1]
        col = idx % shape[1]
        print(f"    #{i+1:2d}: pixel ({row:2d}, {col:2d})  importance = {val:.6f}")

    # 绘制重要性热图（文本版）
    importance_map = feature_importances.reshape(shape)
    print("\n  Importance Heatmap (row sums):")
    row_importance = importance_map.sum(axis=1)
    for r in range(shape[0]):
        bar_len = int(row_importance[r] / row_importance.max() * 40)
        bar = "█" * bar_len
        print(f"    row {r:2d}: {bar} ({row_importance[r]:.4f})")

    print("=" * 60)


def print_selection_summary(original_dim, selected_dim, importance_threshold):
    """打印特征选择摘要"""
    reduction_pct = (1 - selected_dim / original_dim) * 100
    print(f"\n  Feature Selection Summary:")
    print(f"    Original dimension     : {original_dim}")
    print(f"    Selected dimension     : {selected_dim}")
    print(f"    Importance threshold   : {importance_threshold:.6f}")
    print(f"    Dimensionality reduction: {reduction_pct:.1f}%")


__all__ = [
    'print_evaluation_results',
    'compare_results',
    'compute_full_metrics',
    'print_attribution_analysis',
    'print_selection_summary',
]