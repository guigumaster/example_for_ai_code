"""评估指标工具 (支持 CNN 和 sklearn 兼容模式)"""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def print_evaluation_results(results):
    """打印评估结果 (兼容 dict 格式)"""
    acc = results.get('accuracy', 0.0)
    acc_pct = results.get('accuracy_pct', acc * 100.0)
    n_samples = results.get('n_samples', 0)

    print("\n" + "=" * 50)
    print("Evaluation Results")
    print("=" * 50)
    print(f"\nAccuracy: {acc:.4f} ({acc_pct:.2f}%)")
    print(f"Samples: {n_samples}")

    # Optional detailed metrics
    if 'predictions' in results and 'labels' in results:
        y_pred = results['predictions']
        y_true = results['labels']
        print("\nClassification Report:")
        print(classification_report(y_true, y_pred))
        print("\nConfusion Matrix:")
        print(confusion_matrix(y_true, y_pred))
    elif 'classification_report' in results:
        print("\nClassification Report:")
        print(results['classification_report'])
        print("\nConfusion Matrix:")
        print(results['confusion_matrix'])

    print("=" * 50)


def compute_metrics(y_true, y_pred):
    """计算分类指标"""
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'accuracy_pct': accuracy_score(y_true, y_pred) * 100.0,
        'classification_report': classification_report(y_true, y_pred),
        'confusion_matrix': confusion_matrix(y_true, y_pred),
        'n_samples': len(y_true),
        'predictions': np.array(y_pred),
        'labels': np.array(y_true),
    }