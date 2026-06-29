"""评估指标工具"""


def print_evaluation_results(results):
    """打印评估结果，兼容 str 和 dict 格式的 classification_report"""
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"\nAccuracy: {results['accuracy']:.4f} ({results['accuracy_pct']:.2f}%)")
    n = results.get('n_samples', None)
    if n is not None:
        print(f"Samples: {n}")
    else:
        # 从 confusion_matrix 推断样本数
        cm = results.get('confusion_matrix')
        if cm is not None:
            print(f"Samples: {cm.sum()}")
    report = results.get('classification_report')
    if isinstance(report, dict):
        # output_dict=True 格式，转成可读字符串
        from sklearn.metrics import classification_report as sk_report
        # Try to reconstruct from the dict - but we don't have y_true/y_pred here
        # Just print summary metrics
        print("\nClassification Report:")
        print(f"{'':>10}", end="")
        for k in ['precision', 'recall', 'f1-score', 'support']:
            print(f"{k:>10}", end="")
        print()
        for cls in sorted([k for k in report.keys() if k.isdigit() or k.lstrip('-').isdigit()],
                          key=lambda x: int(x)):
            v = report[cls]
            print(f"{cls:>10}", end="")
            print(f"{v['precision']:>10.3f}", end="")
            print(f"{v['recall']:>10.3f}", end="")
            print(f"{v['f1-score']:>10.3f}", end="")
            print(f"{v['support']:>10.0f}")
        if 'accuracy' in report:
            print(f"\n{'accuracy':>10} {report['accuracy']:>10.3f}")
        if 'macro avg' in report:
            v = report['macro avg']
            print(f"{'macro avg':>10} {v['precision']:>10.3f} {v['recall']:>10.3f} {v['f1-score']:>10.3f} {v['support']:>10.0f}")
        if 'weighted avg' in report:
            v = report['weighted avg']
            print(f"{'weighted avg':>10} {v['precision']:>10.3f} {v['recall']:>10.3f} {v['f1-score']:>10.3f} {v['support']:>10.0f}")
    elif report is not None:
        print("\nClassification Report:")
        print(report)
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])
    print("="*50)
