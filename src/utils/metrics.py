"""评估指标工具"""


def print_evaluation_results(results):
    """打印评估结果"""
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"\nAccuracy: {results['accuracy']:.4f} ({results['accuracy_pct']:.2f}%)")
    print(f"Samples: {results['n_samples']}")
    print("\nClassification Report:")
    print(results['classification_report'])
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])
    print("="*50)
