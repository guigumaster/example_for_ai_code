"""评估指标工具"""


def print_evaluation_results(results):
    """打印评估结果"""
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"\nAccuracy: {results['accuracy']:.4f} ({results['accuracy_pct']:.2f}%)")
    print(f"Samples: {results['n_samples']}")

    if 'training_time' in results:
        print(f"Training time: {results['training_time']:.2f}s")
    if 'feature_time' in results:
        print(f"Feature extraction time: {results['feature_time']:.2f}s")

    print("\nClassification Report:")
    print(results['classification_report'])
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])
    print("="*50)
