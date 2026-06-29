"""评估指标工具"""


def print_evaluation_results(results):
    """打印评估结果"""
    print("\n" + "="*60)
    print("Evaluation Results")
    print("="*60)

    # 模型名称
    if 'model_name' in results:
        print(f"\nModel: {results['model_name']}")
    if 'feature_dim' in results:
        print(f"Feature Dimension: {results['feature_dim']}")
    if 'training_time' in results:
        print(f"Training Time: {results['training_time']:.2f}s")

    print(f"\nAccuracy: {results['accuracy']:.4f} ({results['accuracy_pct']:.2f}%)")
    print(f"Samples: {results['n_samples']}")

    # 交叉验证分数
    if 'cv_scores' in results and results['cv_scores'] is not None:
        scores = results['cv_scores']
        print(f"CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

    print("\nClassification Report:")
    print(results['classification_report'])
    print("\nConfusion Matrix:")
    print(results['confusion_matrix'])

    # 每类准确率
    cm = results['confusion_matrix']
    n_classes = cm.shape[0]
    print("\nPer-class Accuracy:")
    for i in range(n_classes):
        total = cm[i, :].sum()
        correct = cm[i, i]
        if total > 0:
            print(f"  Digit {i}: {correct/total*100:.2f}% ({correct}/{total})")
    print("="*60)
