"""评估指标工具"""


def print_evaluation_results(results, title="Evaluation"):
    """打印评估结果

    Args:
        results: dict 包含 accuracy, accuracy_pct, classification_report, confusion_matrix, n_samples
        title: 数据集名称 (如 "验证集", "测试集")
    """
    print(f"\n{'='*50}")
    print(f" {title} 评估结果")
    print(f"{'='*50}")
    print(f"  准确率: {results['accuracy']:.4f} ({results['accuracy_pct']:.2f}%)")
    print(f"  样本数: {results['n_samples']}")
    print(f"\n分类报告:")
    print(results['classification_report'])
    print(f"\n混淆矩阵:")
    print(results['confusion_matrix'])
    print(f"{'='*50}")