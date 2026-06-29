"""
可视化工具模块

包含混淆矩阵、F1 对比柱状图等可视化函数
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(cm, class_names=range(10), title='Confusion Matrix',
                          save_path=None, figsize=(9, 7)):
    """绘制混淆矩阵"""
    plt.figure(figsize=figsize)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title, fontsize=14)
    plt.xlabel('Predicted', fontsize=12)
    plt.ylabel('True', fontsize=12)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Save] Confusion matrix saved to {save_path}")
    plt.close()


def plot_f1_comparison(f1_orig, f1_aug, class_names=range(10),
                       label_orig='Original', label_aug='Augmented',
                       title='Per-class F1 Score Comparison',
                       save_path=None, figsize=(12, 6)):
    """对比原始和增强数据的各类别 F1 分数"""
    x = np.arange(len(class_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=figsize)
    bars1 = ax.bar(x - width/2, f1_orig, width, label=label_orig, alpha=0.8)
    bars2 = ax.bar(x + width/2, f1_aug, width, label=label_aug, alpha=0.8)

    ax.set_xlabel('Digit Class', fontsize=12)
    ax.set_ylabel('F1 Score', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(class_names)
    ax.legend()
    ax.set_ylim([0, 1.05])
    ax.grid(axis='y', alpha=0.3)

    for bar in bars1:
        h = bar.get_height()
        ax.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        h = bar.get_height()
        ax.annotate(f'{h:.3f}', xy=(bar.get_x() + bar.get_width()/2, h),
                    xytext=(0, 3), textcoords='offset points', ha='center', va='bottom', fontsize=8)

    fig.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Save] F1 comparison saved to {save_path}")
    plt.close()


def plot_accuracy_comparison(acc_dict, title='Accuracy Comparison',
                             save_path=None, figsize=(8, 6)):
    """绘制多个实验的准确率对比柱状图"""
    labels = list(acc_dict.keys())
    values = list(acc_dict.values())

    plt.figure(figsize=figsize)
    bars = plt.bar(labels, values, alpha=0.8, color=['steelblue', 'orange', 'green'])
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.title(title, fontsize=14)
    plt.ylim([min(values) - 1, max(values) + 1])

    for bar, v in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f'{v:.2f}%', ha='center', va='bottom', fontsize=11)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Save] Accuracy comparison saved to {save_path}")
    plt.close()


def visualize_digit_samples(X, y, class_names=range(10), n_samples=5,
                            title='Sample Digits', save_path=None, figsize=(12, 5)):
    """可视化每个类别的数字样本"""
    fig, axes = plt.subplots(2, 5, figsize=figsize)
    axes = axes.flatten()

    for cls in class_names:
        idxs = np.where(y == cls)[0][:n_samples]
        ax = axes[cls]
        for i, idx in enumerate(idxs):
            img = X[idx].reshape(28, 28)
            ax.imshow(img, cmap='gray', interpolation='nearest')
            ax.set_title(f'Digit {cls}', fontsize=10)
            ax.axis('off')

    fig.suptitle(title, fontsize=14)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"[Save] Samples saved to {save_path}")
    plt.close()