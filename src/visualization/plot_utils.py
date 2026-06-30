"""
可视化工具: SHAP 归因图、混淆类对比图、特征对比图等
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')  # 非交互式后端
import matplotlib.pyplot as plt
from pathlib import Path


def _reshape_to_image(x_flat):
    """将 784 维向量转为 28x28 图像"""
    return x_flat.reshape(28, 28)


def plot_shap_summary(shap_values, X, class_names=None, save_path=None):
    """
    绘制 SHAP 归因总结图 (每个类别的重要像素热力图)

    Args:
        shap_values: SHAP 值列表 (n_classes x n_samples x n_features)
        X: 原始数据 (n_samples, 784)
        class_names: 类别名列表
        save_path: 保存路径 (可选)
    """
    # shap_values is (n_samples, n_features, n_classes) in SHAP 0.52+
    n_classes = shap_values.shape[2]
    if class_names is None:
        class_names = [str(i) for i in range(n_classes)]

    n_cols = 5
    n_rows = (n_classes + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 3))
    axes = axes.flatten()

    for i in range(n_classes):
        ax = axes[i]
        mean_shap = np.abs(shap_values[:, :, i]).mean(axis=0)
        shap_img = _reshape_to_image(mean_shap)

        im = ax.imshow(shap_img, cmap='Reds', interpolation='nearest')
        ax.set_title(f'Class {class_names[i]}')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)

    for i in range(n_classes, len(axes)):
        axes[i].axis('off')

    plt.suptitle('SHAP Feature Importance by Class', fontsize=14)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"SHAP summary saved to {save_path}")

    plt.close()


def plot_confusing_pairs_analysis(shap_values, class_a, class_b, class_names=None, save_path=None):
    """
    绘制混淆类别对的 SHAP 归因对比图

    Args:
        shap_values: SHAP 值列表
        class_a, class_b: 要对比的两个类别
        class_names: 类别名列表
        save_path: 保存路径
    """
    if class_names is None:
        class_names = [str(i) for i in range(10)]

    # shap_values is (n_samples, n_features, n_classes) in SHAP 0.52+
    mean_shap_a = np.abs(shap_values[:, :, class_a]).mean(axis=0)
    mean_shap_b = np.abs(shap_values[:, :, class_b]).mean(axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))

    # 类别 A 的归因
    im0 = axes[0].imshow(_reshape_to_image(mean_shap_a), cmap='Reds', interpolation='nearest')
    axes[0].set_title(f'Class {class_names[class_a]} SHAP')
    axes[0].axis('off')
    plt.colorbar(im0, ax=axes[0], fraction=0.046)

    # 类别 B 的归因
    im1 = axes[1].imshow(_reshape_to_image(mean_shap_b), cmap='Reds', interpolation='nearest')
    axes[1].set_title(f'Class {class_names[class_b]} SHAP')
    axes[1].axis('off')
    plt.colorbar(im1, ax=axes[1], fraction=0.046)

    # 差异 (A - B)
    diff = mean_shap_a - mean_shap_b
    vmax = max(np.abs(diff).max(), 1e-6)
    im2 = axes[2].imshow(_reshape_to_image(diff), cmap='RdBu_r', vmin=-vmax, vmax=vmax, interpolation='nearest')
    axes[2].set_title(f'Difference ({class_names[class_a]}-{class_names[class_b]})')
    axes[2].axis('off')
    plt.colorbar(im2, ax=axes[2], fraction=0.046)

    plt.suptitle(f'SHAP Attribution Comparison: Class {class_names[class_a]} vs {class_names[class_b]}', fontsize=13)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Confusing pair analysis saved to {save_path}")

    plt.close()


def plot_feature_comparison(results_dict, metric='accuracy_pct', save_path=None):
    """
    绘制不同特征集/模型的性能对比条形图

    Args:
        results_dict: {name: metrics_dict}
        metric: 对比的指标名
        save_path: 保存路径
    """
    names = list(results_dict.keys())
    values = [results_dict[n].get(metric, 0) for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, values, color=['#3498db', '#2ecc71', '#e74c3c', '#f39c12'])

    # 在柱状图上标数值
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                f'{val:.2f}', ha='center', va='bottom', fontweight='bold')

    ax.set_ylabel(metric.replace('_', ' ').title())
    ax.set_title(f'Model Comparison - {metric.replace("_", " ").title()}')
    ax.set_ylim(0, max(values) * 1.15)
    plt.xticks(rotation=15)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Feature comparison saved to {save_path}")

    plt.close()


def plot_augmentation_samples(X_original, X_augmented, n_samples=5, save_path=None):
    """
    绘制原始图像与增强后图像的对比

    Args:
        X_original: 原始图像 (n, 784)
        X_augmented: 增强后图像 (n, 784)
        n_samples: 展示样本数
        save_path: 保存路径
    """
    n = min(n_samples, len(X_original), len(X_augmented))
    fig, axes = plt.subplots(2, n, figsize=(n * 2, 4))

    for i in range(n):
        axes[0, i].imshow(_reshape_to_image(X_original[i]), cmap='gray')
        axes[0, i].set_title(f'Original {i+1}')
        axes[0, i].axis('off')

        axes[1, i].imshow(_reshape_to_image(X_augmented[i]), cmap='gray')
        axes[1, i].set_title(f'Augmented {i+1}')
        axes[1, i].axis('off')

    plt.suptitle('Data Augmentation Samples', fontsize=13)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Augmentation samples saved to {save_path}")

    plt.close()


def save_shap_heatmap(shap_values, class_idx, X_sample, save_path, title=None):
    """
    保存单张图像的 SHAP 热力图

    Args:
        shap_values: SHAP 值列表
        class_idx: 类别索引
        X_sample: 单张图像 (784,)
        save_path: 保存路径
        title: 标题
    """
    # shap_values is (n_samples, n_features, n_classes) in SHAP 0.52+
    shap_for_class = shap_values[:, :, class_idx]  # (n_samples, n_features)
    # 如果是批量数据, 取第一个
    if shap_for_class.ndim == 2:
        shap_for_sample = shap_for_class[0]
    else:
        shap_for_sample = shap_for_class

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(_reshape_to_image(X_sample), cmap='gray')
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    vmax = max(np.abs(shap_for_sample).max(), 1e-6)
    im = axes[1].imshow(_reshape_to_image(shap_for_sample), cmap='RdBu_r',
                         vmin=-vmax, vmax=vmax, interpolation='nearest')
    axes[1].set_title(f'SHAP Heatmap (Class {class_idx})')
    axes[1].axis('off')
    plt.colorbar(im, ax=axes[1], fraction=0.046)

    if title:
        plt.suptitle(title, fontsize=12)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"SHAP heatmap saved to {save_path}")