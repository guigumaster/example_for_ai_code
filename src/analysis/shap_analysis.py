"""
第二阶段: SHAP TreeExplainer 像素级归因分析

用于:
    - 对 Random Forest 模型进行 SHAP 归因
    - 识别每个数字的关键判别像素区域
    - 对比易混淆类别 (3/5/8/9) 的归因差异
"""

import numpy as np
import shap
from sklearn.ensemble import RandomForestClassifier


class SHAPAnalyzer:
    """
    SHAP TreeExplainer 分析器

    对训练好的 Random Forest 模型进行像素级 SHAP 归因分析
    """

    def __init__(self, model: RandomForestClassifier, background_size=100):
        """
        Args:
            model: 训练好的 RandomForestClassifier 实例
            background_size: 背景数据集大小 (用于 TreeExplainer)
        """
        self.model = model
        self.explainer = None
        self.background_size = background_size

    def fit(self, X_background):
        """
        初始化 TreeExplainer 的背景数据

        Args:
            X_background: 背景数据, shape (n_samples, n_features)
        """
        # 如果背景数据太大则采样
        if len(X_background) > self.background_size:
            rng = np.random.RandomState(42)
            idx = rng.choice(len(X_background), self.background_size, replace=False)
            X_background = X_background[idx]

        self.explainer = shap.TreeExplainer(
            self.model, X_background,
            feature_perturbation="tree_path_dependent"
        )
        print(f"SHAP TreeExplainer initialized with {len(X_background)} background samples")
        return self

    def explain(self, X):
        """
        计算 SHAP 值

        Args:
            X: 待解释数据, shape (n_samples, n_features)

        Returns:
            shap_values: list of arrays, 每个类别一个 shape (n_samples, n_features)
            expected_value: 基值
        """
        if self.explainer is None:
            raise ValueError("Must call fit() first to initialize the explainer")

        shap_values = self.explainer.shap_values(X, check_additivity=False)
        # shap_values is a 3D array: (n_samples, n_features, n_classes) in SHAP 0.52+
        return shap_values, self.explainer.expected_value

    def get_top_pixels(self, shap_values, class_idx, top_k=50):
        """
        获取指定类别的 Top-K 重要像素索引

        Args:
            shap_values: explain() 返回的 SHAP 值 (3D array: n_samples x n_features x n_classes)
            class_idx: 目标类别 (0-9)
            top_k: 保留的像素数

        Returns:
            top_indices: Top-K 像素的列索引 (按 SHAP 绝对值排序)
            top_values: 对应的 SHAP 值
        """
        # shap_values[:, :, class_idx] 形状: (n_samples, n_features)
        # 取平均绝对值作为全局重要性
        mean_abs_shap = np.abs(shap_values[:, :, class_idx]).mean(axis=0)
        top_indices = np.argsort(mean_abs_shap)[::-1][:top_k]
        top_values = mean_abs_shap[top_indices]
        return top_indices, top_values

    def get_global_top_pixels(self, shap_values, top_k=50):
        """
        获取全局 Top-K 重要像素 (所有类别平均)

        Args:
            shap_values: explain() 返回的 SHAP 值 (3D array: n_samples x n_features x n_classes)
            top_k: 保留的像素数

        Returns:
            top_indices: 全局 Top-K 像素索引
        """
        n_classes = shap_values.shape[2]
        all_mean_abs = np.zeros(shap_values.shape[1])
        for c in range(n_classes):
            all_mean_abs += np.abs(shap_values[:, :, c]).mean(axis=0)
        all_mean_abs /= n_classes
        top_indices = np.argsort(all_mean_abs)[::-1][:top_k]
        return top_indices


def analyze_confusing_pairs(shap_values, class_a, class_b, pixel_threshold=None):
    """
    分析易混淆类别对的归因差异

    Args:
        shap_values: SHAP 值 (3D array: n_samples x n_features x n_classes)
        class_a: 类别 A
        class_b: 类别 B
        pixel_threshold: SHAP 值差异阈值 (None 时使用百分位数自动确定)

    Returns:
        diff_pixels: 两类之间有显著归因差异的像素索引
        diff_scores: 对应的差异分数
    """
    # 计算每个类别在所有样本上的平均 SHAP 值
    # shap_values is (n_samples, n_features, n_classes)
    mean_shap_a = np.mean(shap_values[:, :, class_a], axis=0)
    mean_shap_b = np.mean(shap_values[:, :, class_b], axis=0)

    # 计算归因差异
    diff = np.abs(mean_shap_a - mean_shap_b)

    if pixel_threshold is None:
        # 使用 90 分位数作为阈值, 自动适应 SHAP 值量级
        pixel_threshold = np.percentile(diff, 90)

    significant = diff > pixel_threshold

    diff_pixels = np.where(significant)[0]
    diff_scores = diff[significant]

    # 按差异大小降序排列
    order = np.argsort(diff_scores)[::-1]
    diff_pixels = diff_pixels[order]
    diff_scores = diff_scores[order]

    return diff_pixels, diff_scores


def get_discriminative_pixels(shap_values, class_idx, background_shap_values=None, top_k=100):
    """
    获取指定类别中具有正判别力的像素 (正向 SHAP 值高的像素)

    Args:
        shap_values: SHAP 值 (3D array: n_samples x n_features x n_classes)
        class_idx: 目标类别
        background_shap_values: 背景 SHAP 值 (用于对比)
        top_k: 保留的像素数

    Returns:
        pos_pixels: 对分类起正向作用的 Top-K 像素索引
    """
    mean_shap = np.mean(shap_values[:, :, class_idx], axis=0)

    if background_shap_values is not None:
        # 减去背景均值, 增强判别力
        n_classes = shap_values.shape[2]
        other_means = [np.mean(shap_values[:, :, c], axis=0) for c in range(n_classes) if c != class_idx]
        bg_mean = np.mean(other_means, axis=0)
        discriminative = mean_shap - bg_mean
    else:
        discriminative = mean_shap

    pos_pixels = np.argsort(np.abs(discriminative))[::-1][:top_k]
    return pos_pixels


# ========== 第四阶段: 样本级难易度评估 ==========

def compute_sample_difficulty(shap_values, pooling='mean'):
    """
    基于 SHAP 幅值 (|SHAP|) 计算每个样本的难易度分数

    核心思路:
      如果一个样本的 SHAP 幅值整体较大, 说明模型对该样本的预测
      高度依赖于某些特征的贡献, 通常意味着该样本处于决策边界附近
      或特征模式复杂, 属于 "难例"。

    Args:
        shap_values: SHAP 值 (n_samples, n_features, n_classes)
        pooling: 聚合方式
            'mean' - 对所有类别和特征取平均 SHAP 绝对值
            'max'  - 取所有类别和特征的最大 SHAP 绝对值
            'sum'  - 取所有类别和特征的 SHAP 绝对值之和

    Returns:
        difficulty_scores: shape (n_samples,), 值越大表示样本越难
    """
    # 对特征维度和类别维度聚合
    abs_shap = np.abs(shap_values)  # (n_samples, n_features, n_classes)

    if pooling == 'mean':
        scores = abs_shap.mean(axis=(1, 2))
    elif pooling == 'max':
        scores = abs_shap.max(axis=(1, 2))
    elif pooling == 'sum':
        scores = abs_shap.sum(axis=(1, 2))
    else:
        raise ValueError(f"Unknown pooling method: {pooling}, use 'mean', 'max', or 'sum'")

    return scores


def identify_hard_samples(difficulty_scores, percentile=70):
    """
    根据难易度分数识别难例样本

    Args:
        difficulty_scores: shape (n_samples,), 样本难易度分数
        percentile: 百分位数阈值, 高于此阈值的样本被视为难例

    Returns:
        hard_mask: bool array, shape (n_samples,), 难例为 True
        threshold: 使用的阈值
    """
    threshold = np.percentile(difficulty_scores, percentile)
    hard_mask = difficulty_scores >= threshold
    return hard_mask, threshold


def resample_hard_samples(X, y, difficulty_scores, hard_mask, multiplier=2.0, random_state=42):
    """
    对难例进行重采样 (过采样), 使模型在训练中更关注难例

    Args:
        X: 特征矩阵 (n_samples, n_features)
        y: 标签 (n_samples,)
        difficulty_scores: 难易度分数
        hard_mask: 难例掩码
        multiplier: 难例重采样倍率
        random_state: 随机种子

    Returns:
        X_resampled, y_resampled: 重采样后的数据集
        resample_weights: 每个原始样本的采样权重
    """
    rng = np.random.RandomState(random_state)
    n = len(X)

    # 计算每个样本的权重
    resample_weights = np.ones(n, dtype=np.float32)
    resample_weights[hard_mask] = multiplier

    # 基于权重进行重采样 (保持总样本数大致不变)
    n_total = int(np.sum(resample_weights))
    indices = rng.choice(n, size=n_total, p=resample_weights / resample_weights.sum())

    X_resampled = X[indices]
    y_resampled = y[indices]

    hard_count = hard_mask.sum()
    print(f"  Hard samples: {hard_count}/{n} ({100*hard_count/n:.1f}%)")
    print(f"  Resampled dataset size: {len(X_resampled)} (multiplier={multiplier:.1f})")

    return X_resampled, y_resampled, resample_weights