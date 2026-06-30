"""
第三阶段: 基于 SHAP 归因的层级特征工程

构建三种特征集进行对比:
    A: 原始 784 像素 (baseline)
    B: SHAP 筛选像素 + 邻域均值 (基于归因结果)
    C: HOG + 区域密度 + SHAP 特征 (混合特征)
"""

import numpy as np
from skimage.feature import hog
from skimage.transform import resize


def _reshape_to_image(X):
    """将扁平向量转为 28x28 图像"""
    if X.ndim == 1:
        return X.reshape(28, 28)
    return X.reshape(-1, 28, 28)


def _get_neighborhood_mean(img_2d, row, col, radius=1):
    """
    计算 (row, col) 像素的邻域均值 (不包括中心像素)

    Args:
        img_2d: 28x28 图像
        row, col: 像素坐标
        radius: 邻域半径

    Returns:
        邻域均值
    """
    r_min = max(0, row - radius)
    r_max = min(28, row + radius + 1)
    c_min = max(0, col - radius)
    c_max = min(28, col + radius + 1)

    patch = img_2d[r_min:r_max, c_min:c_max]
    total = patch.size
    center_val = img_2d[row, col]

    # 计算均值时排除中心像素
    neighborhood_sum = patch.sum() - center_val
    neighborhood_count = total - 1

    if neighborhood_count > 0:
        return neighborhood_sum / neighborhood_count
    return 0.0


# ========== 特征集 A: 原始 784 像素 ==========

def build_feature_set_a(X):
    """
    特征集 A: 原始 784 像素 (基线特征)

    Args:
        X: shape (n_samples, 784)

    Returns:
        shape (n_samples, 784)
    """
    return X.copy()


# ========== 特征集 B: SHAP 筛选像素 + 邻域均值 ==========

def build_feature_set_b(X, top_pixels_indices, neighborhood_radius=1):
    """
    特征集 B: SHAP 筛选的 Top-K 像素 + 对应邻域均值

    Args:
        X: shape (n_samples, 784)
        top_pixels_indices: SHAP 选中的重要像素索引 (1D array)
        neighborhood_radius: 邻域半径

    Returns:
        shape (n_samples, 2 * len(top_pixels_indices))
    """
    n_samples = X.shape[0]
    images = _reshape_to_image(X)  # (n_samples, 28, 28)
    n_pixels = len(top_pixels_indices)

    features = np.zeros((n_samples, 2 * n_pixels), dtype=np.float32)

    for i in range(n_samples):
        img_2d = images[i]
        for j, pixel_idx in enumerate(top_pixels_indices):
            row = pixel_idx // 28
            col = pixel_idx % 28
            # 原始像素值
            features[i, j] = img_2d[row, col]
            # 邻域均值
            features[i, n_pixels + j] = _get_neighborhood_mean(
                img_2d, row, col, radius=neighborhood_radius
            )

    return features


# ========== 特征集 C: HOG + 区域密度 + SHAP 特征 ==========

def extract_hog_features(X, pixels_per_cell=(4, 4), cells_per_block=(2, 2)):
    """
    提取 HOG 特征

    Args:
        X: shape (n_samples, 784)
        pixels_per_cell: HOG 每个 cell 的像素数
        cells_per_block: HOG 每个 block 的 cell 数

    Returns:
        hog_features: shape (n_samples, n_hog_features)
    """
    images = _reshape_to_image(X)
    hog_features_list = []

    for i in range(len(images)):
        # HOG 需要 [0,1] 范围的图像
        feat = hog(
            images[i],
            pixels_per_cell=pixels_per_cell,
            cells_per_block=cells_per_block,
            orientations=9,
            block_norm='L2-Hys',
            feature_vector=True
        )
        hog_features_list.append(feat)

    return np.array(hog_features_list, dtype=np.float32)


def extract_region_density_features(X, grid_size=4):
    """
    提取区域密度特征: 将 28x28 图像划分为 grid_size x grid_size 的区域,
    每个区域计算像素均值 (非零像素密度)

    Args:
        X: shape (n_samples, 784)
        grid_size: 划分网格数 (如 4 表示 4x4=16 个区域)

    Returns:
        density_features: shape (n_samples, grid_size * grid_size)
    """
    images = _reshape_to_image(X)  # (n_samples, 28, 28)
    n_samples = len(images)
    cell_h = 28 // grid_size
    cell_w = 28 // grid_size
    n_regions = grid_size * grid_size

    features = np.zeros((n_samples, n_regions), dtype=np.float32)

    for i in range(n_samples):
        idx = 0
        for r in range(grid_size):
            for c in range(grid_size):
                region = images[i, r * cell_h:(r + 1) * cell_h, c * cell_w:(c + 1) * cell_w]
                features[i, idx] = region.mean()
                idx += 1

    return features


def build_shap_weighted_features(X, shap_values, class_indices=None, top_k_per_class=20):
    """
    基于 SHAP 值构建加权特征:
    对每个类别选择 Top-K 最重要像素, 取像素值乘以对应 SHAP 重要性权重

    Args:
        X: shape (n_samples, 784)
        shap_values: SHAP 值列表 (n_classes x n_samples x n_features)
        class_indices: 需要关注的类别列表 (None 表示所有类别)
        top_k_per_class: 每个类别选取的像素数

    Returns:
        weighted_features: shape (n_samples, n_classes * top_k_per_class)
        pixel_indices: 选中的像素索引
    """
    if class_indices is None:
        class_indices = list(range(shap_values.shape[2]))

    n_classes = len(class_indices)
    all_selected_pixels = []
    weights = []

    for cls in class_indices:
        # shap_values is (n_samples, n_features, n_classes) in SHAP 0.52+
        mean_abs_shap = np.abs(shap_values[:, :, cls]).mean(axis=0)
        top_idx = np.argsort(mean_abs_shap)[::-1][:top_k_per_class]
        all_selected_pixels.append(top_idx)
        weights.append(mean_abs_shap[top_idx])

    all_selected_pixels = np.concatenate(all_selected_pixels)
    all_weights = np.concatenate(weights)

    # 去重
    unique_pixels, unique_inv = np.unique(all_selected_pixels, return_inverse=True)
    unique_weights = np.zeros(len(unique_pixels))
    for i, w in enumerate(all_weights):
        idx = unique_inv[i]
        unique_weights[idx] = max(unique_weights[idx], w)

    # 构建加权特征
    weighted_features = X[:, unique_pixels] * unique_weights[np.newaxis, :]

    return weighted_features, unique_pixels


def build_feature_set_c(X, hog_features=None, region_density=None, shap_weighted_features=None):
    """
    特征集 C: HOG + 区域密度 + SHAP 加权特征 的拼接

    Args:
        X: shape (n_samples, 784)
        hog_features: shape (n_samples, n_hog) 或 None (自动计算)
        region_density: shape (n_samples, n_regions) 或 None (自动计算)
        shap_weighted_features: shape (n_samples, n_shap_selected) 或 None

    Returns:
        combined_features: shape (n_samples, n_total)
        feature_names: 各特征部分的维度信息
    """
    feature_parts = []
    dim_info = {}

    if hog_features is not None:
        feature_parts.append(hog_features)
        dim_info['hog'] = hog_features.shape[1]

    if region_density is not None:
        feature_parts.append(region_density)
        dim_info['region_density'] = region_density.shape[1]

    if shap_weighted_features is not None:
        feature_parts.append(shap_weighted_features)
        dim_info['shap_weighted'] = shap_weighted_features.shape[1]

    if len(feature_parts) == 0:
        # 默认构建: HOG + region density
        hog_f = extract_hog_features(X)
        rd_f = extract_region_density_features(X, grid_size=4)
        feature_parts = [hog_f, rd_f]
        dim_info = {'hog': hog_f.shape[1], 'region_density': rd_f.shape[1]}

    combined = np.hstack(feature_parts)
    return combined, dim_info


def extract_multi_scale_features(X):
    """
    多尺度特征提取: 结合不同 grid_size 的区域密度

    Args:
        X: shape (n_samples, 784)

    Returns:
        multi_scale: shape (n_samples, 4*4 + 7*7 + 14*14)
    """
    f4 = extract_region_density_features(X, grid_size=4)    # 16
    f7 = extract_region_density_features(X, grid_size=7)    # 49
    f14 = extract_region_density_features(X, grid_size=14)  # 196
    return np.hstack([f4, f7, f14])


# ========== 第四阶段: 阈值校准 ==========

def calibrate_class_thresholds(model, X_val, y_val, confusing_classes, thresholds):
    """
    阈值校准: 对易混淆类别调整决策阈值, 最大化 F1 或准确率

    对于多分类问题, 对每个易混淆类别, 调整其概率阈值:
    当该类别的预测概率超过阈值时, 才判定为该类别;
    否则, 选择次优类别。

    Args:
        model: 训练好的模型 (需有 predict_proba 方法)
        X_val: 验证集特征
        y_val: 验证集标签
        confusing_classes: 需要校准的易混淆类别列表
        thresholds: 候选阈值列表

    Returns:
        best_thresholds: dict {class: best_threshold}
        calibration_improvement: dict {class: {original_f1, best_f1, best_threshold}}
    """
    from sklearn.metrics import f1_score

    proba = model.predict_proba(X_val)
    y_pred_default = model.predict(X_val)
    original_f1_per_class = f1_score(y_val, y_pred_default, average=None)

    best_thresholds = {}
    calibration_improvement = {}

    for cls in confusing_classes:
        best_f1 = 0.0
        best_thr = 0.5

        for thr in thresholds:
            # 应用阈值: 如果该类概率 >= thr, 预测为该类; 否则选次高概率类别
            y_pred_calibrated = y_pred_default.copy()
            for i in range(len(y_val)):
                if proba[i, cls] >= thr:
                    y_pred_calibrated[i] = cls
                else:
                    # 排除该类后选最高概率
                    proba_i = proba[i].copy()
                    proba_i[cls] = -1.0
                    y_pred_calibrated[i] = np.argmax(proba_i)

            f1_cls = f1_score(y_val, y_pred_calibrated, average=None)[cls]
            if f1_cls > best_f1:
                best_f1 = f1_cls
                best_thr = thr

        best_thresholds[cls] = best_thr
        calibration_improvement[cls] = {
            'original_f1': original_f1_per_class[cls],
            'best_f1': best_f1,
            'best_threshold': best_thr,
            'improvement': best_f1 - original_f1_per_class[cls]
        }

        print(f"  Class {cls}: original F1={original_f1_per_class[cls]:.4f}, "
              f"calibrated F1={best_f1:.4f} (threshold={best_thr:.2f}, "
              f"improvement={best_f1 - original_f1_per_class[cls]:+.4f})")

    return best_thresholds, calibration_improvement


def apply_threshold_calibration(proba, best_thresholds):
    """
    在预测时应用阈值校准

    Args:
        proba: 预测概率矩阵 (n_samples, n_classes)
        best_thresholds: dict {class: threshold} 校准阈值

    Returns:
        y_pred: 校准后的预测标签
    """
    y_pred = np.argmax(proba, axis=1)

    for cls, thr in best_thresholds.items():
        for i in range(len(proba)):
            if proba[i, cls] >= thr:
                y_pred[i] = cls
            # 如果 y_pred[i] 原本就是 cls, 保持不变
            # 如果原本不是 cls, 检查是否应该改为 cls
            elif y_pred[i] == cls:
                # 默认预测为该类但概率不够, 选次高
                proba_i = proba[i].copy()
                proba_i[cls] = -1.0
                y_pred[i] = np.argmax(proba_i)

    return y_pred