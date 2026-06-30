"""
MNIST Digit Recognizer - 三阶段对比实验训练脚本

阶段一: 在线数据增强 (Albumentations) vs 原始数据
阶段二: SHAP TreeExplainer 像素级归因分析
阶段三: 层级特征优化 (三种特征集对比)
"""

import sys
import os
import json
import time
from pathlib import Path

import numpy as np

# 项目根目录
PROJECT_ROOT = Path(__file__).parent.absolute()
sys.path.insert(0, str(PROJECT_ROOT))

from src.data import load_mnist_data, parse_mnist_csv
from src.data.augmentation import OnlineAugmenter, generate_augmented_dataset
from src.models import RandomForestClassifierModel
from src.utils import print_evaluation_results
from src.analysis.shap_analysis import SHAPAnalyzer, analyze_confusing_pairs
from src.analysis.feature_engineering import (
    build_feature_set_a,
    build_feature_set_b,
    build_feature_set_c,
    extract_hog_features,
    extract_region_density_features,
    build_shap_weighted_features,
)
from src.visualization.plot_utils import (
    plot_shap_summary,
    plot_confusing_pairs_analysis,
    plot_feature_comparison,
    plot_augmentation_samples,
)


# ============ 全局配置 ============
CONFIG = {
    'data': {
        'original_train': 'data/original/train.csv',
        'original_val': 'data/original/val.csv',
        'augmented_train': 'data/augmented/train.csv',
        'augmented_val': 'data/augmented/val.csv',
    },
    'model': {
        'n_estimators': 100,
        'random_state': 42,
    },
    'augmentation': {
        'augment_factor': 0.3,       # 增强倍率 (生成 aug_factor * n 的增强样本)
    },
    'shap': {
        'background_size': 50,       # SHAP 背景样本数
        'top_k_pixels': 100,          # 保留的重要像素数
        'n_explain': 200,            # 用于 SHAP 解释的样本数
    },
    'feature_engineering': {
        'hog_pixels_per_cell': (4, 4),
        'hog_cells_per_block': (2, 2),
        'region_density_grid': 4,
        'neighborhood_radius': 1,
        'shap_top_k_per_class': 10,
    },
    'output': {
        'results_dir': 'outputs/results',
        'figures_dir': 'outputs/figures',
        'models_dir': 'outputs/models',
    }
}


def ensure_dirs():
    """创建输出目录"""
    for key in ['results_dir', 'figures_dir', 'models_dir']:
        path = PROJECT_ROOT / CONFIG['output'][key]
        path.mkdir(parents=True, exist_ok=True)


def save_results_json(results, name):
    """保存结果为 JSON"""
    save_dir = PROJECT_ROOT / CONFIG['output']['results_dir']
    save_dir.mkdir(parents=True, exist_ok=True)
    path = save_dir / f'{name}.json'

    serializable = {}
    for k, v in results.items():
        if isinstance(v, (np.ndarray, np.generic)):
            serializable[k] = v.tolist()
        elif isinstance(v, dict):
            serializable[k] = {kk: str(vv) if hasattr(vv, '__len__') and not isinstance(vv, str) else vv
                               for kk, vv in v.items()}
        else:
            serializable[k] = v

    with open(path, 'w') as f:
        json.dump(serializable, f, indent=2)
    print(f"Results saved to {path}")


# ============ 第一阶段: 数据增强对比实验 ============

def phase1_data_augmentation_comparison():
    """
    阶段一: 原始数据 vs 增强数据对比

    流程:
        1. 加载原始数据
        2. 训练原始数据的 Random Forest (baseline)
        3. 使用 Albumentations 在线增强生成增强数据集
        4. 训练增强数据的 Random Forest
        5. 对比两者性能
    """
    print("\n" + "="*70)
    print("第一阶段: 数据增强对比实验 (Original vs Augmented)")
    print("="*70)

    # 1. 加载原始数据
    print("\n[1/4] Loading original MNIST data...")
    X_train_raw, y_train, X_val, y_val = load_mnist_data(
        str(PROJECT_ROOT / CONFIG['data']['original_train']),
        str(PROJECT_ROOT / CONFIG['data']['original_val']),
        normalize=True
    )

    # 2. 训练原始模型 (baseline)
    print("\n[2/4] Training baseline model on ORIGINAL data...")
    model_original = RandomForestClassifierModel(
        n_estimators=CONFIG['model']['n_estimators'],
        random_state=CONFIG['model']['random_state']
    )
    model_original.train(X_train_raw, y_train)
    results_original = model_original.evaluate(X_val, y_val)
    print_evaluation_results(results_original)
    save_results_json(results_original, 'phase1_original_baseline')

    # 保存原始模型
    model_original.save(str(PROJECT_ROOT / CONFIG['output']['models_dir'] / 'model_original.pkl'))

    # 3. 数据增强
    print("\n[3/4] Generating augmented dataset with Albumentations...")
    aug_factor = CONFIG['augmentation']['augment_factor']
    X_train_aug, y_train_aug = generate_augmented_dataset(
        X_train_raw, y_train,
        factor=aug_factor,
        random_state=CONFIG['model']['random_state']
    )
    print(f"Augmented training set: {len(X_train_aug)} samples (original: {len(X_train_raw)}, "
          f"augmented added: {len(X_train_aug) - len(X_train_raw)})")

    # 可视化增强效果
    augmenter = OnlineAugmenter()
    X_sample = X_train_raw[:5]
    X_aug_sample = augmenter.augment_batch(X_sample)
    plot_augmentation_samples(
        X_sample, X_aug_sample, n_samples=5,
        save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir'] / 'augmentation_samples.png')
    )

    # 4. 训练增强模型
    print("\n[4/4] Training model on AUGMENTED data...")
    model_augmented = RandomForestClassifierModel(
        n_estimators=CONFIG['model']['n_estimators'],
        random_state=CONFIG['model']['random_state']
    )
    model_augmented.train(X_train_aug, y_train_aug)
    results_augmented = model_augmented.evaluate(X_val, y_val)
    print_evaluation_results(results_augmented)
    save_results_json(results_augmented, 'phase1_augmented')

    # 保存增强模型 (用于阶段二)
    model_augmented.save(str(PROJECT_ROOT / CONFIG['output']['models_dir'] / 'model_augmented.pkl'))

    # 5. 对比总结
    print("\n" + "-"*50)
    print("阶段一对比总结:")
    print(f"  Original  - Accuracy: {results_original['accuracy_pct']:.2f}%")
    print(f"  Augmented - Accuracy: {results_augmented['accuracy_pct']:.2f}%")
    improvement = results_augmented['accuracy_pct'] - results_original['accuracy_pct']
    print(f"  Improvement: {improvement:+.2f}%")
    print("-"*50)

    return model_augmented, X_train_aug, y_train_aug, X_val, y_val, results_augmented


# ============ 第二阶段: SHAP 归因分析 ============

def phase2_shap_analysis(model, X_train, X_val, y_val):
    """
    阶段二: SHAP TreeExplainer 像素级归因分析

    流程:
        1. 使用 TreeExplainer 对增强模型进行 SHAP 计算
        2. 获取每个数字的关键判别像素
        3. 对比易混淆类别 (3/5/8/9) 的归因差异
        4. 可视化归因结果
    """
    print("\n" + "="*70)
    print("第二阶段: SHAP TreeExplainer 像素级归因分析")
    print("="*70)

    # 1. 初始化 SHAP 分析器
    print("\n[1/4] Initializing SHAP TreeExplainer...")
    analyzer = SHAPAnalyzer(
        model.model,
        background_size=CONFIG['shap']['background_size']
    )
    analyzer.fit(X_train)

    # 2. 计算 SHAP 值 (使用验证集子集以减少计算量)
    print("\n[2/4] Computing SHAP values on validation subset...")
    n_explain = min(CONFIG['shap'].get('n_explain', 200), len(X_val))
    rng = np.random.RandomState(42)
    val_idx = rng.choice(len(X_val), n_explain, replace=False)
    X_val_subset = X_val[val_idx]
    y_val_subset = y_val[val_idx]

    shap_values, expected_value = analyzer.explain(X_val_subset)
    # shap_values is 3D array (n_samples, n_features, n_classes) in SHAP 0.52+
    print(f"SHAP values computed: {shap_values.shape[2]} classes x {shap_values.shape[0]} samples x {shap_values.shape[1]} features")

    # 3. 分析每个类别的重要像素
    print("\n[3/4] Identifying top discriminative pixels per class...")
    top_k = CONFIG['shap']['top_k_pixels']
    class_top_pixels = {}
    for digit in range(10):
        top_idx, top_vals = analyzer.get_top_pixels(shap_values, digit, top_k=top_k)
        class_top_pixels[digit] = {
            'indices': top_idx.tolist(),
            'values': top_vals.tolist()
        }
        print(f"  Digit {digit}: top pixel index={top_idx[0]}, SHAP value={top_vals[0]:.6f}")

    # 全局重要像素
    global_top_pixels = analyzer.get_global_top_pixels(shap_values, top_k=top_k)
    print(f"\n  Global top {top_k} pixels: {global_top_pixels[:10]}...")

    # 4. 分析易混淆类别对 (3, 5, 8, 9)
    print("\n[4/4] Analyzing confusing pairs (3/5/8/9)...")
    confusing_pairs = [(3, 5), (3, 8), (3, 9), (5, 8), (5, 9), (8, 9)]

    for cls_a, cls_b in confusing_pairs:
        diff_pixels, diff_scores = analyze_confusing_pairs(
            shap_values, cls_a, cls_b, pixel_threshold=None  # 自动使用百分位阈值
        )
        print(f"  Pair ({cls_a},{cls_b}): {len(diff_pixels)} discriminative pixels differ")

        # 保存对比图
        plot_confusing_pairs_analysis(
            shap_values, cls_a, cls_b,
            save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir']
                          / f'shap_confusing_{cls_a}_vs_{cls_b}.png')
        )

    # 保存 SHAP 总览图
    plot_shap_summary(
        shap_values, X_val_subset,
        save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir'] / 'shap_summary.png')
    )

    # 保存每类 Top-K 像素的可视化
    for digit in range(10):
        from src.visualization.plot_utils import save_shap_heatmap
        # 取该类第一个正确分类样本
        class_mask = y_val_subset == digit
        if class_mask.sum() > 0:
            idx_first = np.where(class_mask)[0][0]
            save_shap_heatmap(
                shap_values, digit, X_val_subset[idx_first],
                save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir']
                              / f'shap_heatmap_digit_{digit}.png'),
                title=f'Digit {digit} SHAP Attribution'
            )
        else:
            # 取第一个样本（不论预测类别）
            save_shap_heatmap(
                shap_values, digit, X_val_subset[0],
                save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir']
                              / f'shap_heatmap_digit_{digit}.png'),
                title=f'Digit {digit} SHAP Attribution (sample 0)'
            )

    # 保存 SHAP 分析结果
    shap_results = {
        'global_top_pixels': global_top_pixels.tolist(),
        'class_top_pixels': class_top_pixels,
        'confusing_pairs': [
            {'class_a': a, 'class_b': b}
            for a, b in confusing_pairs
        ],
        'n_explained_samples': n_explain,
    }
    save_results_json(shap_results, 'phase2_shap_analysis')

    return shap_values, global_top_pixels, X_val_subset, y_val_subset


# ============ 第三阶段: 层级特征优化对比 ============

def phase3_feature_comparison(X_train, y_train, X_val, y_val, shap_values, global_top_pixels):
    """
    阶段三: 三种特征集对比实验

    特征集:
        A: 原始 784 像素
        B: SHAP 筛选像素 + 邻域均值
        C: HOG + 区域密度 + SHAP 加权特征
    """
    print("\n" + "="*70)
    print("第三阶段: 层级特征优化对比实验")
    print("="*70)

    results_dict = {}

    # ---- 特征集 A: 原始像素 ----
    print("\n[1/6] Building Feature Set A: Original 784 pixels...")
    X_train_a = build_feature_set_a(X_train)
    X_val_a = build_feature_set_a(X_val)
    print(f"  Feature shape: {X_train_a.shape}")

    model_a = RandomForestClassifierModel(
        n_estimators=CONFIG['model']['n_estimators'],
        random_state=CONFIG['model']['random_state']
    )
    model_a.train(X_train_a, y_train)
    results_a = model_a.evaluate(X_val_a, y_val)
    print_evaluation_results(results_a)
    save_results_json(results_a, 'phase3_feature_set_A_raw')
    results_dict['Feature A: Raw Pixels (784)'] = results_a

    # ---- 特征集 B: SHAP 筛选像素 + 邻域均值 ----
    print("\n[2/6] Building Feature Set B: SHAP-selected pixels + neighborhood mean...")
    top_pixels = global_top_pixels[:CONFIG['shap']['top_k_pixels']]
    X_train_b = build_feature_set_b(
        X_train, top_pixels,
        neighborhood_radius=CONFIG['feature_engineering']['neighborhood_radius']
    )
    X_val_b = build_feature_set_b(
        X_val, top_pixels,
        neighborhood_radius=CONFIG['feature_engineering']['neighborhood_radius']
    )
    print(f"  Feature shape: {X_train_b.shape}")

    model_b = RandomForestClassifierModel(
        n_estimators=CONFIG['model']['n_estimators'],
        random_state=CONFIG['model']['random_state']
    )
    model_b.train(X_train_b, y_train)
    results_b = model_b.evaluate(X_val_b, y_val)
    print_evaluation_results(results_b)
    save_results_json(results_b, 'phase3_feature_set_B_shap_neighborhood')
    results_dict['Feature B: SHAP+Neighborhood'] = results_b

    # ---- 特征集 C: HOG + 区域密度 + SHAP 加权 ----
    print("\n[3/6] Building Feature Set C: HOG + Region Density + SHAP...")

    # HOG 特征
    hog_features_train = extract_hog_features(
        X_train,
        pixels_per_cell=CONFIG['feature_engineering']['hog_pixels_per_cell'],
        cells_per_block=CONFIG['feature_engineering']['hog_cells_per_block']
    )
    hog_features_val = extract_hog_features(
        X_val,
        pixels_per_cell=CONFIG['feature_engineering']['hog_pixels_per_cell'],
        cells_per_block=CONFIG['feature_engineering']['hog_cells_per_block']
    )
    print(f"  HOG features: {hog_features_train.shape[1]} dims")

    # 区域密度特征
    rd_train = extract_region_density_features(
        X_train, grid_size=CONFIG['feature_engineering']['region_density_grid']
    )
    rd_val = extract_region_density_features(
        X_val, grid_size=CONFIG['feature_engineering']['region_density_grid']
    )
    print(f"  Region density features: {rd_train.shape[1]} dims")

    # SHAP 加权特征
    shap_weighted_train, selected_pixels_c = build_shap_weighted_features(
        X_train, shap_values,
        class_indices=[3, 5, 8, 9],  # 重点关注易混淆类别
        top_k_per_class=CONFIG['feature_engineering']['shap_top_k_per_class']
    )
    shap_weighted_val, _ = build_shap_weighted_features(
        X_val, shap_values,
        class_indices=[3, 5, 8, 9],
        top_k_per_class=CONFIG['feature_engineering']['shap_top_k_per_class']
    )
    print(f"  SHAP weighted features: {shap_weighted_train.shape[1]} dims")

    # 拼接
    X_train_c, dim_info = build_feature_set_c(
        X_train,
        hog_features=hog_features_train,
        region_density=rd_train,
        shap_weighted_features=shap_weighted_train
    )
    X_val_c, _ = build_feature_set_c(
        X_val,
        hog_features=hog_features_val,
        region_density=rd_val,
        shap_weighted_features=shap_weighted_val
    )
    print(f"  Combined feature shape: {X_train_c.shape}")
    print(f"  Dimension breakdown: {dim_info}")

    model_c = RandomForestClassifierModel(
        n_estimators=CONFIG['model']['n_estimators'],
        random_state=CONFIG['model']['random_state']
    )
    model_c.train(X_train_c, y_train)
    results_c = model_c.evaluate(X_val_c, y_val)
    print_evaluation_results(results_c)
    save_results_json(results_c, 'phase3_feature_set_C_hog_region_shap')
    results_dict['Feature C: HOG+Region+SHAP'] = results_c

    # ---- 对比总览 ----
    print("\n" + "="*70)
    print("阶段三对比总结:")
    print("="*70)
    for name, res in results_dict.items():
        print(f"  {name:45s} - Accuracy: {res['accuracy_pct']:.4f}%")

    # 绘制对比图
    plot_feature_comparison(
        results_dict, metric='accuracy_pct',
        save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir'] / 'feature_comparison.png')
    )

    # 保存汇总结果
    summary = {
        name: {
            'accuracy_pct': res['accuracy_pct'],
            'accuracy': res['accuracy'],
        }
        for name, res in results_dict.items()
    }
    save_results_json(summary, 'phase3_summary_comparison')

    return results_dict


# ============ 主流程 ============

def main():
    """三阶段主流程"""
    print("="*70)
    print("  MNIST Digit Recognizer - 三阶段优化流水线")
    print("  基于数据增强 + SHAP 归因分析 + 层级特征优化")
    print("="*70)

    ensure_dirs()

    overall_start = time.time()

    # ---- 第一阶段: 数据增强对比 ----
    phase1_start = time.time()
    model_aug, X_train_aug, y_train_aug, X_val, y_val, results_aug = \
        phase1_data_augmentation_comparison()
    phase1_time = time.time() - phase1_start
    print(f"\n第一阶段耗时: {phase1_time:.1f}s")

    # ---- 第二阶段: SHAP 归因分析 ----
    phase2_start = time.time()
    shap_values, global_top_pixels, X_val_subset, y_val_subset = \
        phase2_shap_analysis(model_aug, X_train_aug, X_val, y_val)
    phase2_time = time.time() - phase2_start
    print(f"\n第二阶段耗时: {phase2_time:.1f}s")

    # ---- 第三阶段: 层级特征优化 ----
    phase3_start = time.time()
    final_results = phase3_feature_comparison(
        X_train_aug, y_train_aug, X_val, y_val,
        shap_values, global_top_pixels
    )
    phase3_time = time.time() - phase3_start
    print(f"\n第三阶段耗时: {phase3_time:.1f}s")

    total_time = time.time() - overall_start

    # ---- 最终总结 ----
    print("\n" + "="*70)
    print("  三阶段优化流水线完成!")
    print("="*70)
    print(f"  总耗时: {total_time:.1f}s")
    print(f"  第一阶段 (数据增强对比): {phase1_time:.1f}s")
    print(f"  第二阶段 (SHAP 归因分析): {phase2_time:.1f}s")
    print(f"  第三阶段 (特征优化对比): {phase3_time:.1f}s")
    print(f"\n  最终验证准确率:")
    print(f"    Feature A (原始像素):       {final_results['Feature A: Raw Pixels (784)']['accuracy_pct']:.4f}%")
    print(f"    Feature B (SHAP+邻域均值):   {final_results['Feature B: SHAP+Neighborhood']['accuracy_pct']:.4f}%")
    print(f"    Feature C (HOG+区域+SHAP):   {final_results['Feature C: HOG+Region+SHAP']['accuracy_pct']:.4f}%")
    print(f"\n  Baseline 准确率: 96.36%")
    print(f"  最佳准确率: {max(r['accuracy_pct'] for r in final_results.values()):.4f}%")
    print("="*70)


if __name__ == "__main__":
    main()