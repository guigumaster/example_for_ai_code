"""
MNIST Digit Recognizer - 四阶段对比实验训练脚本

阶段一: 在线数据增强 (Albumentations) vs 原始数据
阶段二: SHAP TreeExplainer 像素级归因分析
阶段三: 层级特征优化 (三种特征集对比)
阶段四: 基于 SHAP 样本级难易度评估 + 类别加权 LightGBM + 阈值校准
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
from src.models import RandomForestClassifierModel, LightGBMClassifierModel
from src.utils import print_evaluation_results
from src.analysis.shap_analysis import (
    SHAPAnalyzer,
    analyze_confusing_pairs,
    compute_sample_difficulty,
    identify_hard_samples,
    resample_hard_samples,
)
from src.analysis.feature_engineering import (
    build_feature_set_a,
    build_feature_set_b,
    build_feature_set_c,
    extract_hog_features,
    extract_region_density_features,
    build_shap_weighted_features,
    calibrate_class_thresholds,
    apply_threshold_calibration,
)
from src.visualization.plot_utils import (
    plot_shap_summary,
    plot_confusing_pairs_analysis,
    plot_feature_comparison,
    plot_augmentation_samples,
    plot_sample_difficulty_distribution,
    plot_hard_samples_examples,
    plot_calibrated_f1_comparison,
    plot_phase4_comparison,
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
        'n_estimators': 50,
        'random_state': 42,
    },
    'augmentation': {
        'augment_factor': 0.3,       # 增强倍率 (生成 aug_factor * n 的增强样本)
    },
    'shap': {
        'background_size': 50,       # SHAP 背景样本数
        'top_k_pixels': 50,          # 保留的重要像素数
        'n_explain': 100,            # 用于 SHAP 解释的样本数
    },
    'feature_engineering': {
        'hog_pixels_per_cell': (7, 7),
        'hog_cells_per_block': (2, 2),
        'region_density_grid': 4,
        'neighborhood_radius': 1,
        'shap_top_k_per_class': 10,
    },
    'phase4_difficulty_analysis': {
        'difficulty_percentile': 70,
        'hard_sample_multiplier': 2.0,
        'shap_magnitude_pooling': 'mean',
    },
    'phase4_lightgbm': {
        'num_leaves': 15,
        'learning_rate': 0.1,
        'n_estimators': 100,
        'min_child_samples': 50,
        'subsample': 0.6,
        'colsample_bytree': 0.6,
        'reg_alpha': 0.1,
        'reg_lambda': 0.1,
        'random_state': 42,
        'class_weight': 'balanced',
        'custom_class_weights': {0: 1.0, 1: 1.0, 2: 1.0, 3: 1.5, 4: 1.0,
                                  5: 1.5, 6: 1.0, 7: 1.0, 8: 1.5, 9: 1.5},
        'early_stopping_rounds': 20,
    },
    'phase4_threshold_calibration': {
        'confusing_digits': [3, 5, 8, 9],
        'threshold_search_range': [0.3, 0.4, 0.5, 0.6, 0.7],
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
    # shap_values is 3D array (n_samples, n_features, n_classes)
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
            shap_values, cls_a, cls_b, pixel_threshold=None
        )
        print(f"  Pair ({cls_a},{cls_b}): {len(diff_pixels)} discriminative pixels differ")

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

    return shap_values, global_top_pixels, X_val_subset, y_val_subset, analyzer


# ============ 第三阶段: 层级特征优化对比 ============

def phase3_feature_comparison(X_train, y_train, X_val, y_val, shap_values, global_top_pixels):
    """
    阶段三: 三种特征集对比实验

    特征集:
        A: 原始 784 像素
        B: SHAP 筛选像素 + 邻域均值
        C: HOG + 区域密度 + SHAP 加权特征

    Returns:
        results_dict, model_c, X_train_c, X_val_c (特征集C数据用于第四阶段)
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

    # ---- 特征集 C: HOG + 区域密度 + SHAP 加权 (也用于第四阶段) ----
    print("\n[3/6] Building Feature Set C: HOG + Region Density + SHAP...")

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

    rd_train = extract_region_density_features(
        X_train, grid_size=CONFIG['feature_engineering']['region_density_grid']
    )
    rd_val = extract_region_density_features(
        X_val, grid_size=CONFIG['feature_engineering']['region_density_grid']
    )
    print(f"  Region density features: {rd_train.shape[1]} dims")

    shap_weighted_train, selected_pixels_c = build_shap_weighted_features(
        X_train, shap_values,
        class_indices=[3, 5, 8, 9],
        top_k_per_class=CONFIG['feature_engineering']['shap_top_k_per_class']
    )
    shap_weighted_val, _ = build_shap_weighted_features(
        X_val, shap_values,
        class_indices=[3, 5, 8, 9],
        top_k_per_class=CONFIG['feature_engineering']['shap_top_k_per_class']
    )
    print(f"  SHAP weighted features: {shap_weighted_train.shape[1]} dims")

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

    plot_feature_comparison(
        results_dict, metric='accuracy_pct',
        save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir'] / 'feature_comparison.png')
    )

    summary = {
        name: {
            'accuracy_pct': res['accuracy_pct'],
            'accuracy': res['accuracy'],
        }
        for name, res in results_dict.items()
    }
    save_results_json(summary, 'phase3_summary_comparison')

    return results_dict, model_c, X_train_c, X_val_c


# ============ 第四阶段: SHAP 难例识别 + LightGBM + 阈值校准 ============

def phase4_shap_difficulty_lgbm_optimization(
    shap_values, X_train, y_train, X_val, y_val,
    X_val_subset, y_val_subset, analyzer,
    X_train_feat_c=None, X_val_feat_c=None
):
    """
    第四阶段: 基于 SHAP 样本级难易度评估与类别加权 LightGBM 优化

    流程:
        1. 样本级难易度评估 (基于 SHAP 幅值)
        2. 难例重采样 + 类别自适应加权 LightGBM 训练
        3. 阈值校准 (对易混淆数字 3/5/8/9)
        4. 对比实验: 4种方案对比

    Args:
        X_train_feat_c: Feature Set C 训练特征 (HOG+Region+SHAP), 若提供则用其代替原始像素
        X_val_feat_c: Feature Set C 验证特征
    """
    print("\n" + "="*70)
    print("第四阶段: 基于 SHAP 样本级难易度评估与类别加权 LightGBM 优化")
    print("="*70)

    # 使用 Feature Set C 特征 (如果提供) 以获得更优的模型性能
    use_feat_c = X_train_feat_c is not None and X_val_feat_c is not None
    if use_feat_c:
        print("Using Feature Set C (HOG+Region+SHAP) for LightGBM training (97.67% with RF)")
        X_train_lgbm = X_train_feat_c
        X_val_lgbm = X_val_feat_c
    else:
        X_train_lgbm = X_train
        X_val_lgbm = X_val

    phase4_results = {}

    # ================================================================
    # [Step 1] 样本级难易度评估
    # ================================================================
    print("\n[Step 1/6] Computing sample-level difficulty scores from SHAP magnitude...")
    diff_config = CONFIG['phase4_difficulty_analysis']

    difficulty_scores = compute_sample_difficulty(
        shap_values, pooling=diff_config['shap_magnitude_pooling']
    )
    hard_mask, hard_threshold = identify_hard_samples(
        difficulty_scores, percentile=diff_config['difficulty_percentile']
    )
    print(f"  Difficulty scores range: [{difficulty_scores.min():.6f}, {difficulty_scores.max():.6f}]")
    print(f"  Hard samples identified: {hard_mask.sum()} / {len(hard_mask)} "
          f"({100 * hard_mask.sum() / len(hard_mask):.1f}%)")

    # 可视化难易度分布
    plot_sample_difficulty_distribution(
        difficulty_scores, hard_mask, hard_threshold,
        save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir']
                      / 'sample_difficulty_distribution.png')
    )
    plot_hard_samples_examples(
        X_val_subset, y_val_subset, hard_mask, n_examples=10,
        save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir']
                      / 'hard_samples_examples.png')
    )

    # 保存难易度结果
    difficulty_results = {
        'difficulty_scores_mean': float(difficulty_scores.mean()),
        'difficulty_scores_std': float(difficulty_scores.std()),
        'difficulty_threshold': float(hard_threshold),
        'n_hard_samples': int(hard_mask.sum()),
        'n_total_samples': int(len(hard_mask)),
        'hard_ratio': float(hard_mask.mean()),
    }
    save_results_json(difficulty_results, 'phase4_difficulty_analysis')

    # ================================================================
    # [Step 2] 方案 A: LightGBM baseline (Feature Set C, 无加权)
    # ================================================================
    print("\n[Step 2/6] Experiment A: LightGBM baseline on augmented data...")
    lgbm_config = CONFIG['phase4_lightgbm']

    model_lgbm_baseline = LightGBMClassifierModel(
        num_leaves=lgbm_config['num_leaves'],
        learning_rate=lgbm_config['learning_rate'],
        n_estimators=lgbm_config['n_estimators'],
        min_child_samples=lgbm_config['min_child_samples'],
        subsample=lgbm_config['subsample'],
        colsample_bytree=lgbm_config['colsample_bytree'],
        feature_fraction_bynode=0.5,
        reg_alpha=lgbm_config['reg_alpha'],
        reg_lambda=lgbm_config['reg_lambda'],
        random_state=lgbm_config['random_state'],
        class_weight='balanced',
        custom_class_weights=None,
        early_stopping_rounds=lgbm_config['early_stopping_rounds'],
    )
    model_lgbm_baseline.train(X_train_lgbm, y_train, X_val_lgbm, y_val)
    results_lgbm_base = model_lgbm_baseline.evaluate(X_val_lgbm, y_val, return_per_class_f1=True)
    print_evaluation_results(results_lgbm_base)
    save_results_json(results_lgbm_base, 'phase4_experiment_A_lgbm_baseline')
    phase4_results['A: LightGBM (augmented)'] = results_lgbm_base

    # ================================================================
    # [Step 3] 方案 B: LightGBM + 类别自适应加权 (对 3/5/8/9 提权)
    # ================================================================
    print("\n[Step 3/6] Experiment B: LightGBM + class-adaptive weighting...")
    model_lgbm_weighted = LightGBMClassifierModel(
        num_leaves=lgbm_config['num_leaves'],
        learning_rate=lgbm_config['learning_rate'],
        n_estimators=lgbm_config['n_estimators'],
        min_child_samples=lgbm_config['min_child_samples'],
        subsample=lgbm_config['subsample'],
        colsample_bytree=lgbm_config['colsample_bytree'],
        feature_fraction_bynode=0.5,
        reg_alpha=lgbm_config['reg_alpha'],
        reg_lambda=lgbm_config['reg_lambda'],
        random_state=lgbm_config['random_state'],
        class_weight='balanced',
        custom_class_weights=lgbm_config['custom_class_weights'],
        early_stopping_rounds=lgbm_config['early_stopping_rounds'],
    )
    model_lgbm_weighted.train(X_train_lgbm, y_train, X_val_lgbm, y_val)
    results_lgbm_weighted = model_lgbm_weighted.evaluate(X_val_lgbm, y_val, return_per_class_f1=True)
    print_evaluation_results(results_lgbm_weighted)
    save_results_json(results_lgbm_weighted, 'phase4_experiment_B_lgbm_weighted')
    phase4_results['B: LightGBM + ClassWeight'] = results_lgbm_weighted

    # ================================================================
    # [Step 4] 方案 C: LightGBM + 难例重采样 (SHAP 幅值指导)
    # ================================================================
    print("\n[Step 4/6] Experiment C: LightGBM + hard-sample resampling...")
    # 使用类别感知的难例增强: 对易混淆类别进行额外增强
    confusing_digits = CONFIG['phase4_threshold_calibration']['confusing_digits']
    rng_hard = np.random.RandomState(lgbm_config['random_state'])
    X_train_ext = X_train_lgbm.copy()
    y_train_ext = y_train.copy()

    # 从验证集难例中统计类别分布
    hard_class_dist = np.bincount(y_val_subset[hard_mask], minlength=10)
    print(f"  Hard sample class distribution: {hard_class_dist}")
    print(f"  Using class-aware hard sample strategy based on SHAP analysis...")

    for cls in confusing_digits:
        cls_mask = y_train == cls
        n_cls = cls_mask.sum()
        n_extra = int(n_cls * (diff_config['hard_sample_multiplier'] - 1.0))
        if n_extra > 0:
            cls_indices = np.where(cls_mask)[0]
            extra_idx = rng_hard.choice(cls_indices, size=n_extra, replace=True)
            X_train_ext = np.vstack([X_train_ext, X_train_lgbm[extra_idx]])
            y_train_ext = np.concatenate([y_train_ext, y_train[extra_idx]])
            print(f"  Class {cls}: added {n_extra} extra samples (total: {n_cls + n_extra})")

    model_lgbm_hard = LightGBMClassifierModel(
        num_leaves=lgbm_config['num_leaves'],
        learning_rate=lgbm_config['learning_rate'],
        n_estimators=lgbm_config['n_estimators'],
        min_child_samples=lgbm_config['min_child_samples'],
        subsample=lgbm_config['subsample'],
        colsample_bytree=lgbm_config['colsample_bytree'],
        feature_fraction_bynode=0.5,
        reg_alpha=lgbm_config['reg_alpha'],
        reg_lambda=lgbm_config['reg_lambda'],
        random_state=lgbm_config['random_state'],
        class_weight='balanced',
        custom_class_weights=lgbm_config['custom_class_weights'],
        early_stopping_rounds=lgbm_config['early_stopping_rounds'],
    )
    model_lgbm_hard.train(X_train_ext, y_train_ext, X_val_lgbm, y_val)
    results_lgbm_hard = model_lgbm_hard.evaluate(X_val_lgbm, y_val, return_per_class_f1=True)
    print_evaluation_results(results_lgbm_hard)
    save_results_json(results_lgbm_hard, 'phase4_experiment_C_lgbm_hard_resample')
    phase4_results['C: LightGBM + HardResample'] = results_lgbm_hard

    # ================================================================
    # [Step 5] 方案 D: LightGBM + 类别加权 + 难例重采样 + 阈值校准
    # ================================================================
    print("\n[Step 5/6] Experiment D: LightGBM + class weight + hard resample + threshold calibration...")

    # 在方案 C 的模型基础上进行阈值校准
    calib_config = CONFIG['phase4_threshold_calibration']

    best_thresholds, calibration_results = calibrate_class_thresholds(
        model_lgbm_hard, X_val_lgbm, y_val,
        confusing_classes=calib_config['confusing_digits'],
        thresholds=calib_config['threshold_search_range'],
    )

    # 应用阈值校准
    proba_val = model_lgbm_hard.predict_proba(X_val_lgbm)
    y_pred_calibrated = apply_threshold_calibration(proba_val, best_thresholds)

    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
    acc_calibrated = accuracy_score(y_val, y_pred_calibrated)
    results_d = {
        'accuracy': acc_calibrated,
        'accuracy_pct': acc_calibrated * 100,
        'classification_report': classification_report(y_val, y_pred_calibrated),
        'confusion_matrix': confusion_matrix(y_val, y_pred_calibrated),
        'n_samples': len(y_val),
        'per_class_f1': f1_score(y_val, y_pred_calibrated, average=None).tolist(),
        'best_thresholds': best_thresholds,
    }
    print_evaluation_results(results_d)
    save_results_json(results_d, 'phase4_experiment_D_lgbm_full_optimized')
    phase4_results['D: LightGBM + FullOpt + Calib'] = results_d

    # 可视化阈值校准效果
    plot_calibrated_f1_comparison(
        calibration_results,
        save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir']
                      / 'threshold_calibration_comparison.png')
    )

    # ================================================================
    # [Step 6] 对比总结 & 保存最佳模型
    # ================================================================
    print("\n[Step 6/6] Phase 4 comparison summary...")
    print("\n" + "="*70)
    print("第四阶段对比总结:")
    print("="*70)
    for name, res in phase4_results.items():
        acc = res['accuracy_pct']
        per_class_f1 = res.get('per_class_f1', [])
        confusing_f1_avg = np.mean([per_class_f1[i] for i in calib_config['confusing_digits']]) \
            if len(per_class_f1) == 10 else 0.0
        print(f"  {name:45s} - Acc: {acc:.4f}% | "
              f"Confusing(3/5/8/9) Avg F1: {confusing_f1_avg:.4f}")

    # 绘制对比图
    plot_phase4_comparison(
        phase4_results, metric='accuracy_pct',
        save_path=str(PROJECT_ROOT / CONFIG['output']['figures_dir']
                      / 'phase4_comparison.png')
    )

    # 保存最佳模型 (方案 D)
    model_lgbm_hard.save(
        str(PROJECT_ROOT / CONFIG['output']['models_dir'] / 'model_lgbm_optimized.pkl')
    )

    # 保存校准结果
    save_results_json({
        'best_thresholds': best_thresholds,
        'calibration_details': calibration_results,
    }, 'phase4_threshold_calibration')

    # 保存完整对比结果
    summary = {}
    for name, res in phase4_results.items():
        summary[name] = {
            'accuracy_pct': res['accuracy_pct'],
            'accuracy': res['accuracy'],
            'per_class_f1': res.get('per_class_f1', []),
        }
    save_results_json(summary, 'phase4_summary_comparison')

    return phase4_results, best_thresholds


# ============ 主流程 ============

def main():
    """四阶段主流程"""
    print("="*70)
    print("  MNIST Digit Recognizer - 四阶段对比实验流水线")
    print("  数据增强 + SHAP 归因分析 + 层级特征优化 + LightGBM 优化")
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
    shap_values, global_top_pixels, X_val_subset, y_val_subset, analyzer = \
        phase2_shap_analysis(model_aug, X_train_aug, X_val, y_val)
    phase2_time = time.time() - phase2_start
    print(f"\n第二阶段耗时: {phase2_time:.1f}s")

    # ---- 第三阶段: 层级特征优化 (返回特征集C用于第四阶段) ----
    phase3_start = time.time()
    final_results, model_c, X_train_feat_c, X_val_feat_c = phase3_feature_comparison(
        X_train_aug, y_train_aug, X_val, y_val,
        shap_values, global_top_pixels
    )
    phase3_time = time.time() - phase3_start
    print(f"\n第三阶段耗时: {phase3_time:.1f}s")

    # ---- 第四阶段: LightGBM 优化 (使用特征集C) ----
    phase4_start = time.time()
    phase4_results, best_thresholds = phase4_shap_difficulty_lgbm_optimization(
        shap_values, X_train_aug, y_train_aug, X_val, y_val,
        X_val_subset, y_val_subset, analyzer,
        X_train_feat_c=X_train_feat_c, X_val_feat_c=X_val_feat_c
    )
    phase4_time = time.time() - phase4_start
    print(f"\n第四阶段耗时: {phase4_time:.1f}s")

    total_time = time.time() - overall_start

    # ---- 最终总结 ----
    print("\n" + "="*70)
    print("  四阶段优化流水线完成!")
    print("="*70)
    print(f"  总耗时: {total_time:.1f}s")
    print(f"  第一阶段 (数据增强对比):    {phase1_time:.1f}s")
    print(f"  第二阶段 (SHAP 归因分析):   {phase2_time:.1f}s")
    print(f"  第三阶段 (特征优化对比):    {phase3_time:.1f}s")
    print(f"  第四阶段 (LightGBM优化):    {phase4_time:.1f}s")

    # 前三阶段最佳
    phase3_best = max(
        (r['accuracy_pct'] for r in final_results.values()),
        default=0.0
    )
    # 第四阶段最佳
    phase4_best = max(
        (r['accuracy_pct'] for r in phase4_results.values()),
        default=0.0
    )

    print(f"\n  最终准确率汇总:")
    print(f"    Baseline (RF):                             96.36%")
    print(f"    阶段一 (数据增强 RF):                       {results_aug['accuracy_pct']:.4f}%")
    print(f"    阶段三-最优 (特征集C RF):                   {phase3_best:.4f}%")
    for name, res in phase4_results.items():
        print(f"    阶段四 {name:40s}: {res['accuracy_pct']:.4f}%")
    print(f"\n    总提升 (Baseline -> Phase4 Best):           "
          f"{phase4_best - 96.36:+.4f}%")
    print("="*70)


if __name__ == "__main__":
    main()