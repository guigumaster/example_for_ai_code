"""
MNIST Digit Recognizer - 对比实验与模型优化
===========================================
方案: HOG + PCA + XGBoost + SHAP

改进要点:
  1. HOG 提取局部梯度特征 (捕捉笔画方向、轮廓结构)
  2. PCA 对原始像素降维去噪 (保留 95%+ 方差)
  3. 融合 HOG + PCA 特征增强表示
  4. XGBoost 替代 Random Forest (早停 + 交叉验证)
  5. 原始数据 vs 增强数据 对比实验
  6. SHAP 全局/局部归因分析
"""

import sys
import os
import time
import warnings
from pathlib import Path

import numpy as np

# 项目根目录
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.data import load_mnist_data, load_mnist_data_with_augmentation
from src.models import (
    RandomForestClassifierModel,
    HOGPCAXGBoostModel,
    ImprovedRandomForestModel,
)
from src.utils import print_evaluation_results
from src.models.hog_pca_xgb import extract_hog_features


def load_config(config_path=None):
    """加载配置"""
    if config_path is None:
        config_path = PROJECT_ROOT / "configs" / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def train_baseline_rf(X_train, y_train, X_val, y_val, n_estimators=100, label="Baseline"):
    """训练原始 Random Forest Baseline"""
    print(f"\n{'#'*60}")
    print(f"# {label}: Random Forest (n_estimators={n_estimators})")
    print(f"{'#'*60}")

    model = RandomForestClassifierModel(n_estimators=n_estimators, random_state=42)
    model.train(X_train, y_train)
    results = model.evaluate(X_val, y_val)
    results['model_name'] = f"{label} - RF Baseline"
    print_evaluation_results(results)
    return model, results


def train_improved_xgb(X_train, y_train, X_val, y_val, config, label="Improved"):
    """训练改进版 HOG+PCA+XGBoost"""
    print(f"\n{'#'*60}")
    print(f"# {label}: HOG + PCA + XGBoost")
    print(f"{'#'*60}")

    model_cfg = config['model']['hog_pca_xgb']

    model = HOGPCAXGBoostModel(
        hog_orientations=model_cfg['hog_orientations'],
        hog_pixels_per_cell=tuple(model_cfg['hog_pixels_per_cell']),
        hog_cells_per_block=tuple(model_cfg['hog_cells_per_block']),
        pca_n_components=model_cfg['pca_n_components'],
        xgb_params={
            'objective': 'multi:softprob',
            'num_class': 10,
            'max_depth': model_cfg['xgb_max_depth'],
            'learning_rate': model_cfg['xgb_learning_rate'],
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 1,
            'gamma': 0.1,
            'reg_lambda': 1.0,
            'reg_alpha': 0.0,
            'eval_metric': 'mlogloss',
            'seed': config['experiment']['random_state'],
        },
        use_early_stopping=True,
        early_stopping_rounds=model_cfg['early_stopping_rounds'],
        cv_folds=model_cfg['cv_folds'],
        random_state=config['experiment']['random_state'],
    )
    model.train(X_train, y_train, X_val, y_val)
    results = model.evaluate(X_val, y_val)
    results['model_name'] = f"{label} - HOG+PCA+XGBoost"
    print_evaluation_results(results)
    return model, results


def train_rf_enhanced(X_train, y_train, X_val, y_val, config, label="Enhanced"):
    """训练增强版 RF + HOG + PCA (对比用)"""
    print(f"\n{'#'*60}")
    print(f"# {label}: RF + HOG + PCA")
    print(f"{'#'*60}")

    model_cfg = config['model']['rf_enhanced']
    model = ImprovedRandomForestModel(
        n_estimators=model_cfg['n_estimators'],
        pca_n_components=model_cfg['pca_n_components'],
        random_state=config['experiment']['random_state'],
    )
    model.train(X_train, y_train)
    results = model.evaluate(X_val, y_val)
    results['model_name'] = f"{label} - RF+HOG+PCA"
    print_evaluation_results(results)
    return model, results


def run_shap_analysis(model, X_train, X_val, y_val, config, label="Analysis"):
    """
    对训练好的模型进行 SHAP 归因分析
    """
    print(f"\n{'#'*60}")
    print(f"# SHAP Attribution Analysis ({label})")
    print(f"{'#'*60}")

    try:
        from src.utils.shap_analysis import SHAPAnalyzer

        output_dir = PROJECT_ROOT / config.get('shap', {}).get('output_dir', 'shap_output') / label.replace(" ", "_").replace("/", "_")
        max_samples = config.get('shap', {}).get('max_samples', 200)

        # 特征提取器
        if hasattr(model, 'extract_features'):
            feat_extractor = model.extract_features
        else:
            feat_extractor = None

        analyzer = SHAPAnalyzer(
            model=model,
            feature_extractor=feat_extractor,
            output_dir=str(output_dir)
        )

        # 全局分析
        global_result = analyzer.analyze_global(
            X_background=X_train,
            X_explain=X_val,
            max_samples=max_samples
        )

        # 错误样本分析
        error_result = analyzer.analyze_error_samples(
            X_val, y_val, max_errors=10
        )

        # 局部分析 - 示例错误样本
        if error_result.get('error_indices') is not None and len(error_result['error_indices']) > 0:
            for err_idx in error_result['error_indices'][:3]:
                analyzer.analyze_local(
                    X_val[err_idx],
                    sample_idx=err_idx,
                    label=y_val[err_idx]
                )

        print(f"  SHAP analysis completed. Output saved to: {output_dir}")
        return {"global": global_result, "errors": error_result}

    except Exception as e:
        print(f"  SHAP analysis skipped: {e}")
        import traceback
        traceback.print_exc()
        return None


def run_experiment(config):
    """
    运行对比实验
    模式: original (仅原始数据), augmented (仅增强数据), both (对比)
    """
    experiment_mode = config['experiment']['mode']
    model_type = config['model']['type']
    normalize = config['training']['normalize']

    all_results = {}

    if experiment_mode in ('original', 'both'):
        print("\n" + "="*60)
        print("="*60)
        print("  EXPERIMENT: Original Data")
        print("="*60)
        print("="*60)

        orig = config['data']['original']
        X_tr, y_tr, X_val, y_val = load_mnist_data(
            str(PROJECT_ROOT / orig['train_path']),
            str(PROJECT_ROOT / orig['val_path']),
            normalize=normalize
        )
        print(f"  Train: {len(X_tr)} samples, Val: {len(X_val)} samples\n")

        if model_type == 'baseline':
            model, results = train_baseline_rf(X_tr, y_tr, X_val, y_val, label="Original")
        elif model_type == 'rf_enhanced':
            model, results = train_rf_enhanced(X_tr, y_tr, X_val, y_val, config, label="Original")
        else:  # improved
            model, results = train_improved_xgb(X_tr, y_tr, X_val, y_val, config, label="Original")

        all_results['original'] = {'model': model, 'results': results}

        # SHAP 分析 (原始数据)
        if config.get('shap', {}).get('enabled', True):
            run_shap_analysis(model, X_tr, X_val, y_val, config, label="Original")

    if experiment_mode in ('augmented', 'both'):
        print("\n" + "="*60)
        print("="*60)
        print("  EXPERIMENT: Augmented Data")
        print("="*60)
        print("="*60)

        aug = config['data']['augmented']
        X_tr, y_tr, X_val, y_val = load_mnist_data(
            str(PROJECT_ROOT / aug['train_path']),
            str(PROJECT_ROOT / aug['val_path']),
            normalize=normalize
        )
        print(f"  Train: {len(X_tr)} samples, Val: {len(X_val)} samples\n")

        if model_type == 'baseline':
            model, results = train_baseline_rf(X_tr, y_tr, X_val, y_val, label="Augmented")
        elif model_type == 'rf_enhanced':
            model, results = train_rf_enhanced(X_tr, y_tr, X_val, y_val, config, label="Augmented")
        else:  # improved
            model, results = train_improved_xgb(X_tr, y_tr, X_val, y_val, config, label="Augmented")

        all_results['augmented'] = {'model': model, 'results': results}

        # SHAP 分析 (增强数据)
        if config.get('shap', {}).get('enabled', True):
            run_shap_analysis(model, X_tr, X_val, y_val, config, label="Augmented")

    # 对比汇总
    if experiment_mode == 'both' and len(all_results) == 2:
        print("\n" + "="*60)
        print("  COMPARISON SUMMARY: Original vs Augmented")
        print("="*60)

        orig_acc = all_results['original']['results']['accuracy_pct']
        aug_acc = all_results['augmented']['results']['accuracy_pct']
        diff = aug_acc - orig_acc

        print(f"\n  Original Data Accuracy:  {orig_acc:.2f}%")
        print(f"  Augmented Data Accuracy: {aug_acc:.2f}%")
        print(f"  Improvement:             {diff:+.2f}%")

        # 逐类对比
        orig_cm = all_results['original']['results']['confusion_matrix']
        aug_cm = all_results['augmented']['results']['confusion_matrix']
        print("\n  Per-class Accuracy Comparison:")
        print(f"  {'Digit':<8} {'Original':<12} {'Augmented':<12} {'Change':<10}")
        print(f"  {'-'*42}")
        for i in range(10):
            orig_pct = orig_cm[i, i] / orig_cm[i, :].sum() * 100
            aug_pct = aug_cm[i, i] / aug_cm[i, :].sum() * 100
            print(f"  {i:<8} {orig_pct:<10.2f}%  {aug_pct:<10.2f}%  {aug_pct - orig_pct:+>+8.2f}%")

        print("="*60)

    return all_results


def main():
    """主函数"""
    print("="*60)
    print("  MNIST Digit Recognizer")
    print("  改进方案: HOG + PCA + XGBoost + SHAP")
    print("="*60)

    config = load_config()

    print(f"\n实验模式: {config['experiment']['mode']}")
    print(f"模型类型: {config['model']['type']}")
    print(f"SHAP分析: {'开启' if config.get('shap', {}).get('enabled', True) else '关闭'}")
    print()

    all_results = run_experiment(config)

    # 保存结果摘要
    summary_path = PROJECT_ROOT / "results_summary.txt"
    with open(summary_path, 'w') as f:
        f.write("MNIST Digit Recognizer - 结果摘要\n")
        f.write("=" * 60 + "\n")
        f.write(f"模型: {config['model']['type']}\n")
        f.write(f"实验模式: {config['experiment']['mode']}\n\n")

        for key, item in all_results.items():
            res = item['results']
            f.write(f"--- {key.upper()} ---\n")
            f.write(f"Accuracy: {res['accuracy_pct']:.2f}%\n")
            if 'training_time' in res:
                f.write(f"Training Time: {res['training_time']:.2f}s\n")
            if 'feature_dim' in res:
                f.write(f"Feature Dim: {res['feature_dim']}\n")
            f.write("\n")

        if len(all_results) == 2:
            orig = all_results['original']['results']['accuracy_pct']
            aug = all_results['augmented']['results']['accuracy_pct']
            f.write(f"Improvement from augmentation: {aug - orig:+.2f}%\n")

    print(f"\n结果摘要已保存至: {summary_path}")
    return all_results


if __name__ == "__main__":
    main()