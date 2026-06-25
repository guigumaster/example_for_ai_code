"""
MNIST Digit Recognizer - 统一训练入口

支持模型（通过 --model 参数选择）：
  1. random_forest  - 随机森林（Baseline）
  2. pca_svm        - PCA降维 + RBF核SVM
  3. xgboost        - XGBoost
  4. ensemble       - Voting Ensemble (RF + PCA+SVM + XGBoost)

数据划分策略：
  - train.csv 按比例拆分为 train + validation
  - val.csv 作为 held-out test set
  - 确保训练、验证、测试三阶段数据完全隔离

用法：
  python train.py --model pca_svm
  python train.py --model ensemble --config configs/config.yaml
"""

import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.data import load_mnist_data
from src.models import (
    RandomForestClassifierModel,
    PCASVMClassifier,
    XGBoostClassifier,
    VotingEnsembleClassifier,
)
from src.utils import print_evaluation_results


def build_model(model_name, config):
    """根据配置构建模型"""
    model_name = model_name.lower()

    if model_name == 'random_forest':
        model = RandomForestClassifierModel(
            n_estimators=config.get('n_estimators', 200),
            max_depth=config.get('max_depth', None),
            min_samples_split=config.get('min_samples_split', 2),
            min_samples_leaf=config.get('min_samples_leaf', 1),
            max_features=config.get('max_features', 'sqrt'),
            random_state=config.get('random_state', 42)
        )
        print(f"\n>>> Using model: Random Forest "
              f"(n_estimators={config.get('n_estimators', 200)}, "
              f"max_depth={config.get('max_depth', 'None')}, "
              f"max_features={config.get('max_features', 'sqrt')})")

    elif model_name == 'pca_svm':
        model = PCASVMClassifier(
            n_components=config.get('n_components', 0.95),
            C=config.get('C', 10),
            gamma=config.get('gamma', 'scale'),
            kernel=config.get('kernel', 'rbf'),
            random_state=config.get('random_state', 42)
        )
        print(f"\n>>> Using model: PCA + RBF SVM "
              f"(n_components={config.get('n_components', 0.95)}, "
              f"C={config.get('C', 10)}, gamma={config.get('gamma', 'scale')})")

    elif model_name == 'xgboost':
        model = XGBoostClassifier(
            n_estimators=config.get('xgb_n_estimators', 200),
            max_depth=config.get('xgb_max_depth', 6),
            learning_rate=config.get('xgb_learning_rate', 0.1),
            subsample=config.get('xgb_subsample', 0.8),
            colsample_bytree=config.get('xgb_colsample_bytree', 0.8),
            random_state=config.get('random_state', 42),
            use_gpu=config.get('use_gpu', True)
        )
        print(f"\n>>> Using model: XGBoost "
              f"(n_estimators={config.get('xgb_n_estimators', 200)}, "
              f"max_depth={config.get('xgb_max_depth', 6)}, "
              f"learning_rate={config.get('xgb_learning_rate', 0.1)})")

    elif model_name == 'ensemble':
        model = VotingEnsembleClassifier(
            rf_n_estimators=config.get('rf_n_estimators', 200),
            svm_C=config.get('svm_C', 10),
            svm_gamma=config.get('svm_gamma', 'scale'),
            xgb_n_estimators=config.get('xgb_n_estimators', 200),
            xgb_max_depth=config.get('xgb_max_depth', 6),
            pca_components=config.get('pca_components', 0.95),
            random_state=config.get('random_state', 42)
        )
        print(f"\n>>> Using model: Voting Ensemble "
              f"(RF={config.get('rf_n_estimators', 200)}, "
              f"SVM(C={config.get('svm_C', 10)}), "
              f"XGB={config.get('xgb_n_estimators', 200)})")

    else:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Supported: random_forest, pca_svm, xgboost, ensemble"
        )

    return model


def load_config(config_path='configs/config.yaml'):
    """加载配置文件"""
    import yaml
    try:
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"Warning: config file {config_path} not found, "
              f"using default config")
        config = {
            'data': {
                'train_path': 'data/train.csv',
                'val_path': 'data/val.csv',
            },
            'model': {
                'name': 'pca_svm',
            },
            'training': {
                'normalize': True,
                'val_ratio': 0.15,
            }
        }
    return config


def main():
    parser = argparse.ArgumentParser(
        description='MNIST Digit Recognizer - Training Entry Point'
    )
    parser.add_argument(
        '--model', type=str, default=None,
        choices=['random_forest', 'pca_svm', 'xgboost', 'ensemble'],
        help='Model type (overrides config file)'
    )
    parser.add_argument(
        '--config', type=str, default='configs/config.yaml',
        help='Path to config YAML file'
    )
    parser.add_argument(
        '--val-ratio', type=float, default=None,
        help='Validation split ratio from training data (overrides config)'
    )
    args = parser.parse_args()

    print("=" * 50)
    print("MNIST Digit Recognizer")
    print("=" * 50)

    # 1. 加载配置
    config = load_config(args.config)
    model_cfg = config.get('model', {})
    data_cfg = config.get('data', {})
    train_cfg = config.get('training', {})

    # 2. 命令行参数覆盖配置
    model_name = args.model if args.model else model_cfg.get('name', 'pca_svm')
    val_ratio = args.val_ratio if args.val_ratio is not None else train_cfg.get('val_ratio', 0.15)

    # 3. 数据路径
    train_path = data_cfg.get('train_path', 'data/train.csv')
    val_path = data_cfg.get('val_path', 'data/val.csv')
    normalize = train_cfg.get('normalize', True)

    # ============================================================
    # 阶段一：数据加载与划分
    #   train.csv → train + validation
    #   val.csv   → test (held-out)
    # ============================================================
    print(f"\n{'='*50}")
    print(f"[Phase 1] Data Loading & Splitting")
    print(f"{'='*50}")

    X_train, y_train, X_val, y_val, X_test, y_test = load_mnist_data(
        train_path, val_path,
        normalize=normalize,
        split_val_from_train=True,
        val_ratio=val_ratio,
        random_state=model_cfg.get('random_state', 42)
    )

    # ============================================================
    # 阶段二：模型训练 + 验证
    # ============================================================
    print(f"\n{'='*50}")
    print(f"[Phase 2] Model Training & Validation")
    print(f"{'='*50}")

    model = build_model(model_name, model_cfg)
    model.train(X_train, y_train)

    # 验证集评估
    print(f"\n{'='*50}")
    print(f"Validation Results")
    print(f"{'='*50}")
    val_results = model.evaluate(X_val, y_val)
    print_evaluation_results(val_results)
    val_acc = val_results['accuracy_pct']

    # ============================================================
    # 阶段三：测试集最终评估
    # ============================================================
    print(f"\n{'='*50}")
    print(f"[Phase 3] Final Test Evaluation")
    print(f"{'='*50}")
    test_results = model.evaluate(X_test, y_test)
    print_evaluation_results(test_results)
    test_acc = test_results['accuracy_pct']

    # ============================================================
    # 汇总报告
    # ============================================================
    print(f"\n{'='*50}")
    print(f"Summary Report")
    print(f"{'='*50}")
    print(f"  Model:           {model_name}")
    print(f"  Training time:   {model.training_time:.2f}s")
    print(f"  Validation Acc:  {val_acc:.2f}%")
    print(f"  Test Acc:        {test_acc:.2f}%")
    print(f"{'='*50}")

    return test_acc / 100.0


if __name__ == "__main__":
    main()