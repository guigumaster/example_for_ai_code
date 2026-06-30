"""
XGBoost 多策略交叉验证 Stacking 集成模型

构建异构多模型 Stacking 集成体系：
  - 一级学习器（Base Learners）：
    1. XGBoost      - 梯度提升决策树，擅长捕捉非线性关系
    2. LightGBM     - 基于直方图的轻量级 GBDT，训练快速
    3. Random Forest - Bagging 集成，降低方差
  - 二级学习器（Meta Learner）：
    Logistic Regression with L2 regularization

特征工程：
  - 一级预测概率：3 models × 10 classes = 30 维
  - 空间区域聚合特征：56 维（基于 8×7 网格 + 特征重要性加权）
  - 总计 meta 输入维度：86 维

训练策略：
  - 5 折交叉验证生成 Out-of-Fold (OOF) 预测
  - 每折使用 4/5 数据训练 base model，在 1/5 数据上预测
  - 测试集预测由 5 个模型平均得到
"""

import os
import time
import warnings
import numpy as np
from collections import defaultdict

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.ensemble import RandomForestClassifier

warnings.filterwarnings('ignore')

# ── XGBoost / LightGBM 条件导入 ──────────────────────────────
try:
    import xgboost as xgb
    _XGB_AVAILABLE = True
except ImportError:
    _XGB_AVAILABLE = False
    xgb = None

try:
    import lightgbm as lgb
    _LGB_AVAILABLE = True
except ImportError:
    _LGB_AVAILABLE = False
    lgb = None


class StackingEnsembleModel:
    """
    Stacking 集成模型

    Parameters
    ----------
    n_folds : int, default=5
        交叉验证折数
    use_spatial_features : bool, default=True
        是否使用 56 维空间聚合特征
    spatial_importance : np.ndarray or None, default=None
        全局特征重要性 (784,)，用于加权空间聚合
    class_importances_dict : dict or None, default=None
        每类别特征重要性字典，用于 Union 加权空间聚合
    lr_C : float, default=1.0
        逻辑回归 L2 正则化强度的倒数
    xgb_params : dict or None
        XGBoost 参数
    lgb_params : dict or None
        LightGBM 参数
    rf_params : dict or None
        Random Forest 参数
    random_state : int, default=42
        随机种子
    verbose : int, default=1
        输出详细程度
    """

    def __init__(
        self,
        n_folds=5,
        use_spatial_features=True,
        spatial_importance=None,
        class_importances_dict=None,
        lr_C=1.0,
        xgb_params=None,
        lgb_params=None,
        rf_params=None,
        random_state=42,
        verbose=1,
    ):
        self.n_folds = n_folds
        self.use_spatial_features = use_spatial_features
        self.spatial_importance = spatial_importance
        self.class_importances_dict = class_importances_dict
        self.lr_C = lr_C
        self.random_state = random_state
        self.verbose = verbose

        # ── 默认 XGBoost 参数 ──
        self.xgb_params = xgb_params or {
            'n_estimators': 200,
            'max_depth': 6,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 1,
            'gamma': 0,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'random_state': random_state,
            'n_jobs': -1,
            'verbosity': 0,
        }

        # ── 默认 LightGBM 参数 ──
        self.lgb_params = lgb_params or {
            'n_estimators': 200,
            'max_depth': -1,
            'num_leaves': 31,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'feature_fraction': 0.8,
            'min_child_samples': 20,
            'reg_alpha': 0.1,
            'reg_lambda': 1.0,
            'objective': 'multiclass',
            'num_class': 10,
            'random_state': random_state,
            'n_jobs': -1,
            'verbose': -1,
        }

        # ── 默认 Random Forest 参数 ──
        self.rf_params = rf_params or {
            'n_estimators': 200,
            'max_depth': 30,
            'min_samples_split': 4,
            'min_samples_leaf': 2,
            'class_weight': 'balanced',
            'random_state': random_state,
            'n_jobs': -1,
        }

        # ── 内部状态 ──
        self.base_models_ = {
            'xgb': [],
            'lgb': [],
            'rf': [],
        }
        self.meta_model_ = None
        self.feature_names_ = None
        self.n_classes_ = None
        self.training_time_ = 0
        self.oof_prediction_train_ = None  # (n_train, 30)  OOF 概率
        self.test_prediction_avg_ = None   # (n_test,  30)  测试集平均概率
        self.spatial_train_ = None         # (n_train, 56)
        self.spatial_test_ = None          # (n_test,  56)

    def _check_imports(self):
        """检查 XGBoost 和 LightGBM 是否可用"""
        if not _XGB_AVAILABLE:
            raise ImportError(
                "XGBoost is required but not installed.\n"
                "Install with: pip install xgboost"
            )
        if not _LGB_AVAILABLE:
            raise ImportError(
                "LightGBM is required but not installed.\n"
                "Install with: pip install lightgbm"
            )

    def _compute_spatial_features(self, X):
        """计算 56 维空间聚合特征"""
        from src.data.spatial_features import compute_importance_weighted_spatial_features

        if self.spatial_importance is not None:
            # 使用全局重要性加权
            from src.data.spatial_features import compute_spatial_features
            return compute_spatial_features(X, feature_importances=self.spatial_importance, normalize=True)
        elif self.class_importances_dict is not None:
            # 使用每类别重要性 Union 加权
            return compute_importance_weighted_spatial_features(X, self.class_importances_dict)
        else:
            # 等权
            from src.data.spatial_features import compute_spatial_features
            return compute_spatial_features(X, normalize=True)

    def _train_base_model(self, model_name, X_train, y_train):
        """训练单个基模型"""
        if model_name == 'xgb':
            model = xgb.XGBClassifier(**self.xgb_params)
        elif model_name == 'lgb':
            model = lgb.LGBMClassifier(**self.lgb_params)
        elif model_name == 'rf':
            model = RandomForestClassifier(**self.rf_params)
        else:
            raise ValueError(f"Unknown model: {model_name}")

        try:
            model.fit(X_train, y_train)
        except Exception as e:
            print(f"    [WARNING] {model_name.upper()} training failed: {e}")
            print(f"    Trying with fallback parameters...")
            # Fallback: reduce complexity and retry
            if model_name == 'xgb':
                fallback_params = {k: v for k, v in self.xgb_params.items()}
                fallback_params['n_estimators'] = min(fallback_params.get('n_estimators', 100), 100)
                fallback_params['max_depth'] = min(fallback_params.get('max_depth', 6), 4)
                model = xgb.XGBClassifier(**fallback_params)
            elif model_name == 'lgb':
                fallback_params = {k: v for k, v in self.lgb_params.items()}
                fallback_params['n_estimators'] = min(fallback_params.get('n_estimators', 100), 100)
                fallback_params['num_leaves'] = min(fallback_params.get('num_leaves', 31), 15)
                model = lgb.LGBMClassifier(**fallback_params)
            else:
                fallback_params = {k: v for k, v in self.rf_params.items()}
                fallback_params['n_estimators'] = min(fallback_params.get('n_estimators', 100), 100)
                model = RandomForestClassifier(**fallback_params)
            model.fit(X_train, y_train)
            print(f"    [INFO] {model_name.upper()} fallback training succeeded")
        return model

    def _oof_predict(self, model_name, X_train, y_train, X_test):
        """
        对单个基模型进行 5 折 OOF 预测

        Returns:
            oof_train: (n_train, n_classes) OOF 预测概率
            oof_test:  (n_test, n_classes)  测试集平均预测概率
            models:    list of 5 trained models
        """
        skf = StratifiedKFold(
            n_splits=self.n_folds,
            shuffle=True,
            random_state=self.random_state
        )

        n_train = X_train.shape[0]
        n_test = X_test.shape[0]
        n_classes = len(np.unique(y_train))

        oof_train = np.zeros((n_train, n_classes))
        oof_test = np.zeros((n_test, n_classes))
        models = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            if self.verbose > 0:
                print(f"    [{model_name.upper()}] Fold {fold + 1}/{self.n_folds}  "
                      f"train={len(train_idx)}, val={len(val_idx)}")

            X_fold_train = X_train[train_idx]
            y_fold_train = y_train[train_idx]
            X_fold_val = X_train[val_idx]

            model = self._train_base_model(model_name, X_fold_train, y_fold_train)
            models.append(model)

            # OOF 预测
            val_proba = model.predict_proba(X_fold_val)
            oof_train[val_idx] = val_proba

            # 测试集预测（累加，最后平均）
            test_proba = model.predict_proba(X_test)
            oof_test += test_proba / self.n_folds

        return oof_train, oof_test, models

    def train(self, X_train, y_train, X_val=None, y_val=None, X_test=None, y_test=None):
        """
        训练 Stacking 集成模型

        Args:
            X_train: (n_train, 784) 训练数据
            y_train: (n_train,) 训练标签
            X_val: 可选验证数据 (n_val, 784)
            y_val: 可选验证标签
            X_test: 可选测试数据 (n_test, 784)
            y_test: 可选测试标签

        Returns:
            dict: 包含各阶段评估结果
        """
        self._check_imports()

        start_time = time.time()
        self.n_classes_ = len(np.unique(y_train))

        print("=" * 70)
        print("  XGBoost Multi-Strategy CV Stacking Ensemble")
        print("=" * 70)
        print(f"  Training samples: {len(X_train)}")
        print(f"  CV folds:         {self.n_folds}")
        print(f"  Base models:      XGBoost, LightGBM, Random Forest")
        print(f"  Spatial features: {'Yes (56-dim)' if self.use_spatial_features else 'No'}")
        print(f"  Meta model:       Logistic Regression (L2, C={self.lr_C})")
        print(f"  Meta input dim:   {30 + (56 if self.use_spatial_features else 0)}")
        print()

        # ── Step 1: 5 折 OOF 预测（基模型）────────────────────────
        print("[Step 1] Generating OOF predictions for base models...")
        print("-" * 40)

        all_models_dict = {}

        for name in ['xgb', 'lgb', 'rf']:
            print(f"\n  --- {name.upper()} ---")
            try:
                oof_train, oof_test, models = self._oof_predict(
                    name, X_train, y_train,
                    X_test if X_test is not None else X_val
                )
                self.base_models_[name] = models
                all_models_dict[f'{name}_oof'] = oof_train
                all_models_dict[f'{name}_test'] = oof_test
            except Exception as e:
                print(f"    [ERROR] {name.upper()} OOF prediction failed: {e}")
                print(f"    [INFO] Continuing with remaining base models...")
                # Create dummy zero predictions for this model type
                n_classes = len(np.unique(y_train))
                n_train = X_train.shape[0]
                n_test = X_test.shape[0] if X_test is not None else X_val.shape[0]
                all_models_dict[f'{name}_oof'] = np.ones((n_train, n_classes)) / n_classes
                all_models_dict[f'{name}_test'] = np.ones((n_test, n_classes)) / n_classes
                self.base_models_[name] = []

        # 拼接 30 维 OOF 概率
        meta_train_probs = np.column_stack([
            all_models_dict['xgb_oof'],
            all_models_dict['lgb_oof'],
            all_models_dict['rf_oof'],
        ])  # (n_train, 30)

        if X_test is not None:
            meta_test_probs = np.column_stack([
                all_models_dict['xgb_test'],
                all_models_dict['lgb_test'],
                all_models_dict['rf_test'],
            ])  # (n_test, 30)
        else:
            meta_test_probs = meta_train_probs  # fallback

        self.oof_prediction_train_ = meta_train_probs

        # ── Step 2: 空间区域聚合特征 ─────────────────────────────
        print("\n[Step 2] Computing spatial region aggregation features (56-dim)...")
        print("-" * 40)

        if self.use_spatial_features:
            spatial_train = self._compute_spatial_features(X_train)
            self.spatial_train_ = spatial_train

            if X_test is not None:
                spatial_test = self._compute_spatial_features(X_test)
            else:
                spatial_test = self._compute_spatial_features(X_val)
            self.spatial_test_ = spatial_test

            # 拼接：30 + 56 = 86
            meta_train = np.hstack([meta_train_probs, spatial_train])
            meta_test = np.hstack([meta_test_probs, spatial_test])

            print(f"  Meta train shape: {meta_train.shape} (30 probs + 56 spatial)")
            print(f"  Meta test shape:  {meta_test.shape}")
        else:
            meta_train = meta_train_probs
            meta_test = meta_test_probs
            print(f"  Spatial features disabled, using only 30-dim probs")

        # ── Step 3: 训练 Meta Learner ────────────────────────────
        print("\n[Step 3] Training Meta Learner: Logistic Regression (L2)...")
        print("-" * 40)

        self.meta_model_ = LogisticRegression(
            C=self.lr_C,
            penalty='l2',
            solver='lbfgs',
            max_iter=1000,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.meta_model_.fit(meta_train, y_train)

        train_acc = self.meta_model_.score(meta_train, y_train)
        print(f"  Meta train accuracy: {train_acc:.4f} ({train_acc * 100:.2f}%)")
        print(f"  Meta model weights shape: {self.meta_model_.coef_.shape}")
        print(f"  Meta model intercept shape: {self.meta_model_.intercept_.shape}")

        self.training_time_ = time.time() - start_time
        print(f"\n  Total training time: {self.training_time_:.2f}s")

        # ── Step 4: 评估 ─────────────────────────────────────────
        results = {
            'train_accuracy': train_acc,
            'training_time': self.training_time_,
            'meta_input_dim': meta_train.shape[1],
            'n_base_models': sum(len(v) for v in self.base_models_.values()),
        }

        # 验证集评估
        if X_val is not None and y_val is not None:
            print("\n[Evaluation] Validation Set")
            print("-" * 40)
            val_results = self.evaluate(X_val, y_val, dataset_name='val')
            results.update({
                f'val_{k}': v for k, v in val_results.items()
            })

        # 测试集评估
        if X_test is not None and y_test is not None:
            print("\n[Evaluation] Test Set")
            print("-" * 40)
            test_results = self.evaluate(X_test, y_test, dataset_name='test')
            results.update({
                f'test_{k}': v for k, v in test_results.items()
            })

        return results

    def predict(self, X):
        """
        对数据进行预测

        Args:
            X: (n_samples, 784) 或 (n_samples, 840) 已包含空间特征

        Returns:
            y_pred: (n_samples,) 预测标签
        """
        meta_features = self._prepare_meta_features(X)
        return self.meta_model_.predict(meta_features)

    def predict_proba(self, X):
        """
        预测概率

        Args:
            X: (n_samples, 784) 或 (n_samples, 840)

        Returns:
            proba: (n_samples, n_classes) 预测概率
        """
        meta_features = self._prepare_meta_features(X)
        return self.meta_model_.predict_proba(meta_features)

    def generate_meta_features(self, X_train, y_train, X_val=None, X_test=None):
        """
        生成meta特征（OOF预测 + 空间特征），用于高效的超参数搜索。
        此方法只运行一次基模型训练。

        Args:
            X_train: (n_train, 784) 训练数据
            y_train: (n_train,) 训练标签
            X_val: 可选验证数据 (n_val, 784)
            X_test: 可选测试数据 (n_test, 784)

        Returns:
            meta_train: (n_train, n_meta) meta训练特征
            meta_val: (n_val, n_meta) 或 None
            meta_test: (n_test, n_meta) 或 None
        """
        self._check_imports()
        self.n_classes_ = len(np.unique(y_train))

        # Step 1: OOF predictions
        all_models_dict = {}
        for name in ['xgb', 'lgb', 'rf']:
            try:
                oof_train, oof_test, models = self._oof_predict(
                    name, X_train, y_train,
                    X_test if X_test is not None else (X_val if X_val is not None else X_train)
                )
                self.base_models_[name] = models
                all_models_dict[f'{name}_oof'] = oof_train
                all_models_dict[f'{name}_test'] = oof_test
            except Exception as e:
                print(f"    [WARNING] {name.upper()} OOF failed: {e}, using uniform predictions")
                n_classes = len(np.unique(y_train))
                all_models_dict[f'{name}_oof'] = np.ones((X_train.shape[0], n_classes)) / n_classes
                test_n = X_test.shape[0] if X_test is not None else (X_val.shape[0] if X_val is not None else X_train.shape[0])
                all_models_dict[f'{name}_test'] = np.ones((test_n, n_classes)) / n_classes
                self.base_models_[name] = []

        meta_train_probs = np.column_stack([all_models_dict['xgb_oof'], all_models_dict['lgb_oof'], all_models_dict['rf_oof']])
        if X_test is not None:
            meta_test_probs = np.column_stack([all_models_dict['xgb_test'], all_models_dict['lgb_test'], all_models_dict['rf_test']])
        else:
            meta_test_probs = meta_train_probs

        self.oof_prediction_train_ = meta_train_probs

        # Step 2: Spatial features
        if self.use_spatial_features:
            spatial_train = self._compute_spatial_features(X_train)
            self.spatial_train_ = spatial_train
            meta_train = np.hstack([meta_train_probs, spatial_train])

            meta_val = None
            if X_val is not None:
                spatial_val = self._compute_spatial_features(X_val)
                proba_val = self._predict_base_models_proba(X_val)
                meta_val = np.hstack([proba_val, spatial_val])

            meta_test = None
            if X_test is not None:
                spatial_test = self._compute_spatial_features(X_test)
                self.spatial_test_ = spatial_test
                meta_test = np.hstack([meta_test_probs, spatial_test])
            else:
                meta_test = None
        else:
            meta_train = meta_train_probs
            meta_val = None
            meta_test = meta_test_probs if X_test is not None else None

        return meta_train, meta_val, meta_test

    def train_meta_only(self, meta_train, y_train, meta_val=None, y_val=None, meta_test=None, y_test=None, lr_C=1.0):
        """
        仅训练Meta Learner（Logistic Regression），用于快速超参数搜索。

        Args:
            meta_train: (n_train, n_meta) meta特征
            y_train: (n_train,) 标签
            meta_val, y_val: 可选验证集
            meta_test, y_test: 可选测试集
            lr_C: 逻辑回归正则化参数

        Returns:
            dict: 评估结果
        """
        self.meta_model_ = LogisticRegression(
            C=lr_C,
            penalty='l2',
            solver='lbfgs',
            max_iter=1000,
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.meta_model_.fit(meta_train, y_train)
        train_acc = self.meta_model_.score(meta_train, y_train)

        results = {
            'train_accuracy': train_acc,
            'training_time': 0,
            'meta_input_dim': meta_train.shape[1],
            'n_base_models': sum(len(v) for v in self.base_models_.values()),
        }

        if meta_val is not None and y_val is not None:
            val_pred = self.meta_model_.predict(meta_val)
            from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
            acc = accuracy_score(y_val, val_pred)
            f1_per_class = f1_score(y_val, val_pred, average=None)
            cm = confusion_matrix(y_val, val_pred)
            results.update({
                'val_accuracy': acc,
                'val_accuracy_pct': acc * 100,
                'val_f1_per_class': f1_per_class,
                'val_f1_macro': f1_per_class.mean(),
                'val_confusion_matrix': cm,
            })

        if meta_test is not None and y_test is not None:
            test_pred = self.meta_model_.predict(meta_test)
            from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
            acc = accuracy_score(y_test, test_pred)
            f1_per_class = f1_score(y_test, test_pred, average=None)
            cm = confusion_matrix(y_test, test_pred)
            results.update({
                'test_accuracy': acc,
                'test_accuracy_pct': acc * 100,
                'test_f1_per_class': f1_per_class,
                'test_f1_macro': f1_per_class.mean(),
                'test_confusion_matrix': cm,
            })

        return results

    def _predict_base_models_proba(self, X):
        """对X用所有基模型预测概率并平均，返回 (n, 30)"""
        all_probas = []
        for model_name in ['xgb', 'lgb', 'rf']:
            models = self.base_models_[model_name]
            if not models:
                n_classes = self.n_classes_
                all_probas.append(np.ones((X.shape[0], n_classes)) / n_classes)
                continue
            proba_sum = np.zeros((X.shape[0], self.n_classes_))
            for model in models:
                proba_sum += model.predict_proba(X) / len(models)
            all_probas.append(proba_sum)
        return np.column_stack(all_probas)

    def _prepare_meta_features(self, X):
        """
        准备 meta 特征：基模型预测概率 + 空间特征

        Args:
            X: (n_samples, 784) 原始像素

        Returns:
            meta_features: (n_samples, 86) 或 (n_samples, 30)
        """
        # 构建新数据基模型预测
        n_models_per_type = self.n_folds  # 每个基模型有 n_folds 个副本
        all_probas = []

        for model_name in ['xgb', 'lgb', 'rf']:
            models = self.base_models_[model_name]
            if not models:
                n_classes = self.n_classes_
                all_probas.append(np.ones((X.shape[0], n_classes)) / n_classes)
                continue

            # 对所有 n_folds 个模型预测取平均
            proba_sum = np.zeros((X.shape[0], self.n_classes_))
            for model in models:
                proba_sum += model.predict_proba(X) / len(models)
            all_probas.append(proba_sum)

        # 30 维概率
        meta_probs = np.column_stack(all_probas)  # (n, 30)

        if self.use_spatial_features:
            spatial = self._compute_spatial_features(X)
            return np.hstack([meta_probs, spatial])
        else:
            return meta_probs

    def evaluate(self, X_val, y_val, dataset_name='val'):
        """
        评估模型

        Args:
            X_val, y_val: 验证/测试数据
            dataset_name: 数据集名称（用于打印）

        Returns:
            dict: 评估结果
        """
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        f1_per_class = f1_score(y_val, y_pred, average=None)
        cm = confusion_matrix(y_val, y_pred)
        report = classification_report(y_val, y_pred, output_dict=True)

        print(f"  {dataset_name} accuracy: {acc:.4f} ({acc * 100:.2f}%)")
        print(f"  {dataset_name} samples: {len(y_val)}")
        print(f"\n  Per-class F1:")
        for i in range(len(f1_per_class)):
            marker = " *** WEAK" if i in [3, 5, 8, 9] and f1_per_class[i] < 0.96 else ""
            print(f"    Class {i}: {f1_per_class[i]:.4f}{marker}")
        print(f"  Macro avg F1: {f1_per_class.mean():.4f}")

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'f1_per_class': f1_per_class,
            'f1_macro': f1_per_class.mean(),
            'confusion_matrix': cm,
            'classification_report': report,
            'y_pred': y_pred,
            'n_samples': len(y_val),
        }


def train_stacking_pipeline(
    X_train, y_train, X_val, y_val, X_test, y_test,
    global_importance=None,
    class_importances_dict=None,
    n_folds=5,
    use_spatial=True,
    lr_C=1.0,
    random_state=42,
    verbose=1,
):
    """
    完整的 Stacking 训练流程（便捷函数）

    Args:
        X_train, y_train: 训练集
        X_val, y_val: 验证集
        X_test, y_test: 测试集
        global_importance: 全局特征重要性 (784,)
        class_importances_dict: 每类别特征重要性字典
        n_folds: CV 折数
        use_spatial: 是否使用空间特征
        lr_C: 逻辑回归正则化参数
        random_state: 随机种子
        verbose: 详细程度

    Returns:
        model: 训练好的 StackingEnsembleModel
        results: 训练结果 dict
    """
    model = StackingEnsembleModel(
        n_folds=n_folds,
        use_spatial_features=use_spatial,
        spatial_importance=global_importance,
        class_importances_dict=class_importances_dict,
        lr_C=lr_C,
        random_state=random_state,
        verbose=verbose,
    )

    results = model.train(
        X_train, y_train,
        X_val=X_val, y_val=y_val,
        X_test=X_test, y_test=y_test,
    )

    return model, results