"""分类器模型"""

import numpy as np
import time
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


def _compute_class_weights(y, custom_weights=None):
    """
    计算类别权重, 支持自定义权重覆盖

    Args:
        y: 标签数组
        custom_weights: dict {class_idx: weight}, 若指定则使用自定义权重

    Returns:
        dict {class_idx: weight}
    """
    if custom_weights is not None:
        return custom_weights

    # 自动平衡: inverse frequency
    classes, counts = np.unique(y, return_counts=True)
    n_samples = len(y)
    n_classes = len(classes)
    weights = {c: n_samples / (n_classes * cnt) for c, cnt in zip(classes, counts)}
    return weights


class RandomForestClassifierModel:
    """随机森林分类器"""

    def __init__(self, n_estimators=100, random_state=42, class_weight=None):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.class_weight = class_weight
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
            class_weight=class_weight
        )
        self.training_time = None

    def train(self, X_train, y_train):
        """训练模型"""
        print(f"Training Random Forest (n_estimators={self.n_estimators})...")
        start = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start
        print(f"Training completed in {self.training_time:.2f}s")
        return self

    def predict(self, X):
        """预测"""
        return self.model.predict(X)

    def predict_proba(self, X):
        """预测概率"""
        return self.model.predict_proba(X)

    def evaluate(self, X_val, y_val, return_per_class_f1=False):
        """评估模型"""
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        result = {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val)
        }

        if return_per_class_f1:
            result['per_class_f1'] = f1_score(y_val, y_pred, average=None).tolist()

        return result

    def save(self, path):
        """保存模型到文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {path}")

    def load(self, path):
        """从文件加载模型"""
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {path}")
        return self


class LightGBMClassifierModel:
    """LightGBM 分类器 (支持类别加权与早停)"""

    def __init__(self,
                 num_leaves=31,
                 learning_rate=0.05,
                 n_estimators=500,
                 min_child_samples=20,
                 subsample=0.8,
                 colsample_bytree=0.8,
                 feature_fraction_bynode=0.5,
                 reg_alpha=0.1,
                 reg_lambda=0.1,
                 random_state=42,
                 class_weight='balanced',
                 custom_class_weights=None,
                 early_stopping_rounds=50,
                 verbose=20):
        self.num_leaves = num_leaves
        self.learning_rate = learning_rate
        self.n_estimators = n_estimators
        self.min_child_samples = min_child_samples
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.feature_fraction_bynode = feature_fraction_bynode
        self.reg_alpha = reg_alpha
        self.reg_lambda = reg_lambda
        self.random_state = random_state
        self.class_weight = class_weight
        self.custom_class_weights = custom_class_weights
        self.early_stopping_rounds = early_stopping_rounds
        self.verbose = verbose
        self.model = None
        self.training_time = None
        self.used_class_weights = None

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        训练 LightGBM 模型

        Args:
            X_train, y_train: 训练数据
            X_val, y_val: 验证数据 (用于早停, 可选)
        """
        try:
            import lightgbm as lgb
        except ImportError:
            raise ImportError(
                "lightgbm is not installed. Install it with: pip install lightgbm"
            )

        # 确定类别权重
        if self.custom_class_weights is not None:
            self.used_class_weights = self.custom_class_weights
            print(f"Using custom class weights: {self.used_class_weights}")
        elif self.class_weight == 'balanced':
            classes, counts = np.unique(y_train, return_counts=True)
            n_samples = len(y_train)
            n_classes = len(classes)
            self.used_class_weights = {
                int(c): n_samples / (n_classes * cnt)
                for c, cnt in zip(classes, counts)
            }
            print(f"Using balanced class weights: {self.used_class_weights}")
        else:
            self.used_class_weights = None

        params = {
            'objective': 'multiclass',
            'num_class': 10,
            'metric': 'multi_logloss',
            'num_leaves': self.num_leaves,
            'learning_rate': self.learning_rate,
            'min_child_samples': self.min_child_samples,
            'subsample': self.subsample,
            'subsample_freq': 1,
            'colsample_bytree': self.colsample_bytree,
            'feature_fraction_bynode': self.feature_fraction_bynode,
            'reg_alpha': self.reg_alpha,
            'reg_lambda': self.reg_lambda,
            'random_state': self.random_state,
            'verbose': -1,
            'n_jobs': -1,
        }

        if self.used_class_weights is not None:
            weight_list = [self.used_class_weights[i] for i in range(10)]
            params['class_weight'] = weight_list

        print(f"Training LightGBM (n_estimators={self.n_estimators}, lr={self.learning_rate})...")
        start = time.time()

        train_data = lgb.Dataset(X_train, label=y_train)

        if X_val is not None and y_val is not None:
            valid_data = lgb.Dataset(X_val, label=y_val, reference=train_data)
            self.model = lgb.train(
                params,
                train_data,
                valid_sets=[valid_data],
                num_boost_round=self.n_estimators,
                callbacks=[
                    lgb.early_stopping(self.early_stopping_rounds, first_metric_only=True),
                    lgb.log_evaluation(self.verbose),
                ]
            )
            print(f"  Best iteration: {self.model.best_iteration}")
        else:
            self.model = lgb.train(
                params,
                train_data,
                num_boost_round=self.n_estimators,
            )

        self.training_time = time.time() - start
        print(f"Training completed in {self.training_time:.2f}s")
        return self

    def predict(self, X):
        """预测类别"""
        proba = self.model.predict(X, num_iteration=self.model.best_iteration
                                    if hasattr(self.model, 'best_iteration')
                                    else self.model.current_iteration())
        return np.argmax(proba, axis=1)

    def predict_proba(self, X):
        """预测概率"""
        return self.model.predict(X, num_iteration=self.model.best_iteration
                                     if hasattr(self.model, 'best_iteration')
                                     else self.model.current_iteration())

    def evaluate(self, X_val, y_val, return_per_class_f1=False):
        """评估模型"""
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        result = {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val)
        }

        if return_per_class_f1:
            result['per_class_f1'] = f1_score(y_val, y_pred, average=None).tolist()

        return result

    def save(self, path):
        """保存模型到文件"""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
        print(f"Model saved to {path}")

    def load(self, path):
        """从文件加载模型"""
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
        print(f"Model loaded from {path}")
        return self