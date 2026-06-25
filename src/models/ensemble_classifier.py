"""
集成分类器模型 - Voting Ensemble & XGBoost

提供两种集成方案：
  1. VotingEnsembleClassifier - Soft Voting: RandomForest + PCA+SVM + XGBoost
  2. XGBoostClassifier - 单模型 XGBoost

通过集成多个异质模型，利用投票机制进一步提升泛化能力。
"""

import numpy as np
import time
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class XGBoostClassifier:
    """XGBoost 分类器"""

    def __init__(self, n_estimators=200, max_depth=6, learning_rate=0.1,
                 subsample=0.8, colsample_bytree=0.8, random_state=42,
                 use_gpu=True):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.random_state = random_state
        self.use_gpu = use_gpu
        self.training_time = None
        self.model = None

    def train(self, X_train, y_train):
        """训练 XGBoost 模型"""
        import xgboost as xgb

        params = {
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'learning_rate': self.learning_rate,
            'subsample': self.subsample,
            'colsample_bytree': self.colsample_bytree,
            'random_state': self.random_state,
            'verbosity': 0,
            'n_jobs': -1,
        }

        # 尝试使用 GPU（如果可用）
        if self.use_gpu:
            try:
                params['device'] = 'cuda'
                # 测试 GPU 是否可用
                _ = xgb.XGBClassifier(**params, eval_metric='mlogloss')
            except Exception:
                params.pop('device', None)
                print("  GPU not available, using CPU")

        self.model = xgb.XGBClassifier(**params, eval_metric='mlogloss')

        print(f"Training XGBoost:"
              f"  n_estimators={self.n_estimators}"
              f", max_depth={self.max_depth}"
              f", learning_rate={self.learning_rate}"
              f", subsample={self.subsample}"
              f", colsample_bytree={self.colsample_bytree}")

        start = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start
        print(f"Training completed in {self.training_time:.2f}s")
        return self

    def predict(self, X):
        """预测"""
        return self.model.predict(X)

    def evaluate(self, X_val, y_val):
        """评估模型"""
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val)
        }


class VotingEnsembleClassifier:
    """
    Voting Ensemble 分类器

    集成策略：Soft Voting
      - RandomForest (n_estimators=200)
      - PCA + SVM (C=10, gamma='scale')
      - XGBoost (n_estimators=200)

    前置 PCA 降维（保留 95% 方差），统一特征空间供 SVM 使用。
    RF 和 XGBoost 使用原始特征，SVM 使用 PCA 降维后特征。
    """

    def __init__(self, rf_n_estimators=200, svm_C=10, svm_gamma='scale',
                 xgb_n_estimators=200, xgb_max_depth=6,
                 pca_components=0.95, random_state=42):
        self.rf_n_estimators = rf_n_estimators
        self.svm_C = svm_C
        self.svm_gamma = svm_gamma
        self.xgb_n_estimators = xgb_n_estimators
        self.xgb_max_depth = xgb_max_depth
        self.pca_components = pca_components
        self.random_state = random_state
        self.training_time = None
        self.model = None

        # 构建 PCA 预处理器（供 SVM 使用）
        self.pca = PCA(n_components=pca_components, random_state=random_state)

    def _build_ensemble(self, n_classes):
        """构建 Voting Ensemble"""
        import xgboost as xgb

        # 个体学习器
        estimators = [
            ('rf', RandomForestClassifier(
                n_estimators=self.rf_n_estimators,
                random_state=self.random_state,
                n_jobs=-1
            )),
            ('svm', Pipeline([
                ('pca', self.pca),
                ('svc', SVC(
                    C=self.svm_C,
                    gamma=self.svm_gamma,
                    kernel='rbf',
                    probability=True,
                    random_state=self.random_state,
                    cache_size=1000
                ))
            ])),
            ('xgb', xgb.XGBClassifier(
                n_estimators=self.xgb_n_estimators,
                max_depth=self.xgb_max_depth,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=self.random_state,
                verbosity=0,
                n_jobs=-1,
                eval_metric='mlogloss'
            ))
        ]

        # Soft Voting（需要所有估计器支持 predict_proba）
        self.model = VotingClassifier(
            estimators=estimators,
            voting='soft',
            n_jobs=-1
        )

    def train(self, X_train, y_train):
        """训练集成模型"""
        n_classes = len(np.unique(y_train))
        self._build_ensemble(n_classes)

        print("=" * 50)
        print("Voting Ensemble Classifier")
        print("=" * 50)
        print(f"  RandomForest: n_estimators={self.rf_n_estimators}")
        print(f"  PCA+SVM: C={self.svm_C}, gamma={self.svm_gamma}, "
              f"pca_components={self.pca_components}")
        print(f"  XGBoost: n_estimators={self.xgb_n_estimators}, "
              f"max_depth={self.xgb_max_depth}")
        print(f"  Voting: soft")
        print("Training Ensemble...")

        start = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start
        print(f"Training completed in {self.training_time:.2f}s")
        return self

    def predict(self, X):
        """预测"""
        return self.model.predict(X)

    def evaluate(self, X_val, y_val):
        """评估模型"""
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val)
        }