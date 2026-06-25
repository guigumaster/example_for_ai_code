"""
分类器模型 - Random Forest

支持超参数调优：
  - n_estimators: 树数量（默认 200）
  - max_depth: 最大深度
  - min_samples_split: 内部节点最小样本数
  - min_samples_leaf: 叶节点最小样本数
  - max_features: 最大特征比例
"""

import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class RandomForestClassifierModel:
    """随机森林分类器（支持超参数调优）"""

    def __init__(self, n_estimators=200, max_depth=None,
                 min_samples_split=2, min_samples_leaf=1,
                 max_features='sqrt', random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            random_state=random_state,
            n_jobs=-1
        )
        self.training_time = None

    def train(self, X_train, y_train):
        """训练模型"""
        print(f"Training Random Forest:"
              f"  n_estimators={self.n_estimators}"
              f", max_depth={self.max_depth}"
              f", min_samples_split={self.min_samples_split}"
              f", min_samples_leaf={self.min_samples_leaf}"
              f", max_features={self.max_features}")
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

    def get_feature_importance(self):
        """获取特征重要性"""
        if hasattr(self.model, 'feature_importances_'):
            return self.model.feature_importances_
        return None
