"""分类器模型"""

import numpy as np
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


class RandomForestClassifierModel:
    """随机森林分类器"""

    def __init__(self, n_estimators=200, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, random_state=42, class_weight='balanced'):
        """
        Args:
            n_estimators: 树的数量，默认 200（比基线 100 更多，提升性能）
            max_depth: 树的最大深度，None 表示不限
            min_samples_split: 内部节点再划分所需最小样本数
            min_samples_leaf: 叶子节点最少样本数
            random_state: 随机种子
            class_weight: 类别权重，'balanced' 自动调整不均衡
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state
        self.class_weight = class_weight
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
            class_weight=class_weight,
            n_jobs=-1
        )
        self.training_time = None

    def train(self, X_train, y_train):
        """训练模型"""
        print(f"Training Random Forest (n_estimators={self.n_estimators}, "
              f"max_depth={self.max_depth}, min_samples_split={self.min_samples_split})...")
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

    def evaluate(self, X_val, y_val):
        """评估模型"""
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        f1_per_class = f1_score(y_val, y_pred, average=None)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'f1_per_class': f1_per_class,
            'classification_report': classification_report(y_val, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val)
        }

    def get_params(self):
        """获取模型参数"""
        return self.model.get_params()
