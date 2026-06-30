"""分类器模型"""

import numpy as np
import time
import pickle
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score


class RandomForestClassifierModel:
    """随机森林分类器"""

    def __init__(self, n_estimators=100, random_state=42):
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.model = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1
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