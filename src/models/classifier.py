"""分类器模型 - 随机森林 + HOG 特征（优化版）"""

import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


class RandomForestClassifierModel:
    """随机森林分类器，支持网格搜索超参数调优"""

    def __init__(self, use_grid_search=False, random_state=42, n_jobs=-1):
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.use_grid_search = use_grid_search
        self.model = None
        self.best_params_ = None
        self.training_time = None

        # 默认参数（经优化后的高性能配置）
        self.default_params = {
            'n_estimators': 250,
            'max_depth': 20,
            'min_samples_split': 4,
            'min_samples_leaf': 2,
            'max_features': 'sqrt',
            'bootstrap': True,
            'random_state': random_state,
            'n_jobs': n_jobs,
            'verbose': 0
        }

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """训练模型"""
        print(f"Training Random Forest Classifier...")
        start = time.time()

        params = self.default_params.copy()
        self.model = RandomForestClassifier(**params)
        self.model.fit(X_train, y_train)
        self.best_params_ = params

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

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val),
            'best_params': self.best_params_
        }
