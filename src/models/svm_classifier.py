"""
PCA降维 + RBF核SVM分类器

方案说明：
- 使用主成分分析（PCA）对784维原始像素进行降维，保留95%方差（降至50~200维），
  以去除噪声、加速训练并提升精度。
- 采用支持向量机（SVM）替代随机森林模型，RBF核函数。
- 配合超参数调优（C=10, gamma='scale'），预期准确率可达97.5%~98.5%。
- 该方案代表"单模型极致优化"路径，模型结构简洁且与原Random Forest差异显著。
"""

import numpy as np
import time
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline


class PCASVMClassifier:
    """
    PCA降维 + RBF核SVM分类器

    使用Pipeline将PCA和SVM组合为一个整体，确保降维和分类流程一致。
    """

    def __init__(self, n_components=0.95, C=10, gamma='scale',
                 kernel='rbf', random_state=42):
        """
        Parameters
        ----------
        n_components : float or int
            PCA保留的方差比例（float）或主成分个数（int）。
            默认0.95表示保留95%方差，通常降至50~200维。
        C : float
            SVM正则化参数，默认10。
        gamma : str or float
            RBF核参数，默认'scale'（即1/(n_features * X.var())）。
        kernel : str
            核函数类型，默认'rbf'。
        random_state : int
            随机种子。
        """
        self.n_components = n_components
        self.C = C
        self.gamma = gamma
        self.kernel = kernel
        self.random_state = random_state

        # 构建Pipeline: PCA -> SVM
        self.pipeline = Pipeline([
            ('pca', PCA(n_components=n_components, random_state=random_state)),
            ('svm', SVC(
                C=C,
                gamma=gamma,
                kernel=kernel,
                random_state=random_state,
                cache_size=1000  # 缓存大小(MB)，加速训练
            ))
        ])

        self.training_time = None

    def train(self, X_train, y_train):
        """训练模型"""
        n_features = X_train.shape[1]
        print("=" * 50)
        print("PCA + RBF SVM Classifier")
        print("=" * 50)
        print(f"PCA: retain {self.n_components * 100:.0f}% variance "
              f"(input dim: {n_features})")
        print(f"SVM: kernel={self.kernel}, C={self.C}, gamma={self.gamma}")
        print("Training PCA + SVM...")

        start = time.time()
        self.pipeline.fit(X_train, y_train)
        self.training_time = time.time() - start

        # 实际保留的主成分数
        pca = self.pipeline.named_steps['pca']
        actual_dims = pca.n_components_
        print(f"PCA reduced to {actual_dims} dimensions "
              f"(from {n_features})")
        print(f"Training completed in {self.training_time:.2f}s")
        return self

    def predict(self, X):
        """预测"""
        return self.pipeline.predict(X)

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