"""
基于 HOG 局部梯度特征 + PCA 降维 + XGBoost 的模型
"""

import numpy as np
import time
import warnings
from pathlib import Path

from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import xgboost as xgb

try:
    from skimage.feature import hog as hog_feature
    from skimage import exposure
    HOG_AVAILABLE = True
except ImportError:
    HOG_AVAILABLE = False
    warnings.warn("skimage not available, HOG features will use a simplified fallback.")


def extract_hog_features(X, pixels_per_cell=(4, 4), cells_per_block=(2, 2), orientations=9):
    """
    从图像像素数组中提取 HOG 特征
    X: shape (n_samples, 784) 归一化到 [0,1]
    """
    n_samples = X.shape[0]
    hog_features = []

    for i in range(n_samples):
        img = X[i].reshape(28, 28)
        if HOG_AVAILABLE:
            fd = hog_feature(
                img,
                orientations=orientations,
                pixels_per_cell=pixels_per_cell,
                cells_per_block=cells_per_block,
                block_norm='L2-Hys',
                feature_vector=True
            )
        else:
            # 简化 fallback: 用 Sobel 梯度直方图
            from scipy.ndimage import sobel
            gx = sobel(img, axis=1)
            gy = sobel(img, axis=0)
            magnitude = np.sqrt(gx**2 + gy**2)
            angle = np.arctan2(gy, gx) % (2 * np.pi)
            # 简单分 9 个方向的梯度直方图
            bins = np.linspace(0, 2*np.pi, orientations+1)
            hist = np.histogram(angle, bins=bins, weights=magnitude)[0]
            hist = hist / (np.linalg.norm(hist) + 1e-8)
            fd = hist
        hog_features.append(fd)

    return np.array(hog_features, dtype=np.float32)


class HOGPCAXGBoostModel:
    """
    HOG 特征 + PCA 降维原始像素 + 特征融合 + XGBoost 分类器

    流程:
      1. 从原始 784 像素提取 HOG 特征 (梯度结构)
      2. 对原始像素做 PCA 降维 (去噪+压缩)
      3. 拼接 HOG + PCA 特征形成增强表示
      4. XGBoost 训练 (早停 + 交叉验证)
    """

    def __init__(
        self,
        # HOG 参数
        hog_orientations=9,
        hog_pixels_per_cell=(4, 4),
        hog_cells_per_block=(2, 2),
        # PCA 参数
        pca_n_components=64,
        # XGBoost 参数
        xgb_params=None,
        use_early_stopping=True,
        early_stopping_rounds=20,
        cv_folds=5,
        random_state=42,
        n_jobs=-1,
    ):
        self.hog_orientations = hog_orientations
        self.hog_pixels_per_cell = hog_pixels_per_cell
        self.hog_cells_per_block = hog_cells_per_block
        self.pca_n_components = pca_n_components
        self.use_early_stopping = use_early_stopping
        self.early_stopping_rounds = early_stopping_rounds
        self.cv_folds = cv_folds
        self.random_state = random_state
        self.n_jobs = n_jobs

        # XGBoost 默认参数（针对 MNIST 调优）
        self.xgb_params = xgb_params or {
            'objective': 'multi:softprob',
            'num_class': 10,
            'max_depth': 8,
            'learning_rate': 0.1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'min_child_weight': 1,
            'gamma': 0.1,
            'reg_lambda': 1.0,
            'reg_alpha': 0.0,
            'eval_metric': 'mlogloss',
            'seed': random_state,
            'n_jobs': n_jobs if n_jobs > 0 else 1,
        }

        self.pca = None
        self.model = None
        self.booster = None
        self.training_time = None
        self.cv_scores = None
        self.hog_dim = None
        self.total_feature_dim = None
        self._fitted = False

    @property
    def name(self):
        return "HOG+PCA+XGBoost"

    def _compute_hog_dim(self):
        """计算 HOG 特征维度（无需真实数据）
        scikit-image HOG 对每个 block 内部的所有 cell 的 orientation 直方图做拼接。
        公式: orientations * n_blocks_y * n_blocks_x * cells_per_block[0] * cells_per_block[1]
        28x28, pixels_per_cell=(4,4) => 7x7 cells
        cells_per_block=(2,2) => 6x6 blocks, 每个 block 有 2*2=4 cells
        => 9 * 6 * 6 * 2 * 2 = 1296
        """
        n_cells_y = 28 // self.hog_pixels_per_cell[0]  # 7
        n_cells_x = 28 // self.hog_pixels_per_cell[1]  # 7
        n_blocks_y = n_cells_y - self.hog_cells_per_block[0] + 1  # 6
        n_blocks_x = n_cells_x - self.hog_cells_per_block[1] + 1  # 6
        cells_per_block = self.hog_cells_per_block[0] * self.hog_cells_per_block[1]  # 4
        return self.hog_orientations * n_blocks_y * n_blocks_x * cells_per_block

    def extract_features(self, X):
        """
        对数据 X 提取 HOG 特征 + PCA 降维原始像素
        返回融合后的特征矩阵
        """
        # 1. HOG 特征
        hog_feats = extract_hog_features(
            X,
            pixels_per_cell=self.hog_pixels_per_cell,
            cells_per_block=self.hog_cells_per_block,
            orientations=self.hog_orientations
        )

        # 2. PCA 降维原始像素
        if self.pca is None:
            raise ValueError("PCA not fitted. Call fit() or train() first.")

        pca_feats = self.pca.transform(X)

        # 3. 融合
        combined = np.hstack([hog_feats, pca_feats])
        return combined

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        训练模型
        如果提供了 X_val / y_val，则使用 early stopping
        """
        print("=" * 60)
        print(f"Training {self.name}")
        print("=" * 60)

        start = time.time()

        # 计算 HOG 维度
        self.hog_dim = self._compute_hog_dim()
        print(f"  HOG feature dim: {self.hog_dim}")
        print(f"  PCA n_components: {self.pca_n_components}")

        # 拟合 PCA
        print("  Fitting PCA on raw pixels...")
        self.pca = PCA(
            n_components=self.pca_n_components,
            random_state=self.random_state,
            whiten=True
        )
        self.pca.fit(X_train)
        explained_var = sum(self.pca.explained_variance_ratio_) * 100
        print(f"  PCA explained variance: {explained_var:.2f}%")

        # 提取训练集特征
        print("  Extracting features (HOG + PCA)...")
        hog_train = extract_hog_features(
            X_train,
            pixels_per_cell=self.hog_pixels_per_cell,
            cells_per_block=self.hog_cells_per_block,
            orientations=self.hog_orientations
        )
        pca_train = self.pca.transform(X_train)
        X_train_feat = np.hstack([hog_train, pca_train])
        self.total_feature_dim = X_train_feat.shape[1]
        print(f"  Total feature dim: {self.total_feature_dim}")

        # XGBoost 训练
        print("  Training XGBoost...")

        if X_val is not None and y_val is not None and self.use_early_stopping:
            # 使用验证集 + early stopping
            hog_val = extract_hog_features(
                X_val,
                pixels_per_cell=self.hog_pixels_per_cell,
                cells_per_block=self.hog_cells_per_block,
                orientations=self.hog_orientations
            )
            pca_val = self.pca.transform(X_val)
            X_val_feat = np.hstack([hog_val, pca_val])

            dtrain = xgb.DMatrix(X_train_feat, label=y_train)
            dval = xgb.DMatrix(X_val_feat, label=y_val)

            evals = [(dtrain, 'train'), (dval, 'eval')]
            self.booster = xgb.train(
                self.xgb_params,
                dtrain,
                num_boost_round=1000,
                evals=evals,
                early_stopping_rounds=self.early_stopping_rounds,
                verbose_eval=50
            )
            best_iter = self.booster.best_iteration + 1 if self.booster.best_iteration else 1000
            print(f"  Early stopping at round: {best_iter}")
        else:
            # 仅使用训练集，配合交叉验证
            dtrain = xgb.DMatrix(X_train_feat, label=y_train)
            self.booster = xgb.train(
                self.xgb_params,
                dtrain,
                num_boost_round=500,
                evals=[(dtrain, 'train')],
                verbose_eval=100
            )

        # 包装 sklearn 接口
        self.model = self._wrap_sklearn()

        # 交叉验证评估
        if self.cv_folds > 1:
            print(f"\n  Performing {self.cv_folds}-fold cross-validation...")
            # 过滤掉会在 XGBClassifier 构造函数中冲突的 key
            skip_keys = {'n_jobs', 'eval_metric', 'num_class', 'objective', 'seed'}
            xgb_sk = xgb.XGBClassifier(
                **{k: v for k, v in self.xgb_params.items() if k not in skip_keys},
                n_jobs=self.n_jobs,
                n_estimators=500,
                use_label_encoder=False,
                eval_metric='mlogloss',
                objective='multi:softprob',
                num_class=10,
                verbosity=0,
                random_state=self.random_state,
            )
            cv = StratifiedKFold(
                n_splits=min(self.cv_folds, np.bincount(y_train).min()),
                shuffle=True,
                random_state=self.random_state
            )
            scores = cross_val_score(xgb_sk, X_train_feat, y_train, cv=cv, scoring='accuracy')
            self.cv_scores = scores
            print(f"  CV Accuracy: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")

        self.training_time = time.time() - start
        print(f"\n  Training completed in {self.training_time:.2f}s")
        self._fitted = True
        return self

    def _wrap_sklearn(self):
        """将 XGBoost booster 包装为 sklearn-like 接口"""
        class XGBWrapper:
            def __init__(self, booster, xgb_params):
                self.booster = booster
                self.xgb_params = xgb_params

            def predict(self, X):
                dmat = xgb.DMatrix(X)
                pred_probs = self.booster.predict(dmat)
                return np.argmax(pred_probs, axis=1)

            def predict_proba(self, X):
                dmat = xgb.DMatrix(X)
                return self.booster.predict(dmat)

        return XGBWrapper(self.booster, self.xgb_params)

    def predict(self, X):
        """预测 (输入应为原始像素)"""
        if not self._fitted:
            raise RuntimeError("Model not trained yet. Call train() first.")
        X_feat = self.extract_features(X)
        return self.model.predict(X_feat)

    def predict_proba(self, X):
        """预测概率"""
        if not self._fitted:
            raise RuntimeError("Model not trained yet. Call train() first.")
        X_feat = self.extract_features(X)
        return self.model.predict_proba(X_feat)

    def evaluate(self, X_val, y_val):
        """评估模型"""
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred, digits=4),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val),
            'model_name': self.name,
            'feature_dim': self.total_feature_dim,
            'training_time': self.training_time,
            'cv_scores': self.cv_scores,
        }


# 保留原始 RandomForest 的兼容性
class ImprovedRandomForestModel:
    """
    改进版 RandomForest + HOG + PCA（作为对比 Baseline）
    """
    def __init__(self, n_estimators=200, pca_n_components=64, random_state=42, n_jobs=-1):
        self.n_estimators = n_estimators
        self.pca_n_components = pca_n_components
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.pca = None
        self.model = None
        self.training_time = None

    @property
    def name(self):
        return "RF+HOG+PCA"

    def extract_features(self, X):
        if self.pca is None:
            raise ValueError("PCA not fitted.")
        hog_feats = extract_hog_features(X)
        pca_feats = self.pca.transform(X)
        return np.hstack([hog_feats, pca_feats])

    def train(self, X_train, y_train):
        from sklearn.ensemble import RandomForestClassifier
        start = time.time()
        print(f"Training {self.name} (n_estimators={self.n_estimators})...")
        self.pca = PCA(n_components=self.pca_n_components, random_state=self.random_state, whiten=True)
        self.pca.fit(X_train)
        X_feat = self.extract_features(X_train)
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=self.random_state,
            n_jobs=self.n_jobs
        )
        self.model.fit(X_feat, y_train)
        self.training_time = time.time() - start
        print(f"Training completed in {self.training_time:.2f}s")
        return self

    def predict(self, X):
        return self.model.predict(self.extract_features(X))

    def evaluate(self, X_val, y_val):
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred, digits=4),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val),
            'model_name': self.name,
            'training_time': self.training_time,
        }