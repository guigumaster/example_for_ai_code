"""
HOG 特征工程 + PCA 降维 + LightGBM 梯度提升模型（优化版本）

改进方案：
  1. HOG（Histogram of Oriented Gradients）提取结构化边缘/梯度特征
  2. PCA 降维去除 HOG 特征冗余信息，加速训练并抑制过拟合
  3. LightGBM 梯度提升树，训练更快、准确率更高
  4. 并行 HOG 提取加速特征工程
  5. 模型序列化支持
"""

import time
import pickle
import numpy as np
import lightgbm as lgb
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from skimage.feature import hog
from joblib import Parallel, delayed


def _extract_hog_single(image, orientations=9, pixels_per_cell=(4, 4),
                        cells_per_block=(2, 2), block_norm='L2-Hys'):
    """对单张图像提取 HOG 特征（用于并行调用）"""
    return hog(
        image,
        orientations=orientations,
        pixels_per_cell=pixels_per_cell,
        cells_per_block=cells_per_block,
        block_norm=block_norm,
        visualize=False,
        feature_vector=True
    )


class HOGPCALightGBMModel:
    """HOG + PCA + LightGBM 分类器（优化版）"""

    def __init__(self,
                 hog_orientations=9,
                 hog_pixels_per_cell=(4, 4),
                 hog_cells_per_block=(2, 2),
                 pca_components=200,
                 lgb_n_estimators=500,
                 lgb_learning_rate=0.05,
                 lgb_num_leaves=47,
                 lgb_subsample=0.8,
                 lgb_colsample_bytree=0.8,
                 lgb_min_child_samples=20,
                 lgb_reg_alpha=0.1,
                 lgb_reg_lambda=0.1,
                 lgb_random_state=42,
                 lgb_verbosity=-1,
                 n_jobs=-1):
        """
        Parameters
        ----------
        hog_orientations : int
            HOG 梯度方向直方图 bin 数
        hog_pixels_per_cell : tuple (h, w)
            每个 cell 的像素大小
        hog_cells_per_block : tuple (h, w)
            每个 block 包含的 cell 数
        pca_components : int or float
            PCA 保留的主成分数（int）或方差比例（float）
        lgb_n_estimators : int
            LightGBM 最大迭代轮数
        lgb_learning_rate : float
            学习率
        lgb_num_leaves : int
            每棵树的叶子节点数
        lgb_subsample : float
            行采样比例
        lgb_colsample_bytree : float
            列采样比例
        lgb_min_child_samples : int
            叶子节点最小样本数（防止过拟合）
        lgb_reg_alpha : float
            L1 正则化系数
        lgb_reg_lambda : float
            L2 正则化系数
        lgb_random_state : int
            随机种子
        lgb_verbosity : int
            LightGBM 日志级别（-1 = 静默）
        n_jobs : int
            并行数（-1 表示使用所有 CPU 核心）
        """
        self.hog_orientations = hog_orientations
        self.hog_pixels_per_cell = hog_pixels_per_cell
        self.hog_cells_per_block = hog_cells_per_block
        self.pca_components = pca_components
        self.lgb_n_estimators = lgb_n_estimators
        self.lgb_learning_rate = lgb_learning_rate
        self.lgb_num_leaves = lgb_num_leaves
        self.lgb_subsample = lgb_subsample
        self.lgb_colsample_bytree = lgb_colsample_bytree
        self.lgb_min_child_samples = lgb_min_child_samples
        self.lgb_reg_alpha = lgb_reg_alpha
        self.lgb_reg_lambda = lgb_reg_lambda
        self.lgb_random_state = lgb_random_state
        self.lgb_verbosity = lgb_verbosity
        self.n_jobs = n_jobs

        self.pca = None
        self.model = None
        self.hog_feature_dim = None
        self.pca_feature_dim = None
        self.feature_time = None
        self.training_time = None

    def _extract_hog_features_parallel(self, images):
        """
        对一批 28x28 图像并行提取 HOG 特征，大幅加速。

        Parameters
        ----------
        images : np.ndarray, shape (n, 28, 28)
            灰度图像，值域 [0, 1]

        Returns
        -------
        features : np.ndarray, shape (n, hog_feature_dim)
        """
        n_jobs = self.n_jobs
        # 小批量时退化为串行，避免并行开销
        if len(images) < 500:
            n_jobs = 1

        hog_features = Parallel(n_jobs=n_jobs)(
            delayed(_extract_hog_single)(
                images[i],
                orientations=self.hog_orientations,
                pixels_per_cell=self.hog_pixels_per_cell,
                cells_per_block=self.hog_cells_per_block
            )
            for i in range(len(images))
        )
        return np.array(hog_features, dtype=np.float64)

    def _feature_pipeline(self, X_train, X_val, fit_pca=True):
        """
        HOG 提取 + PCA 降维。

        Parameters
        ----------
        X_train : np.ndarray, shape (n_train, 28, 28)
        X_val : np.ndarray, shape (n_val, 28, 28)
        fit_pca : bool
            是否在训练集上拟合 PCA（训练阶段=True，验证/测试阶段=False）

        Returns
        -------
        X_train_pca, X_val_pca : 降维后的特征矩阵
        """
        # ---- 1. HOG 特征提取（并行） ----
        t0 = time.time()
        print("  Extracting HOG features (parallel)...", end=' ', flush=True)
        X_train_hog = self._extract_hog_features_parallel(X_train)
        X_val_hog = self._extract_hog_features_parallel(X_val)
        self.hog_feature_dim = X_train_hog.shape[1]
        self.feature_time = time.time() - t0

        print(f"dim={self.hog_feature_dim}, time={self.feature_time:.2f}s")

        # ---- 2. PCA 降维 ----
        t1 = time.time()
        if fit_pca:
            self.pca = PCA(n_components=self.pca_components,
                           random_state=self.lgb_random_state)
            X_train_pca = self.pca.fit_transform(X_train_hog)
        else:
            X_train_pca = self.pca.transform(X_train_hog)

        X_val_pca = self.pca.transform(X_val_hog)
        self.pca_feature_dim = X_train_pca.shape[1]
        pca_time = time.time() - t1

        var_ratio = self.pca.explained_variance_ratio_.sum()
        print(f"  PCA: {self.pca_feature_dim} components "
              f"(explained variance: {var_ratio:.4f}) [{pca_time:.2f}s]")

        return X_train_pca, X_val_pca

    def train(self, X_train, y_train, X_val=None, y_val=None):
        """
        训练模型：HOG → PCA → LightGBM

        Parameters
        ----------
        X_train : np.ndarray, shape (n_train, 28, 28)
        y_train : np.ndarray, shape (n_train,)
        X_val : np.ndarray, optional
            用于训练过程中的 early stopping
        y_val : np.ndarray, optional
        """
        print("=" * 50)
        print("HOG Feature Extraction + PCA + LightGBM (Optimized)")
        print("=" * 50)
        print(f"HOG: orientations={self.hog_orientations}, "
              f"pixels_per_cell={self.hog_pixels_per_cell}, "
              f"cells_per_block={self.hog_cells_per_block}")
        print(f"PCA components: {self.pca_components}")
        print(f"LightGBM: n_estimators={self.lgb_n_estimators}, "
              f"learning_rate={self.lgb_learning_rate}, "
              f"num_leaves={self.lgb_num_leaves}")
        print()

        # ---- 特征工程 ----
        print("[Step 1/3] Feature engineering (HOG + PCA)...")
        X_train_feat, X_val_feat = self._feature_pipeline(X_train, X_val,
                                                           fit_pca=True)

        # ---- LightGBM 训练 ----
        print(f"\n[Step 2/3] Training LightGBM...")
        eval_set = [(X_train_feat, y_train), (X_val_feat, y_val)]

        self.model = lgb.LGBMClassifier(
            n_estimators=self.lgb_n_estimators,
            learning_rate=self.lgb_learning_rate,
            num_leaves=self.lgb_num_leaves,
            subsample=self.lgb_subsample,
            colsample_bytree=self.lgb_colsample_bytree,
            min_child_samples=self.lgb_min_child_samples,
            reg_alpha=self.lgb_reg_alpha,
            reg_lambda=self.lgb_reg_lambda,
            random_state=self.lgb_random_state,
            verbosity=self.lgb_verbosity,
            n_jobs=self.n_jobs,
        )

        t0 = time.time()
        self.model.fit(
            X_train_feat, y_train,
            eval_set=eval_set,
            eval_metric='multi_logloss',
            callbacks=[
                lgb.early_stopping(stopping_rounds=30, verbose=False),
                lgb.log_evaluation(period=0)
            ]
        )
        self.training_time = time.time() - t0

        best_iter = self.model.best_iteration_
        best_score = self.model.best_score_['valid_1']['multi_logloss']
        print(f"  [Step 3/3] Training done: {self.training_time:.2f}s, "
              f"best_iter={best_iter}, logloss={best_score:.4f}")

        return self

    def predict(self, X):
        """对图像进行预测。"""
        X_hog = self._extract_hog_features_parallel(X)
        X_pca = self.pca.transform(X_hog)
        return self.model.predict(X_pca)

    def predict_proba(self, X):
        """返回类概率"""
        X_hog = self._extract_hog_features_parallel(X)
        X_pca = self.pca.transform(X_hog)
        return self.model.predict_proba(X_pca)

    def evaluate(self, X_val, y_val):
        """
        在验证集上评估模型。

        Returns
        -------
        dict
        """
        y_pred = self.predict(X_val)
        acc = accuracy_score(y_val, y_pred)

        return {
            'accuracy': acc,
            'accuracy_pct': acc * 100,
            'classification_report': classification_report(y_val, y_pred),
            'confusion_matrix': confusion_matrix(y_val, y_pred),
            'n_samples': len(y_val),
            'training_time': self.training_time,
            'feature_time': self.feature_time,
            'hog_feature_dim': self.hog_feature_dim,
            'pca_feature_dim': self.pca_feature_dim,
        }

    def save_model(self, save_dir='models'):
        """
        保存训练好的模型（PCA + LightGBM）到磁盘。

        Parameters
        ----------
        save_dir : str
            保存目录
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        # 保存完整模型
        model_path = save_dir / 'hog_lgb_model.pkl'
        with open(model_path, 'wb') as f:
            pickle.dump(self, f)

        # 保存 LightGBM  booster（便于 lightgbm 原生加载）
        booster_path = save_dir / 'hog_lgb_booster.txt'
        if self.model is not None:
            self.model.booster_.save_model(str(booster_path))

        print(f"  Model saved to {model_path}")
        print(f"  Booster saved to {booster_path}")

        return str(model_path)

    @classmethod
    def load_model(cls, model_path):
        """从磁盘加载完整模型"""
        with open(model_path, 'rb') as f:
            return pickle.load(f)