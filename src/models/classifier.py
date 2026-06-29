"""
分类器模型 - 增强版
支持：原始 RF、数据增强对比、特征重要性归因、HOG 特征融合、PCA 降维、GridSearch 超参数调优
"""

import time
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler

try:
    from skimage.feature import hog
    _HOG_AVAILABLE = True
except ImportError:
    _HOG_AVAILABLE = False
    print("[WARNING] scikit-image not installed, HOG feature extraction disabled.")


class RandomForestClassifierModel:
    """随机森林分类器（增强版）"""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split=2,
                 min_samples_leaf=1, max_features='sqrt', random_state=42,
                 class_weight='balanced', n_jobs=-1):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state
        self.class_weight = class_weight
        self.n_jobs = n_jobs
        self.model = None
        self.training_time = None
        self.feature_importances_ = None
        self.pca = None
        self.scaler = None
        self.hog_params = None
        self.selected_features_ = None
        self.best_params_ = None

    def _build_model(self):
        """构建 Random Forest 模型"""
        return RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.random_state,
            class_weight=self.class_weight,
            n_jobs=self.n_jobs,
        )

    # ───────────────────────── Basic Training ─────────────────────────

    def train(self, X_train, y_train):
        """训练基础模型"""
        print(f"Training Random Forest (n_estimators={self.n_estimators})...")
        self.model = self._build_model()
        start = time.time()
        self.model.fit(X_train, y_train)
        self.training_time = time.time() - start
        self.feature_importances_ = self.model.feature_importances_
        print(f"Training completed in {self.training_time:.2f}s")
        return self

    def predict(self, X):
        """预测"""
        if self.model is None:
            raise RuntimeError("Model not trained yet.")
        return self.model.predict(X)

    def evaluate(self, X_val, y_val):
        """评估模型（返回兼容旧版的结果字典）"""
        from src.utils.metrics import compute_full_metrics
        y_pred = self.predict(X_val)
        return compute_full_metrics(y_val, y_pred, training_time=self.training_time,
                                    feature_dim=X_val.shape[1])

    # ───────────────────────── HOG Feature Extraction ─────────────────────────

    @staticmethod
    def extract_hog_features(X, pixels_per_cell=(4, 4), cells_per_block=(2, 2),
                             orientations=9, visualize=False):
        """
        从平坦像素向量中提取 HOG 方向梯度直方图特征

        参数:
            X: 形状为 (N, 784) 的数组，或 (N, 28, 28)
            pixels_per_cell: HOG cell 大小
            cells_per_block: block 内 cell 数量
            orientations: 方向bin数量
            visualize: 是否返回可视化图像

        返回:
            hog_features: 形状为 (N, n_hog_features) 的数组
        """
        if not _HOG_AVAILABLE:
            raise ImportError("scikit-image is required for HOG features. "
                              "Install with: pip install scikit-image")

        if X.ndim == 2:
            # 从平坦向量重塑为图像
            images = X.reshape(-1, 28, 28)
        else:
            images = X

        hog_features_list = []
        for img in images:
            features = hog(
                img,
                orientations=orientations,
                pixels_per_cell=pixels_per_cell,
                cells_per_block=cells_per_block,
                block_norm='L2-Hys',
                visualize=False,
                feature_vector=True,
            )
            hog_features_list.append(features)

        return np.array(hog_features_list, dtype=np.float32)

    # ───────────────────────── PCA Dimensionality Reduction ─────────────────────────

    def apply_pca(self, X_train, X_val, n_components=0.95):
        """
        对原始像素特征进行 PCA 降维

        参数:
            X_train: 训练集特征
            X_val: 验证集特征
            n_components: 保留的主成分数量（整数）或方差比例（浮点数）

        返回:
            X_train_pca, X_val_pca
        """
        print(f"\n  Applying PCA (n_components={n_components})...")
        self.pca = PCA(n_components=n_components, random_state=self.random_state)
        X_train_pca = self.pca.fit_transform(X_train)
        X_val_pca = self.pca.transform(X_val)
        print(f"  PCA reduced dimension: {X_train.shape[1]} → {X_train_pca.shape[1]}")
        print(f"  Explained variance ratio: {self.pca.explained_variance_ratio_.sum():.4f}")
        return X_train_pca, X_val_pca

    # ───────────────────────── Feature Selection by Importance ─────────────────────────

    def select_features_by_importance(self, X_train, y_train, X_val, y_val,
                                      threshold=None, top_k=None):
        """
        使用 Random Forest 特征重要性进行特征选择

        参数:
            threshold: 重要性阈值（保留重要性 >= threshold 的特征）
            top_k: 保留最重要的 top_k 个特征（与 threshold 二选一）

        返回:
            X_train_sel, X_val_sel, selected_indices
        """
        print("\n" + "-" * 40)
        print("  Feature Selection via Importance Attribution")
        print("-" * 40)

        # 先训练一个临时模型获取特征重要性
        temp_model = RandomForestClassifier(
            n_estimators=100, random_state=self.random_state, n_jobs=self.n_jobs
        )
        temp_model.fit(X_train, y_train)
        importances = temp_model.feature_importances_

        if threshold is not None:
            selected = np.where(importances >= threshold)[0]
            print(f"  Using threshold={threshold:.6f}")
        elif top_k is not None:
            selected = np.argsort(importances)[::-1][:top_k]
            print(f"  Using top_k={top_k}")
        else:
            # 默认保留累积重要性达 95% 的特征
            sorted_idx = np.argsort(importances)[::-1]
            cumsum = np.cumsum(importances[sorted_idx])
            n_keep = int(np.searchsorted(cumsum, 0.95) + 1)
            selected = sorted_idx[:n_keep]
            print(f"  Auto-selected to keep 95% cumulative importance: {n_keep} features")

        self.selected_features_ = selected
        print(f"  Original dimension : {X_train.shape[1]}")
        print(f"  Selected dimension : {len(selected)}")
        print(f"  Reduction          : {(1 - len(selected)/X_train.shape[1])*100:.1f}%")

        return X_train[:, selected], X_val[:, selected], selected, importances

    # ───────────────────────── Grid Search Hyperparameter Tuning ─────────────────────────

    def grid_search(self, X_train, y_train, param_grid=None, cv=3, verbose=1):
        """
        超参数调优（分阶段减小搜索空间，避免耗时过长）

        阶段 1: 粗搜索 — 覆盖关键参数的大范围
        阶段 2: 精搜索 — 围绕最佳值精细调优

        参数:
            param_grid: 超参数搜索空间（dict）
            cv: 交叉验证折数
            verbose: 详细程度

        返回:
            最佳参数组合
        """
        if param_grid is None:
            # 精简搜索空间：核心参数 + 少量候选值
            # 原始 72 candidates → 现在 12 candidates
            param_grid = {
                'n_estimators': [200, 300],
                'max_depth': [None, 30],
                'min_samples_split': [2],
                'min_samples_leaf': [1, 2],
                'max_features': ['sqrt', 'log2'],
            }

        n_candidates = 1
        for v in param_grid.values():
            n_candidates *= len(v)
        total_fits = n_candidates * cv

        print(f"\n  Running GridSearchCV with {cv}-fold CV...")
        print(f"  Parameter grid: {param_grid}")
        print(f"  Candidates: {n_candidates}, Total fits: {total_fits}")

        if total_fits > 60:
            print(f"  [INFO] Large search space ({total_fits} fits). "
                  f"Using RandomizedSearchCV with n_iter={min(n_candidates, 20)}...")
            base_model = RandomForestClassifier(
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=1,
            )
            searcher = RandomizedSearchCV(
                base_model,
                param_distributions=param_grid,
                n_iter=min(n_candidates, 20),
                cv=cv,
                scoring='accuracy',
                n_jobs=self.n_jobs,
                verbose=verbose,
                random_state=self.random_state,
            )
        else:
            base_model = RandomForestClassifier(
                random_state=self.random_state,
                class_weight='balanced',
                n_jobs=1,
            )
            searcher = GridSearchCV(
                base_model,
                param_grid=param_grid,
                cv=cv,
                scoring='accuracy',
                n_jobs=self.n_jobs,
                verbose=verbose,
            )

        start = time.time()
        searcher.fit(X_train, y_train)
        search_time = time.time() - start

        print(f"\n  Search completed in {search_time:.2f}s")
        print(f"  Best parameters : {searcher.best_params_}")
        print(f"  Best CV accuracy: {searcher.best_score_:.4f} ({searcher.best_score_*100:.2f}%)")

        # 用最佳参数构建最终模型
        self.n_estimators = searcher.best_params_['n_estimators']
        self.max_depth = searcher.best_params_.get('max_depth', None)
        self.min_samples_split = searcher.best_params_.get('min_samples_split', 2)
        self.min_samples_leaf = searcher.best_params_.get('min_samples_leaf', 1)
        self.max_features = searcher.best_params_.get('max_features', 'sqrt')
        self.model = searcher.best_estimator_
        self.training_time = search_time
        self.best_params_ = searcher.best_params_

        return searcher.best_params_

    # ───────────────────────── Transform (for test inference) ────────────

    def transform_fused_features(self, X_raw):
        """
        对原始像素应用已拟合的 HOG+PCA 融合特征变换（不重新拟合）

        参数:
            X_raw: 原始像素数组 (N, 784)

        返回:
            X_fused: 融合特征数组 (N, hog_dim + pca_dim)
        """
        if self.pca is None:
            raise RuntimeError("Model has not had build_fused_features called yet. "
                               "Call build_fused_features first to fit PCA.")

        # 1. HOG 特征
        if _HOG_AVAILABLE:
            print("  [Transform] Extracting HOG features...")
            hog_feat = self.extract_hog_features(
                X_raw, pixels_per_cell=(4, 4), cells_per_block=(2, 2), orientations=9
            )
        else:
            hog_feat = X_raw

        # 2. PCA 变换（不重新拟合）
        print(f"  [Transform] Applying PCA transform (dim {X_raw.shape[1]} → {self.pca.n_components_})...")
        pca_feat = self.pca.transform(X_raw)

        # 3. 拼接
        X_fused = np.concatenate([hog_feat, pca_feat], axis=1)
        print(f"  [Transform] Fused feature dimension: {X_fused.shape[1]}")
        return X_fused

    # ───────────────────────── Model Persistence ─────────────────────────

    def save(self, filepath):
        """保存模型到磁盘"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump({
            'model': self.model,
            'pca': self.pca,
            'scaler': self.scaler,
            'selected_features_': self.selected_features_,
            'best_params_': self.best_params_,
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'min_samples_split': self.min_samples_split,
            'min_samples_leaf': self.min_samples_leaf,
            'max_features': self.max_features,
            'random_state': self.random_state,
        }, filepath)
        print(f"  [SAVED] Model → {filepath}")

    @staticmethod
    def load(filepath):
        """从磁盘加载模型"""
        data = joblib.load(filepath)
        obj = RandomForestClassifierModel(
            n_estimators=data['n_estimators'],
            max_depth=data['max_depth'],
            min_samples_split=data['min_samples_split'],
            min_samples_leaf=data['min_samples_leaf'],
            max_features=data['max_features'],
            random_state=data['random_state'],
        )
        obj.model = data['model']
        obj.pca = data['pca']
        obj.scaler = data['scaler']
        obj.selected_features_ = data['selected_features_']
        obj.best_params_ = data['best_params_']
        print(f"  [LOADED] Model from {filepath}")
        return obj

    # ───────────────────────── Feature Fusion Pipeline ─────────────────────────

    def build_fused_features(self, X_train_raw, X_val_raw):
        """
        构建融合特征：HOG + PCA降维后的原始像素

        参数:
            X_train_raw: 原始训练像素 (N, 784)
            X_val_raw: 原始验证像素 (N, 784)

        返回:
            X_train_fused, X_val_fused
        """
        print("\n" + "=" * 50)
        print("  Building Fused Features: HOG + PCA(Pixels)")
        print("=" * 50)

        # 1. HOG 特征
        if _HOG_AVAILABLE:
            print("\n  [1/3] Extracting HOG features...")
            X_train_hog = self.extract_hog_features(
                X_train_raw, pixels_per_cell=(4, 4), cells_per_block=(2, 2), orientations=9
            )
            X_val_hog = self.extract_hog_features(
                X_val_raw, pixels_per_cell=(4, 4), cells_per_block=(2, 2), orientations=9
            )
            print(f"         HOG feature dimension: {X_train_hog.shape[1]}")
        else:
            print("\n  [1/3] HOG disabled (scikit-image not available), using raw pixels.")
            X_train_hog = X_train_raw
            X_val_hog = X_val_raw

        # 2. PCA 降维原始像素
        print("\n  [2/3] Applying PCA on raw pixels...")
        X_train_pca, X_val_pca = self.apply_pca(X_train_raw, X_val_raw, n_components=0.95)

        # 3. 特征拼接
        print("\n  [3/3] Concatenating features...")
        X_train_fused = np.concatenate([X_train_hog, X_train_pca], axis=1)
        X_val_fused = np.concatenate([X_val_hog, X_val_pca], axis=1)
        print(f"         Fused feature dimension: {X_train_fused.shape[1]}")

        return X_train_fused, X_val_fused


__all__ = ['RandomForestClassifierModel']