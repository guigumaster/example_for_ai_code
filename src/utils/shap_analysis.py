"""
SHAP 归因分析模块
提供全局和局部可解释性分析
"""

import numpy as np
import warnings
from pathlib import Path

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    warnings.warn("shap not installed. Install with: pip install shap")


class SHAPAnalyzer:
    """
    SHAP 归因分析器
    对训练好的模型进行全局/局部可解释性分析
    """

    def __init__(self, model, feature_extractor=None, output_dir=None):
        """
        Args:
            model: 训练好的模型 (需有 predict / predict_proba 方法)
            feature_extractor: 特征提取函数 (用于 HOG+PCA 等复合特征)
            output_dir: 输出目录 (保存图表)
        """
        self.model = model
        self.feature_extractor = feature_extractor
        self.output_dir = output_dir
        self.explainer = None
        self.shap_values = None

    def analyze_global(self, X_background, X_explain, max_samples=200):
        """
        全局归因分析
        Args:
            X_background: 背景数据集 (用于构建 explainer)
            X_explain: 待解释的数据 (用于计算 SHAP values)
            max_samples: 最大样本数 (控制计算量)
        Returns:
            dict: SHAP 分析结果
        """
        if not SHAP_AVAILABLE:
            return {"error": "shap not installed"}

        # 抽取特征
        if self.feature_extractor is not None:
            X_bg_feat = self.feature_extractor(X_background[:max_samples])
            X_exp_feat = self.feature_extractor(X_explain[:max_samples])
        else:
            X_bg_feat = X_background[:max_samples]
            X_exp_feat = X_explain[:max_samples]

        print(f"\n{'='*60}")
        print("SHAP Global Attribution Analysis")
        print(f"{'='*60}")

        # 使用 TreeExplainer (适用于 XGBoost / RandomForest)
        try:
            # 尝试获取 booster (XGBoost)
            if hasattr(self.model, 'booster'):
                self.explainer = shap.TreeExplainer(self.model.booster)
            elif hasattr(self.model, 'model') and hasattr(self.model.model, 'booster'):
                self.explainer = shap.TreeExplainer(self.model.model.booster)
            else:
                self.explainer = shap.TreeExplainer(self.model)
        except Exception as e:
            print(f"  TreeExplainer failed: {e}")
            # 回退到 KernelExplainer
            try:
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba if hasattr(self.model, 'predict_proba') else self.model.predict,
                    X_bg_feat
                )
            except Exception as e2:
                print(f"  KernelExplainer also failed: {e2}")
                return {"error": str(e2)}

        # 计算 SHAP values
        print(f"  Computing SHAP values on {len(X_exp_feat)} samples...")
        try:
            self.shap_values = self.explainer.shap_values(X_exp_feat)
        except Exception as e:
            print(f"  SHAP computation failed: {e}")
            return {"error": str(e)}

        # 全局特征重要性 (mean |SHAP|)
        # SHAP 版本兼容: 支持 list[ndarray], 3D ndarray (n_samples, n_features, n_classes), 2D ndarray
        if isinstance(self.shap_values, list):
            # 多分类: list of arrays, 每类 (n_samples, n_features)
            mean_abs_shap = np.mean([np.abs(sv).mean(axis=0) for sv in self.shap_values], axis=0)
        elif self.shap_values.ndim == 3:
            # SHAP 0.52+: 3D array (n_samples, n_features, n_classes)
            # 先对样本平均 -> (n_features, n_classes), 再对类别平均 -> (n_features,)
            mean_abs_shap = np.abs(self.shap_values).mean(axis=0).mean(axis=-1)
        else:
            # 2D array (n_samples, n_features)
            mean_abs_shap = np.abs(self.shap_values).mean(axis=0)

        # 确保是一维数组
        mean_abs_shap = np.asarray(mean_abs_shap).ravel()

        top_k = min(20, len(mean_abs_shap))
        top_indices = np.argsort(mean_abs_shap)[-top_k:][::-1]

        result = {
            "mean_abs_shap": mean_abs_shap,
            "top_features_indices": top_indices,
            "top_features_values": mean_abs_shap[top_indices].tolist(),
            "n_background": len(X_bg_feat),
            "n_explain": len(X_exp_feat),
            "shap_values": self.shap_values,
        }

        print(f"  Top-{top_k} feature importance (mean |SHAP|):")
        for i, idx in enumerate(top_indices):
            val = mean_abs_shap[idx]
            if np.ndim(val) == 0:
                print(f"    {i+1}. Feature {idx}: {float(val):.6f}")
            else:
                print(f"    {i+1}. Feature {idx}: {np.mean(val):.6f}")

        # 如果不指定 output_dir，也可以保存到当前目录
        save_dir = self.output_dir or Path.cwd() / "shap_output"
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt

            # 汇总图 - 兼容不同 SHAP 版本输出格式
            if isinstance(self.shap_values, list):
                class_idx = 0
                shap.summary_plot(
                    self.shap_values[class_idx],
                    X_exp_feat,
                    show=False,
                    max_display=20
                )
                plt.savefig(str(save_dir / "shap_summary_class0.png"), bbox_inches='tight', dpi=150)
                plt.close()
            elif self.shap_values.ndim == 3:
                # SHAP 0.52+: 3D array, 用第0类
                shap.summary_plot(
                    self.shap_values[..., 0],
                    X_exp_feat,
                    show=False,
                    max_display=20
                )
                plt.savefig(str(save_dir / "shap_summary_class0.png"), bbox_inches='tight', dpi=150)
                plt.close()
            else:
                shap.summary_plot(
                    self.shap_values,
                    X_exp_feat,
                    show=False,
                    max_display=20
                )
                plt.savefig(str(save_dir / "shap_summary.png"), bbox_inches='tight', dpi=150)
                plt.close()
            print(f"  SHAP summary plot saved to {save_dir}")
        except Exception as e:
            print(f"  SHAP plot save warning: {e}")

        return result

    def analyze_local(self, X_sample, sample_idx=0, label=None):
        """
        局部归因分析 (单个样本)
        Args:
            X_sample: 单个样本 (784 dims)
            sample_idx: 样本索引
            label: 真实标签
        Returns:
            dict: 局部归因结果
        """
        if not SHAP_AVAILABLE or self.shap_values is None:
            return {"error": "SHAP not available or not computed"}

        # 提取特征
        if self.feature_extractor is not None:
            X_feat = self.feature_extractor(X_sample.reshape(1, -1))
        else:
            X_feat = X_sample.reshape(1, -1)

        # 预测: 直接传入原始像素，模型内部处理特征提取
        if hasattr(self.model, 'predict'):
            pred = self.model.predict(X_sample.reshape(1, -1))[0]
        else:
            pred = -1

        result = {
            "sample_index": sample_idx,
            "true_label": label,
            "predicted_label": int(pred),
            "feature_values": X_feat.flatten(),
        }

        print(f"\n  --- Local Attribution for Sample {sample_idx} ---")
        print(f"  True label: {label}, Predicted: {int(pred)}")

        # 展示 top 特征 - 兼容不同 SHAP 版本输出格式
        sv = None
        if isinstance(self.shap_values, list):
            if label is not None and label < len(self.shap_values):
                sv = self.shap_values[label][sample_idx]
            else:
                sv = self.shap_values[int(pred)][sample_idx]
        elif hasattr(self.shap_values, 'ndim') and self.shap_values.ndim == 3:
            # SHAP 0.52+: (n_samples, n_features, n_classes)
            if label is not None and label < self.shap_values.shape[-1]:
                sv = self.shap_values[sample_idx, :, label]
            else:
                sv = self.shap_values[sample_idx, :, int(pred)]
        else:
            sv = self.shap_values[sample_idx]

        if sv is None:
            return result

        top_pos = np.argsort(sv)[-5:][::-1]
        top_neg = np.argsort(sv)[:5]

        print(f"  Top-5 positive contributors:")
        for idx in top_pos:
            print(f"    Feature {idx}: SHAP={sv[idx]:+.6f}, Value={X_feat[0, idx]:.4f}")

        print(f"  Top-5 negative contributors:")
        for idx in top_neg:
            print(f"    Feature {idx}: SHAP={sv[idx]:+.6f}, Value={X_feat[0, idx]:.4f}")

        result["local_shap"] = sv
        result["top_positive_indices"] = top_pos
        result["top_negative_indices"] = top_neg
        return result

    def analyze_error_samples(self, X_val, y_val, max_errors=10):
        """
        分析错误样本
        """
        print(f"\n{'='*60}")
        print("Error Sample Analysis")
        print(f"{'='*60}")

        # 预测: 直接传入原始像素，模型内部处理特征提取（避免重复提取）
        y_pred = self.model.predict(X_val)
        errors = np.where(y_pred != y_val)[0]

        print(f"  Total errors: {len(errors)} / {len(y_val)} ({len(errors)/len(y_val)*100:.2f}%)")

        # 按错误类型统计
        error_details = []
        for idx in errors[:max_errors]:
            true_lbl = y_val[idx]
            pred_lbl = y_pred[idx]
            error_details.append({
                "index": int(idx),
                "true": int(true_lbl),
                "predicted": int(pred_lbl),
            })

        # 统计混淆对
        confusion_pairs = {}
        for e in error_details:
            pair = (e["true"], e["predicted"])
            confusion_pairs[pair] = confusion_pairs.get(pair, 0) + 1

        print(f"  Top confusion pairs (first {max_errors} errors):")
        for pair, count in sorted(confusion_pairs.items(), key=lambda x: -x[1])[:10]:
            print(f"    True={pair[0]} -> Pred={pair[1]}: {count} samples")

        return {
            "n_errors": len(errors),
            "error_rate": len(errors) / len(y_val),
            "error_indices": errors[:max_errors],
            "error_details": error_details,
            "confusion_pairs": confusion_pairs,
        }