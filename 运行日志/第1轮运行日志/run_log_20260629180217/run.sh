#!/bin/bash
# ==============================================================
# XGBoost 多策略交叉验证 Stacking 集成学习方案 — 执行脚本
# 项目根目录（绝对路径）
# ==============================================================
set -e  # 遇到错误立即退出
set -o pipefail

PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/19f47ca1-7864-423d-b790-38f70f779742/example_for_ai_code/code/c67e6d7a-fda4-4b59-8575-00209f6f3b5b/example_for_ai_code"

cd "$PROJECT_ROOT"
echo "[INFO] Project root: $PROJECT_ROOT"
echo "[INFO] Start time:    $(date)"
echo ""

# ==============================================================
# 0. 环境准备 — 安装依赖
# ==============================================================
echo "=============================================================="
echo "[Step 0] Installing dependencies"
echo "=============================================================="
pip install -r "$PROJECT_ROOT/requirements.txt" 2>&1 | tail -5
echo "[INFO] Dependencies installed."
echo ""

# ==============================================================
# 1. 原始数据基线模型（RF-100, 784d）
#    目的：建立性能下限参考
# ==============================================================
echo "=============================================================="
echo "[Step 1] Baseline: Original Data (RF-100, 784d)"
echo "=============================================================="
python "$PROJECT_ROOT/train.py" --mode baseline 2>&1 | tee "$PROJECT_ROOT/run_log/log_baseline.txt"
echo "[INFO] Baseline training completed."
echo ""

# ==============================================================
# 2. 增强数据基线模型（RF-100, 784d）
#    目的：评估数据增强带来的效果
# ==============================================================
echo "=============================================================="
echo "[Step 2] Augmented Baseline (RF-100, 784d)"
echo "=============================================================="
python "$PROJECT_ROOT/train.py" --mode augmented 2>&1 | tee "$PROJECT_ROOT/run_log/log_augmented.txt"
echo "[INFO] Augmented baseline completed."
echo ""

# ==============================================================
# 3. 归因分析 + 特征选择 + 模型优化对比实验（原有 V2 方案）
#    目的：特征重要性归因分析，三种优化策略对比
# ==============================================================
echo "=============================================================="
echo "[Step 3] Attribution Analysis & Model Optimization (V2)"
echo "=============================================================="
python "$PROJECT_ROOT/train.py" --mode compare 2>&1 | tee "$PROJECT_ROOT/run_log/log_compare_v2.txt"
echo "[INFO] V2 comparison experiments completed."
echo ""

# ==============================================================
# 4. 合并数据优化模型（RF-200, 784d, combined data）
#    目的：训练最佳单一模型作为 baseline 对照
# ==============================================================
echo "=============================================================="
echo "[Step 4] Optimized RF Model (RF-200, Combined Data)"
echo "=============================================================="
python "$PROJECT_ROOT/train.py" --mode optimized 2>&1 | tee "$PROJECT_ROOT/run_log/log_optimized.txt"
echo "[INFO] Optimized RF model completed."
echo ""

# ==============================================================
# 5. XGBoost 多策略交叉验证 Stacking 集成模型（核心改进）
#    方案：
#      - Base: XGBoost + LightGBM + Random Forest
#      - CV:   5-fold OOF prediction
#      - Feat: 30 (probs) + 56 (spatial) = 86-dim meta
#      - Meta: Logistic Regression (L2)
# ==============================================================
echo "=============================================================="
echo "[Step 5] Stacking Ensemble (XGB+LGBM+RF -> LR)"
echo "  Mode: stacking"
echo "=============================================================="
python "$PROJECT_ROOT/train_stacking.py" --mode stacking --folds 5 --lr_C 1.0 2>&1 | tee "$PROJECT_ROOT/run_log/log_stacking.txt"
echo "[INFO] Stacking ensemble training completed."
echo ""

# ==============================================================
# 6. Stacking 完整对比实验（含基线对比 + 归因分析）
#    目的：与 RF baseline 进行同条件公平对比
# ==============================================================
echo "=============================================================="
echo "[Step 6] Stacking: Full Comparison with Baselines"
echo "  Mode: compare"
echo "=============================================================="
python "$PROJECT_ROOT/train_stacking.py" --mode compare --folds 5 --lr_C 1.0 2>&1 | tee "$PROJECT_ROOT/run_log/log_stacking_compare.txt"
echo "[INFO] Stacking comparison completed."
echo ""

# ==============================================================
# 7. Stacking 超参数搜索 + 模型优化
#    搜索范围：
#      - Meta learner C: [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
#      - CV folds:       [3, 5, 7, 10]
# ==============================================================
echo "=============================================================="
echo "[Step 7] Hyperparameter Search for Stacking"
echo "  Mode: optimize"
echo "=============================================================="
python "$PROJECT_ROOT/train_stacking.py" --mode optimize --folds 5 --lr_C 1.0 2>&1 | tee "$PROJECT_ROOT/run_log/log_stacking_optimize.txt"
echo "[INFO] Stacking hyperparameter search completed."
echo ""

# ==============================================================
# 8. 完整汇总实验（Baseline + Stacking + Hyperparam Search）
#    目的：一站式执行所有实验并生成最终对比报告
# ==============================================================
echo "=============================================================="
echo "[Step 8] Complete Pipeline: All Experiments"
echo "  Mode: compare_all"
echo "=============================================================="
python "$PROJECT_ROOT/train_stacking.py" --mode compare_all 2>&1 | tee "$PROJECT_ROOT/run_log/log_compare_all.txt"
echo "[INFO] Complete pipeline finished."
echo ""

# ==============================================================
# 9. 结果汇总
# ==============================================================
echo "=============================================================="
echo "[Summary] All experiments completed!"
echo "=============================================================="
echo ""
echo "Output directories:"
echo "  - General outputs:   $PROJECT_ROOT/outputs/"
echo "  - Heatmaps:          $PROJECT_ROOT/outputs/heatmaps/"
echo "  - Stacking results:  $PROJECT_ROOT/outputs/stacking/"
echo "  - Run logs:          $PROJECT_ROOT/run_log/"
echo ""
echo "Key result files:"
echo "  - Stacking summary:  $PROJECT_ROOT/outputs/stacking/stacking_results.txt"
echo "  - Comparison report: $PROJECT_ROOT/outputs/stacking/comparison_summary.txt"
echo "  - Best model info:   $PROJECT_ROOT/outputs/stacking/optimized_stacking_info.txt"
echo "  - V2 summary:        $PROJECT_ROOT/outputs/comparison_summary.txt"
echo "  - V2 best info:      $PROJECT_ROOT/outputs/optimized_model_info.txt"
echo ""
echo "End time: $(date)"