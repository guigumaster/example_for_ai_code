#!/bin/bash
# =============================================================================
# MNIST Digit Recognizer - V2 改进版对比实验与模型优化
# 改进方案：基于特征重要性归因分析的对比实验与模型优化方案
# 
# 改进要点（基于第1轮失败分析）：
#   1. 使用每类别 Top-60 并集代替全局 Top-180 特征选择
#   2. 合并原始 + 增强数据训练
#   3. 提升模型容量 (RF-200, balanced weights)
#   4. 完整的验证集 + 测试集评估
#
# 项目根目录:
#   /inspire/cpfs/.../example_for_ai_code
# =============================================================================

set -e  # 遇到错误立即退出

PROJECT_DIR="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/19f47ca1-7864-423d-b790-38f70f779742/example_for_ai_code/code/6594333d-da39-4675-9335-6cbb560cd6bb/example_for_ai_code"

echo "========================================"
echo " MNIST Digit Recognizer - V2 改进实验"
echo "========================================"
echo "项目目录: $PROJECT_DIR"
echo ""

# ── 0. 环境准备 ────────────────────────────────────────────────────
echo "[Step 0] 安装依赖..."
cd "$PROJECT_DIR"
pip install -r "$PROJECT_DIR/requirements.txt" -q
echo "依赖安装完成。"
echo ""

# ── 1. 基线模型训练 (原始数据, 784d, RF-100) ──────────────────────
echo "[Step 1] 训练 Baseline 模型 (原始数据, 784d, RF-100)..."
python "$PROJECT_DIR/train.py" --mode baseline
echo "Baseline 训练完成。"
echo ""

# ── 2. 增强数据模型训练 (增强数据, 784d, RF-100) ─────────────────
echo "[Step 2] 训练 Augmented 模型 (增强数据, 784d, RF-100)..."
python "$PROJECT_DIR/train.py" --mode augmented
echo "Augmented 训练完成。"
echo ""

# ── 3. 优化模型训练 (合并数据, 784d, RF-200, balanced) ────────────
echo "[Step 3] 训练 Optimized 模型 (合并数据, 784d, RF-200)..."
python "$PROJECT_DIR/train.py" --mode optimized
echo "Optimized 训练完成。"
echo ""

# ── 4. 完整对比实验 ────────────────────────────────────────────────
echo "[Step 4] 运行完整对比实验 (V2 改进版)..."
echo "  该步骤包含:"
echo "    (1) 原始 vs 增强 vs 合并数据 基线对比"
echo "    (2) 全局 784 维像素重要性热力图"
echo "    (3) 每类别 (0-9) One-vs-Rest 重要性分析"
echo "    (4) 短板类别 (3/5/8/9) 专项归因分析"
echo "    (5) 策略A: 全局 Top-400 特征选择 + 合并数据训练"
echo "    (6) 策略B: 每类别 Top-60 并集特征选择 + 合并数据训练"
echo "    (7) 策略C: 全特征 + 合并数据 + RF-200 增强模型"
echo "    (8) 完整对比汇总 (验证集 + 测试集)"
echo ""

python "$PROJECT_DIR/compare_experiment.py"
echo ""
echo "完整对比实验完成！"

# ── 5. 结果输出 ────────────────────────────────────────────────────
echo "========================================"
echo " 实验输出目录"
echo "========================================"
echo "结果文件: $PROJECT_DIR/outputs/"
echo "  - comparison_summary.txt       (V2 对比实验汇总报告)"
echo "  - accuracy_comparison_full.png (多组准确率对比图)"
echo "  - f1_comparison_best.png       (最佳策略 F1 对比)"
echo "  - cm_*.png                     (各实验混淆矩阵)"
echo "  - selected_top400_features.txt (全局 Top-400 特征列表)"
echo "  - selected_union_features.txt  (每类别并集特征列表)"
echo ""
echo "热力图目录: $PROJECT_DIR/outputs/heatmaps/"
echo "  - global_importance_*.png      (全局像素重要性热力图)"
echo "  - importance_comparison.png    (原始vs增强重要性对比)"
echo "  - importance_digit_*.png       (短板类别/每类别专项分析)"
echo "  - retention_curve_*.png        (特征累积重要性曲线)"
echo ""

echo "全部实验执行完毕！"