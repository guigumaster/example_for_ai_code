#!/bin/bash
# =============================================================================
# MNIST Digit Recognizer - 基于特征重要性归因分析的对比实验与模型优化
# 项目根目录: /inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/19f47ca1-7864-423d-b790-38f70f779742/example_for_ai_code/code/6594333d-da39-4675-9335-6cbb560cd6bb/example_for_ai_code
# =============================================================================

set -e  # 遇到错误立即退出

PROJECT_DIR="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/19f47ca1-7864-423d-b790-38f70f779742/example_for_ai_code/code/6594333d-da39-4675-9335-6cbb560cd6bb/example_for_ai_code"

echo "========================================"
echo " MNIST Digit Recognizer - 完整实验流程"
echo "========================================"
echo "项目目录: $PROJECT_DIR"
echo ""

# ── 0. 环境准备 ────────────────────────────────────────────────────
echo "[Step 0] 安装依赖..."
cd "$PROJECT_DIR"
pip install -r "$PROJECT_DIR/requirements.txt" -q
echo "依赖安装完成。"
echo ""

# ── 1. 基线模型训练 (原始数据) ─────────────────────────────────────
echo "[Step 1] 训练 Baseline 模型 (原始数据)..."
python "$PROJECT_DIR/train.py" --mode baseline
echo "Baseline 训练完成。"
echo ""

# ── 2. 增强数据模型训练 ────────────────────────────────────────────
echo "[Step 2] 训练 Augmented 模型 (增强数据)..."
python "$PROJECT_DIR/train.py" --mode augmented
echo "Augmented 训练完成。"
echo ""

# ── 3. 完整对比实验（归因分析 + 特征选择 + 模型优化）───────────────
echo "[Step 3] 运行完整对比实验..."
echo "  该步骤包含:"
echo "    (1) 原始 vs 增强数据训练对比"
echo "    (2) 784维像素重要性热力图提取与可视化"
echo "    (3) 短板类别(3/5/8/9)专项归因分析"
echo "    (4) 准确率与各类别F1分数对比"
echo "    (5) 基于归因保留Top-K重要像素进行特征降维"
echo "    (6) 在降维特征集上训练优化模型"
echo "    (7) 三组实验完整对比汇总"
echo ""

python "$PROJECT_DIR/compare_experiment.py"
echo ""
echo "完整对比实验完成！"

# ── 4. 结果输出 ├───────────────────────────────────────────────────
echo "========================================"
echo " 实验输出目录"
echo "========================================"
echo "结果文件: $PROJECT_DIR/outputs/"
echo "  - comparison_summary.txt       (对比实验汇总报告)"
echo "  - accuracy_comparison_full.png (三组准确率对比图)"
echo "  - f1_comparison_full.png       (F1分数对比图)"
echo "  - cm_*_baseline.png           (混淆矩阵)"
echo "  - cm_optimized_topk.png       (优化模型混淆矩阵)"
echo "  - selected_topk_features.txt  (选中的Top-K特征列表)"
echo "  - optimized_model_info.txt    (优化模型信息)"
echo ""
echo "热力图目录: $PROJECT_DIR/outputs/heatmaps/"
echo "  - global_importance_*.png     (全局像素重要性热力图)"
echo "  - importance_comparison.png   (原始vs增强重要性对比)"
echo "  - importance_digit_*.png      (短板类别专项分析)"
echo "  - retention_curve_*.png       (特征累积重要性曲线)"
echo ""

# ── 5. 可选：单独运行各模式 ────────────────────────────────────────
# 以下是单独运行各项实验的命令（根据需求取消注释）
# echo "单独运行 Baseline:"
# python "$PROJECT_DIR/train.py" --mode baseline
# echo "单独运行 Augmented:"
# python "$PROJECT_DIR/train.py" --mode augmented
# echo "单独运行对比实验:"
# python "$PROJECT_DIR/compare_experiment.py"

echo "全部实验执行完毕！"