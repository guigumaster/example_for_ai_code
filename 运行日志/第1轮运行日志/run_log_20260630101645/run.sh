#!/bin/bash
# ============================================================
# MNIST Digit Recognizer - 三阶段优化流水线 执行脚本
#
# 项目根目录 (绝对路径)
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/ea6f53d6-e670-44bd-8ffd-e3d6224928ab/example_for_ai_code/code/a359bde6-e0c6-4cff-9e6d-be9d9089ac0a/example_for_ai_code"
#
# 阶段一: 数据增强对比 (Original vs Augmented)
# 阶段二: SHAP TreeExplainer 像素级归因分析
# 阶段三: 层级特征优化 (三种特征集对比)
# ============================================================

set -e  # 出错时停止
set -o pipefail

echo "============================================================"
echo "  MNIST Digit Recognizer - 三阶段优化流水线"
echo "  项目根目录: ${PROJECT_ROOT}"
echo "============================================================"

# 切换到项目根目录
cd "${PROJECT_ROOT}"

# 创建输出目录
mkdir -p outputs/results outputs/figures outputs/models

# ---------- 0. 环境准备 ----------
echo ""
echo "[Step 0] 检查 Python 环境并安装依赖..."
echo ""

# 检查 Python 版本
python_version=$(python3 --version 2>&1)
echo "  Python 版本: ${python_version}"

# 安装依赖
echo ""
echo "  安装依赖..."
pip install -r "${PROJECT_ROOT}/requirements.txt" -i https://pypi.tuna.tsinghua.edu.cn/simple

# ---------- 1. 运行三阶段流水线 ----------
echo ""
echo "============================================================"
echo "  [主流程] 执行三阶段优化流水线"
echo "============================================================"
echo ""

# 设置 PYTHONPATH 确保模块可导入
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH}"

# 执行训练脚本
START_TIME=$(date +%s)

python3 "${PROJECT_ROOT}/train.py"

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo "============================================================"
echo "  三阶段流水线执行完成!"
echo "  总耗时: ${DURATION} 秒"
echo "============================================================"

# ---------- 2. 输出结果汇总 ----------
echo ""
echo "============================================================"
echo "  结果汇总"
echo "============================================================"
echo ""

echo "  --- 阶段一结果 ---"
if [ -f "${PROJECT_ROOT}/outputs/results/phase1_original_baseline.json" ]; then
    ORIG_ACC=$(python3 -c "import json; d=json.load(open('${PROJECT_ROOT}/outputs/results/phase1_original_baseline.json')); print(d.get('accuracy_pct','N/A'))")
    echo "    Original Baseline Accuracy: ${ORIG_ACC}%"
fi
if [ -f "${PROJECT_ROOT}/outputs/results/phase1_augmented.json" ]; then
    AUG_ACC=$(python3 -c "import json; d=json.load(open('${PROJECT_ROOT}/outputs/results/phase1_augmented.json')); print(d.get('accuracy_pct','N/A'))")
    echo "    Augmented Model Accuracy:  ${AUG_ACC}%"
fi

echo ""
echo "  --- 阶段二结果 ---"
if [ -f "${PROJECT_ROOT}/outputs/results/phase2_shap_analysis.json" ]; then
    echo "    SHAP 分析结果已保存到 outputs/results/phase2_shap_analysis.json"
    echo "    可视化图已保存到 outputs/figures/ 目录"
fi

echo ""
echo "  --- 阶段三结果 ---"
if [ -f "${PROJECT_ROOT}/outputs/results/phase3_summary_comparison.json" ]; then
    python3 -c "
import json
d = json.load(open('${PROJECT_ROOT}/outputs/results/phase3_summary_comparison.json'))
print('    特征集对比:')
for name, metrics in d.items():
    print(f'      {name}: {metrics[\"accuracy_pct\"]:.4f}%')
best = max(d.items(), key=lambda x: x[1]['accuracy_pct'])
print(f'    ─────────────────────────────────')
print(f'    最佳特征集: {best[0]} ({best[1][\"accuracy_pct\"]:.4f}%)')
print(f'    相比 Baseline 96.36% 提升: {best[1][\"accuracy_pct\"] - 96.36:+.4f}%')
"
fi

echo ""
echo "============================================================"
echo "  所有阶段完成! 输出文件位置:"
echo "    模型:     ${PROJECT_ROOT}/outputs/models/"
echo "    结果:     ${PROJECT_ROOT}/outputs/results/"
echo "    可视化:   ${PROJECT_ROOT}/outputs/figures/"
echo "============================================================"