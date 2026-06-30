#!/bin/bash
# =============================================================================
#  MNIST Digit Recognizer - 四阶段优化实验运行脚本
#  项目: 基于 SHAP 样本级难易度评估与类别加权 LightGBM 优化的四阶段对比实验
#  目标: 将整体准确率从 97.64% 提升至 98.5% 以上
# =============================================================================

set -e  # 遇到错误立即退出
set -o pipefail

# ---------- 项目根目录 (绝对路径) ----------
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/ea6f53d6-e670-44bd-8ffd-e3d6224928ab/example_for_ai_code/code/9a255c4e-3077-411b-bc7a-3ad1b3e21857/example_for_ai_code"

echo "========================================================"
echo "  MNIST Digit Recognizer - 四阶段优化实验"
echo "  项目根目录: ${PROJECT_ROOT}"
echo "========================================================"

# ---------- Step 0: 环境准备 ----------
echo ""
echo "[Step 0] 检查依赖环境..."

# 检查 Python
PYTHON=$(command -v python3 || command -v python)
if [ -z "${PYTHON}" ]; then
    echo "Error: Python not found. Please install Python >= 3.8."
    exit 1
fi
echo "  Python: ${PYTHON}"
${PYTHON} --version

# 安装/更新依赖
echo ""
echo "  Installing/updating dependencies..."
cd "${PROJECT_ROOT}"
${PYTHON} -m pip install --quiet --upgrade pip
${PYTHON} -m pip install --quiet -r "${PROJECT_ROOT}/requirements.txt"
echo "  Dependencies installed."

# ---------- Step 1: 数据准备 (如需重新拆分) ----------
echo ""
echo "[Step 1] 检查数据文件..."

TRAIN_ORIG="${PROJECT_ROOT}/data/original/train.csv"
VAL_ORIG="${PROJECT_ROOT}/data/original/val.csv"

if [ ! -f "${TRAIN_ORIG}" ] || [ ! -f "${VAL_ORIG}" ]; then
    echo "  Data files not found. Running split_data.py..."
    cd "${PROJECT_ROOT}"
    ${PYTHON} "${PROJECT_ROOT}/scripts/split_data.py"
else
    echo "  Train: ${TRAIN_ORIG}"
    echo "  Val:   ${VAL_ORIG}"
    echo "  Data files exist, skipping split."
fi

# ---------- Step 2: 创建输出目录 ----------
echo ""
echo "[Step 2] 创建输出目录..."
mkdir -p "${PROJECT_ROOT}/outputs/results"
mkdir -p "${PROJECT_ROOT}/outputs/figures"
mkdir -p "${PROJECT_ROOT}/outputs/models"
mkdir -p "${PROJECT_ROOT}/run_log"
echo "  Output directories ready."

# ---------- Step 3: 运行完整四阶段训练流水线 ----------
echo ""
echo "[Step 3] 运行四阶段训练流水线 (全部阶段)..."
echo "  阶段一: 数据增强对比实验 (Original vs Augmented)"
echo "  阶段二: SHAP TreeExplainer 像素级归因分析"
echo "  阶段三: 层级特征优化对比 (三种特征集)"
echo "  阶段四: SHAP 难例识别 + 类别加权 LightGBM + 阈值校准"
echo ""
echo "  开始时间: $(date)"
echo ""

START_TIME=$(date +%s)

cd "${PROJECT_ROOT}"
${PYTHON} "${PROJECT_ROOT}/train.py" 2>&1 | tee "${PROJECT_ROOT}/run_log/training_$(date +%Y%m%d_%H%M%S).log"

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo "========================================================"
echo "  训练完成! 总耗时: ${DURATION} 秒 ($((DURATION / 60)) 分 $((DURATION % 60)) 秒)"
echo "========================================================"

# ---------- Step 4: 验证输出结果 ----------
echo ""
echo "[Step 4] 验证输出文件..."

echo "  --- 结果文件 ---"
ls -lh "${PROJECT_ROOT}/outputs/results/" 2>/dev/null || echo "  (empty)"

echo "  --- 模型文件 ---"
ls -lh "${PROJECT_ROOT}/outputs/models/" 2>/dev/null || echo "  (empty)"

echo "  --- 图表文件 ---"
ls -lh "${PROJECT_ROOT}/outputs/figures/" 2>/dev/null || echo "  (empty)"

echo "  --- 日志文件 ---"
ls -lh "${PROJECT_ROOT}/run_log/" 2>/dev/null || echo "  (empty)"

# ---------- Step 5: 提取最终结果摘要 ----------
echo ""
echo "[Step 5] 结果摘要..."

PHASE4_SUMMARY="${PROJECT_ROOT}/outputs/results/phase4_summary_comparison.json"
if [ -f "${PHASE4_SUMMARY}" ]; then
    echo "  第四阶段对比结果:"
    ${PYTHON} -c "
import json
with open('${PHASE4_SUMMARY}') as f:
    data = json.load(f)
for name, res in data.items():
    acc = res.get('accuracy_pct', 0)
    f1 = res.get('per_class_f1', [])
    confusing_f1 = sum(f1[i] for i in [3,5,8,9]) / 4 if len(f1) == 10 else 0
    print(f'    {name:50s} Acc: {acc:.4f}% | Confusing(3/5/8/9) Avg F1: {confusing_f1:.4f}')
" 2>/dev/null || echo "    (无法解析结果)"
else
    echo "  第四阶段结果文件未找到: ${PHASE4_SUMMARY}"
fi

PHASE3_SUMMARY="${PROJECT_ROOT}/outputs/results/phase3_summary_comparison.json"
if [ -f "${PHASE3_SUMMARY}" ]; then
    echo ""
    echo "  第三阶段对比结果:"
    ${PYTHON} -c "
import json
with open('${PHASE3_SUMMARY}') as f:
    data = json.load(f)
for name, res in data.items():
    acc = res.get('accuracy_pct', 0)
    print(f'    {name:50s} Acc: {acc:.4f}%')
" 2>/dev/null || echo "    (无法解析结果)"
fi

echo ""
echo "========================================================"
echo "  实验完成!"
echo "  详细日志: ${PROJECT_ROOT}/run_log/"
echo "========================================================"