#!/bin/bash
# =============================================================================
# MNIST Digit Recognizer - 对比实验运行脚本
# 方案: HOG + PCA + XGBoost + SHAP 归因分析
#
# 使用说明:
#   bash run.sh              # 运行完整流程
#   bash run.sh baseline     # 仅运行 Baseline
#   bash run.sh improved     # 仅运行改进模型
#   bash run.sh shap         # 仅运行 SHAP 分析
# =============================================================================

set -e  # 出错即停

# ============================================================
# 项目根目录 (绝对路径)
# ============================================================
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/36afea09-96e7-4bf2-a6f8-f10603ebb8f2/example_for_ai_code/code/a8ead596-c51a-4b90-a709-7d7f9c1c35d2/example_for_ai_code"

cd "$PROJECT_ROOT"
echo "========================================="
echo " Project Root: $PROJECT_ROOT"
echo "========================================="
echo ""

# ============================================================
# 辅助函数: 修改 config.yaml 中的指定字段
# ============================================================
set_config() {
    local mode=$1
    local model_type=$2
    local shap_enabled=${3:-False}
    python3 -c "
import yaml
with open('$PROJECT_ROOT/configs/config.yaml') as f:
    cfg = yaml.safe_load(f)
cfg['experiment']['mode'] = '$mode'
cfg['model']['type'] = '$model_type'
cfg['shap']['enabled'] = $shap_enabled
with open('$PROJECT_ROOT/configs/config.yaml', 'w') as f:
    yaml.dump(cfg, f, default_flow_style=False)
"
}

# ============================================================
# 0. 环境准备
# ============================================================
setup_env() {
    echo "========================================="
    echo " [0] Environment Setup"
    echo "========================================="

    # 创建必要目录
    mkdir -p "$PROJECT_ROOT/run_log"
    mkdir -p "$PROJECT_ROOT/shap_output"
    mkdir -p "$PROJECT_ROOT/models"

    # 安装依赖
    echo "Installing dependencies..."
    pip install --quiet -r "$PROJECT_ROOT/requirements.txt" 2>&1 | tail -5
    echo "Dependencies installed."
    echo ""
}

# ============================================================
# 运行一次训练 (包装通用逻辑)
# ============================================================
run_train() {
    local log_name=$1
    local experiment_mode=$2
    local model_type=$3
    local shap_enabled=${4:-False}
    local description=${5:-""}

    echo ""
    echo "========================================="
    echo " Running: $description"
    echo " Mode=$experiment_mode  Model=$model_type  SHAP=$shap_enabled"
    echo "========================================="

    set_config "$experiment_mode" "$model_type" "$shap_enabled"
    python "$PROJECT_ROOT/train.py" 2>&1 | tee "$PROJECT_ROOT/run_log/${log_name}.log"

    echo "  -> Log saved to run_log/${log_name}.log"
    echo ""
}

# ============================================================
# 运行流程
# ============================================================

run_all_experiments() {
    setup_env

    # 1. Baseline: Random Forest on original data (复现基准 96.36%)
    run_train \
        "01_baseline_original" \
        "original" "baseline" False \
        "Baseline: Random Forest (Original Data)"

    # 2. Improved: HOG+PCA+XGBoost on original data
    run_train \
        "02_improved_original" \
        "original" "improved" False \
        "Improved: HOG+PCA+XGBoost (Original Data)"

    # 3. Improved: HOG+PCA+XGBoost on augmented data
    run_train \
        "03_improved_augmented" \
        "augmented" "improved" False \
        "Improved: HOG+PCA+XGBoost (Augmented Data)"

    # 4. Comparative: Original vs Augmented (both)
    run_train \
        "04_comparison_both" \
        "both" "improved" False \
        "Comparative: Original vs Augmented (HOG+PCA+XGBoost)"

    # 5. Enhanced Baseline: RF+HOG+PCA on both
    run_train \
        "05_rf_enhanced_both" \
        "both" "rf_enhanced" False \
        "Enhanced Baseline: RF+HOG+PCA (Both Datasets)"

    # 6. SHAP Attribution Analysis (with both datasets)
    run_train \
        "06_shap_analysis" \
        "both" "improved" True \
        "SHAP Attribution Analysis (Original vs Augmented)"
}

run_baseline_only() {
    setup_env
    run_train \
        "baseline_original" \
        "original" "baseline" False \
        "Baseline: Random Forest (Original Data)"
}

run_improved_only() {
    setup_env
    run_train \
        "improved_original" \
        "original" "improved" False \
        "Improved on Original"
    run_train \
        "improved_augmented" \
        "augmented" "improved" False \
        "Improved on Augmented"
    run_train \
        "comparison_both" \
        "both" "improved" False \
        "Comparative: Original vs Augmented"
}

run_shap_only() {
    setup_env
    run_train \
        "shap_analysis" \
        "both" "improved" True \
        "SHAP Attribution Analysis"
}

# ============================================================
# 汇总结果
# ============================================================
print_summary() {
    echo ""
    echo "========================================="
    echo " RESULTS SUMMARY"
    echo "========================================="
    echo ""
    echo "Experiment logs saved to: $PROJECT_ROOT/run_log/"
    echo ""

    printf "%-35s %-15s\n" "Experiment" "Best Accuracy"
    printf "%-35s %-15s\n" "-----------------------------------" "---------------"
    for log in "$PROJECT_ROOT/run_log/"*.log; do
        if [ -f "$log" ]; then
            basename=$(basename "$log" .log)
            # 从日志中提取最后一个 Accuracy 值
            acc=$(grep -oP 'Accuracy:\s+\K[0-9]+\.[0-9]+' "$log" 2>/dev/null | tail -1)
            acc_pct=$(grep -oP 'Accuracy:\s+[0-9]+\.[0-9]+\s+\(\K[0-9]+\.[0-9]+' "$log" 2>/dev/null | tail -1)
            if [ -n "$acc_pct" ]; then
                printf "%-35s %-15s\n" "$basename" "${acc_pct}%"
            elif [ -n "$acc" ]; then
                printf "%-35s %-15s\n" "$basename" "${acc}"
            else
                printf "%-35s %-15s\n" "$basename" "N/A"
            fi
        fi
    done
    echo ""

    if [ -f "$PROJECT_ROOT/results_summary.txt" ]; then
        echo "--- results_summary.txt ---"
        cat "$PROJECT_ROOT/results_summary.txt"
        echo ""
    fi

    echo "SHAP outputs: $PROJECT_ROOT/shap_output/"
    echo "========================================="
}

# ============================================================
# 主调度入口
# ============================================================
case "${1:-all}" in
    all)
        run_all_experiments
        print_summary
        ;;
    baseline)
        run_baseline_only
        print_summary
        ;;
    improved)
        run_improved_only
        print_summary
        ;;
    shap)
        run_shap_only
        print_summary
        ;;
    comparison)
        setup_env
        run_train "comparison" "both" "improved" False "Comparative: Original vs Augmented"
        print_summary
        ;;
    *)
        echo "Usage: $0 {all|baseline|improved|shap|comparison}"
        echo ""
        echo "  all        - Run complete experiment suite (default)"
        echo "  baseline   - Run only Random Forest baseline"
        echo "  improved   - Run only HOG+PCA+XGBoost experiments"
        echo "  shap       - Run only SHAP attribution analysis"
        echo "  comparison - Run only comparative experiment"
        exit 1
        ;;
esac

echo ""
echo "========================================="
echo " All tasks completed!"
echo "========================================="