#!/bin/bash
# =============================================================================
# MNIST Digit Recognizer — 综合提升方案执行脚本
# 基于数据增强对比实验 + 像素区域归因分析 + HOG特征工程与RF超参数调优
# =============================================================================
#
# 用法:
#   bash run.sh                    # 执行完整三阶段 Pipeline
#   bash run.sh stage1             # 仅执行 Stage 1: 数据对比实验
#   bash run.sh stage2             # 仅执行 Stage 2: 归因分析 + 特征选择
#   bash run.sh stage3             # 仅执行 Stage 3: HOG+PCA+GridSearch
#   bash run.sh install            # 仅安装依赖
#   bash run.sh clean              # 清理临时文件
#
# =============================================================================

set -euo pipefail

# ------ 项目根目录（绝对路径） ------
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/505bf14d-d506-4f4d-8a36-4a90687849a8/example_for_ai_code/code/2bf43c65-aa0c-4359-8ce8-2b411b15b96d/example_for_ai_code"

LOG_DIR="${PROJECT_ROOT}/run_log"
TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
LOG_FILE="${LOG_DIR}/pipeline_${TIMESTAMP}.log"

mkdir -p "${LOG_DIR}"

print_header() {
    echo ""
    echo "================================================================"
    echo "  $1"
    echo "================================================================"
    echo "  Timestamp : $(date)"
    echo "  Project   : ${PROJECT_ROOT}"
    echo "  Log File  : ${LOG_FILE}"
    echo "================================================================"
    echo ""
}

install_deps() {
    print_header "[Step 0] Installing Dependencies"

    pip install -r "${PROJECT_ROOT}/requirements.txt" \
        | tee -a "${LOG_FILE}"

    echo "[OK] Dependencies installed." | tee -a "${LOG_FILE}"
}

stage1() {
    print_header "[Stage 1] Comparative Experiment — Original vs Augmented Data"

    cd "${PROJECT_ROOT}"

    python "${PROJECT_ROOT}/train.py" \
        --stage 1 \
        2>&1 | tee -a "${LOG_FILE}"

    echo "[OK] Stage 1 completed." | tee -a "${LOG_FILE}"
}

stage2() {
    print_header "[Stage 2] Pixel Attribution Analysis & Feature Selection"

    cd "${PROJECT_ROOT}"

    python "${PROJECT_ROOT}/train.py" \
        --stage 2 \
        2>&1 | tee -a "${LOG_FILE}"

    echo "[OK] Stage 2 completed." | tee -a "${LOG_FILE}"
}

stage3() {
    print_header "[Stage 3] HOG + PCA Fused Features + GridSearch Tuning"

    cd "${PROJECT_ROOT}"

    python "${PROJECT_ROOT}/train.py" \
        --stage 3 \
        2>&1 | tee -a "${LOG_FILE}"

    echo "[OK] Stage 3 completed." | tee -a "${LOG_FILE}"
}

run_full_pipeline() {
    print_header "Full Pipeline: Stage 1 → Stage 2 → Stage 3"

    cd "${PROJECT_ROOT}"

    # ---- Stage 1: 数据对比实验 ----
    echo "" | tee -a "${LOG_FILE}"
    echo "========== STAGE 1: Data Comparison ==========" | tee -a "${LOG_FILE}"
    python "${PROJECT_ROOT}/train.py" \
        2>&1 | tee -a "${LOG_FILE}"

    echo "" | tee -a "${LOG_FILE}"
    echo "[OK] Full pipeline completed successfully!" | tee -a "${LOG_FILE}"
    echo "    Log saved to: ${LOG_FILE}" | tee -a "${LOG_FILE}"
}

clean() {
    print_header "[Clean] Removing temporary files"

    # 清理 Python 缓存
    find "${PROJECT_ROOT}" -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
    find "${PROJECT_ROOT}" -type f -name "*.pyc" -delete 2>/dev/null || true

    echo "[OK] Cleanup completed." | tee -a "${LOG_FILE}"
}

# =============================================================================
# Main entry point
# =============================================================================

case "${1:-full}" in
    install)
        install_deps
        ;;
    stage1)
        install_deps
        stage1
        ;;
    stage2)
        install_deps
        stage2
        ;;
    stage3)
        install_deps
        stage3
        ;;
    clean)
        clean
        ;;
    full|"")
        install_deps
        run_full_pipeline
        ;;
    *)
        echo "Usage: $0 {install|stage1|stage2|stage3|clean|full}"
        exit 1
        ;;
esac

# =============================================================================
# Expected Results (baseline comparison):
#   Baseline (original 100 trees)         : 96.36%
#   Stage 1 (augmented data, more samples): ~97.0-97.5%
#   Stage 2 (+ feature selection)         : ~97.2-97.8%
#   Stage 3 (+ HOG+PCA+GridSearch)        : ~98.0-98.5%
# =============================================================================