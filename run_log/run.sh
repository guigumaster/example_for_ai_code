#!/bin/bash
# =============================================================================
# MNIST Digit Recognizer - 训练/验证/测试脚本
# 支持模型：random_forest / pca_svm / xgboost / ensemble
#
# 项目根目录（绝对路径）
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/dc756eb7-cb20-4862-8dc6-80b2bb525036/example_for_ai_code/code/5614439f-370c-4521-82b7-9ba573d1e1a4/example_for_ai_code"
#
# 使用说明：
#   bash run.sh                        - 完整流程：安装依赖 + 训练 PCA+SVM（默认）
#   bash run.sh pca_svm                - 训练 PCA+SVM
#   bash run.sh rf                     - 训练 Random Forest
#   bash run.sh xgboost                - 训练 XGBoost
#   bash run.sh ensemble               - 训练 Voting Ensemble
#   bash run.sh all                    - 依次训练所有模型并对比
# =============================================================================

set -e

cd "$PROJECT_ROOT"

# 颜色输出
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

echo -e "${BLUE}============================================================${NC}"
echo -e "${BLUE}  MNIST Digit Recognizer - 训练与评估${NC}"
echo -e "${BLUE}  项目根目录: ${PROJECT_ROOT}${NC}"
echo -e "${BLUE}============================================================${NC}"

step_install() {
    echo -e "\n${YELLOW}[Step 1] 安装依赖...${NC}"
    python -m pip install -r "${PROJECT_ROOT}/requirements.txt"
    echo -e "${GREEN}[Step 1] 依赖安装完成${NC}"
}

step_train() {
    local model_name="$1"
    echo -e "\n${YELLOW}[Step 2] 训练 ${model_name} 模型...${NC}"
    python "${PROJECT_ROOT}/train.py" \
        --model "${model_name}" \
        --config "${PROJECT_ROOT}/configs/config.yaml"
    echo -e "${GREEN}[Step 2] ${model_name} 训练完成${NC}"
}

step_train_all() {
    echo -e "\n${YELLOW}[All] 开始依次训练所有模型...${NC}"
    for model in random_forest pca_svm xgboost ensemble; do
        echo -e "\n${BLUE}----------------------------------------${NC}"
        echo -e "${BLUE}  训练: ${model}${NC}"
        echo -e "${BLUE}----------------------------------------${NC}"
        python "${PROJECT_ROOT}/train.py" \
            --model "${model}" \
            --config "${PROJECT_ROOT}/configs/config.yaml"
    done
    echo -e "\n${GREEN}所有模型训练完成！${NC}"
}

# =============================================================================
# 主入口
# =============================================================================

case "${1:-default}" in
    install)
        step_install
        ;;
    default|pca_svm)
        step_install
        step_train "pca_svm"
        ;;
    rf|random_forest)
        step_install
        step_train "random_forest"
        ;;
    xgb|xgboost)
        step_install
        step_train "xgboost"
        ;;
    ensemble|voting)
        step_install
        step_train "ensemble"
        ;;
    all)
        step_install
        step_train_all
        ;;
    *)
        echo "Usage: bash run.sh [pca_svm|rf|xgboost|ensemble|all]"
        echo "  (default: pca_svm)"
        exit 1
        ;;
esac

echo -e "\n${GREEN}============================================================${NC}"
echo -e "${GREEN}  全部流程执行完毕！${NC}"
echo -e "${GREEN}============================================================${NC}"