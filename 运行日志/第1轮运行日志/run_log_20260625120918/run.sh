#!/bin/bash
# =============================================================================
# MNIST Digit Recognizer - 训练/验证/测试脚本
# 方案：PCA降维 + RBF核SVM分类器
#
# 项目根目录（绝对路径）
PROJECT_ROOT="/inspire/cpfs/project/sais-ai-for-science-code/public/mession/running_location/dc756eb7-cb20-4862-8dc6-80b2bb525036/example_for_ai_code/code/5614439f-370c-4521-82b7-9ba573d1e1a4/example_for_ai_code"
#
# 使用说明：
#   bash run.sh               - 执行完整流程（安装依赖 -> 训练 PCA+SVM）
#   bash run.sh train         - 仅训练 PCA+SVM 模型
#   bash run.sh rf            - 训练 Random Forest（Baseline对比）
#   bash run.sh all           - 依次训练所有模型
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
    pip install -r "${PROJECT_ROOT}/requirements.txt"
    echo -e "${GREEN}[Step 1] 依赖安装完成${NC}"
}

step_train_pca_svm() {
    echo -e "\n${YELLOW}[Step 2] 训练 PCA + RBF SVM 模型...${NC}"
    python "${PROJECT_ROOT}/train.py" \
        --model pca_svm \
        --config "${PROJECT_ROOT}/configs/config.yaml"
    echo -e "${GREEN}[Step 2] PCA + RBF SVM 训练完成${NC}"
}

step_train_random_forest() {
    echo -e "\n${YELLOW}[Step 2] 训练 Random Forest (Baseline) 模型...${NC}"
    python "${PROJECT_ROOT}/train.py" \
        --model random_forest \
        --config "${PROJECT_ROOT}/configs/config.yaml"
    echo -e "${GREEN}[Step 2] Random Forest 训练完成${NC}"
}

step_train_all() {
    echo -e "\n${YELLOW}[Step 2a] 训练 Random Forest (Baseline)...${NC}"
    python "${PROJECT_ROOT}/train.py" \
        --model random_forest \
        --config "${PROJECT_ROOT}/configs/config.yaml"

    echo -e "\n${YELLOW}[Step 2b] 训练 PCA + RBF SVM (改进方案)...${NC}"
    python "${PROJECT_ROOT}/train.py" \
        --model pca_svm \
        --config "${PROJECT_ROOT}/configs/config.yaml"

    echo -e "\n${GREEN}所有模型训练完成！${NC}"
}

# =============================================================================
# 主入口
# =============================================================================

case "${1:-default}" in
    install)
        step_install
        ;;
    train|pca_svm)
        step_install
        step_train_pca_svm
        ;;
    rf|random_forest)
        step_install
        step_train_random_forest
        ;;
    all)
        step_install
        step_train_all
        ;;
    *)
        # 默认：完整流程
        step_install
        step_train_pca_svm
        ;;
esac

echo -e "\n${GREEN}============================================================${NC}"
echo -e "${GREEN}  全部流程执行完毕！${NC}"
echo -e "${GREEN}============================================================${NC}"