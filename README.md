# MNIST Digit Recognizer

手写数字识别 Baseline 项目

## 项目结构

```
.
├── data/
│   ├── train.csv    # 训练集 (33,600 samples)
│   └── val.csv      # 验证集 (8,400 samples)
├── src/
│   ├── data/        # 数据加载
│   ├── models/      # 模型定义
│   └── utils/       # 工具函数
├── scripts/
│   └── split_data.py
├── configs/
│   └── config.yaml
├── train.py         # 训练入口
├── requirements.txt
├── README.md
└── baseline.md
```

## 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 训练
python train.py
```

## 数据说明

原始数据已拆分为：
- `train.csv`: 33,600 samples (80%)
- `val.csv`: 8,400 samples (20%)

## 模型性能

### 基线模型

- **验证准确率**: 96.36%
- **模型**: Random Forest (100 trees, n_estimators=100)
- **特征**: 784 pixels (归一化到 0-1)
- **训练时间**: ~2.6s

### 优化后模型（最佳策略）

采用基于特征重要性归因分析的对比实验与模型优化方案，对模型进行了全面优化。

- **验证准确率**: **98.67%**（较基线提升 +2.31%）
- **测试准确率**: **97.31%**
- **模型**: Random Forest（200 trees, 全特征+合并数据训练）
- **特征**: 784 pixels（合并原始数据与增强数据）
- **训练时间**: 147.32s

**优化方法概要**：
1. 利用随机森林的 `feature_importances_` 进行归因分析，可视化 784 维像素重要性热力图
2. 对原始数据进行增强（旋转、平移等），扩充训练样本
3. 合并原始数据与增强数据，构建 105,600 条训练样本
4. 对比三种策略（全局 Top-400 特征选择、每类别 Union Top-60 特征选择、全特征+增强模型），最终策略 C（全特征+合并数据+RF-200）取得最佳效果

详细优化结果请参见 [baseline.md](baseline.md)。
