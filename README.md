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

## Baseline 结果

- **准确率**: ~96.4%
- **模型**: Random Forest (100 trees)
- **特征**: 784 pixels (归一化)
