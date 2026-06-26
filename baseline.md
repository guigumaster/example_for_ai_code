# MNIST Digit Recognizer - Baseline

## 项目结构

```
.
├── data/
│   ├── train.csv    # 训练集 (33,600 samples, 80%)
│   └── val.csv      # 验证集 (8,400 samples, 20%)
├── src/
│   ├── data/        # 数据加载模块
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

## 数据说明

原始 `train.csv` (42,000) 已拆分为：
- `train.csv` (33,600) - 训练集
- `val.csv` (8,400) - 验证集

拆分参数：
- 比例：80/20
- 方法：分层抽样
- 随机种子：42

## 使用方法

```bash
# 安装依赖
pip install -r requirements.txt

# 训练
python train.py
```

## Baseline 结果

| 指标 | 数值 |
|------|------|
| 验证准确率 | 96.36% |
| 训练时间 | ~2.6s |
| 模型 | Random Forest (100 trees) |
| 特征 | 784 pixels (归一化到 0-1) |

## 各类别性能

| 数字 | 精确率 | 召回率 | F1 |
|------|--------|--------|-----|
| 0 | 0.98 | 0.98 | 0.98 |
| 1 | 0.99 | 0.99 | 0.99 |
| 2 | 0.95 | 0.97 | 0.96 |
| 3 | 0.96 | 0.94 | 0.95 |
| 4 | 0.96 | 0.97 | 0.97 |
| 5 | 0.95 | 0.95 | 0.95 |
| 6 | 0.97 | 0.98 | 0.98 |
| 7 | 0.98 | 0.96 | 0.97 |
| 8 | 0.95 | 0.96 | 0.95 |
| 9 | 0.95 | 0.94 | 0.94 |

## 依赖

- pandas >= 1.3.0
- numpy >= 1.21.0
- scikit-learn >= 1.0.0
