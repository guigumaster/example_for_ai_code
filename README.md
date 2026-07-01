# MNIST Digit Recognizer

基于 PyTorch CNN + GPU 加速的端到端手写数字识别模型

手写数字识别 Baseline 项目，涵盖从传统机器学习到深度学习的完整优化方案。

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

# 训练 CNN 模型（默认使用 GPU）
python train.py

# 指定参数训练
python train.py --epochs 50 --batch-size 128 --lr 0.0005

# 强制使用 CPU 训练
python train.py --cpu

# 禁用数据增强
python train.py --no-augment

# 仅评估已保存的模型
python train.py --eval-only outputs/mnist_cnn_best.pth

# 查看完整参数
python train.py --help
```

## 数据说明

原始数据已拆分为：
- `train.csv`: 33,600 samples (80%)
- `val.csv`: 8,400 samples (20%)

## 模型性能对比

### 随机森林 (初始基线)

| 指标 | 数值 |
|------|------|
| 验证准确率 | 96.36% |
| 训练时间 | ~2.6s |
| 模型 | Random Forest (100 trees) |
| 特征 | 784 pixels (归一化到 0-1) |

### 卷积神经网络 (本轮优化)

| 指标 | 数值 |
|------|------|
| 验证准确率 | **99.43%** (+3.07%) |
| 训练时间 | ~213s (2× GPU) |
| 模型 | CNN (LeNet-5 风格, 3层卷积) |
| 优化器 | AdamW + CosineAnnealingLR |
| 数据增强 | 随机旋转 ±10°, 平移 ±10% |
| 混合精度 | FP16 (AMP) |

> **改进要点**：利用卷积神经网络提取图像空间结构信息，配合 GPU 并行计算、数据增强和 AdamW 优化器，将验证准确率从 96.36% 提升至 99.43%，错误率相对降低约 84%。
