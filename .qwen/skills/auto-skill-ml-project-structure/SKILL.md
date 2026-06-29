---
name: ml-project-structure
description: 将单文件 ML demo 重构为正式项目结构，包括数据拆分、模块化代码组织、配置文件和入口脚本
source: auto-skill
extracted_at: '2026-06-25T06:11:34.200Z'
---

# ML 项目结构初始化

将简单的单文件 ML demo 重构为正式的、模块化的项目结构。

## 适用场景

- 用户有一个能运行的单文件 demo（如 `demo.py`）
- 需要将其扩展为可维护的正式项目
- 需要数据拆分和持久化
- 需要模块化的代码组织

## 重构步骤

### 1. 数据拆分（如果需要）

如果原始数据是单个 `train.csv`，创建拆分脚本：

```python
# scripts/split_data.py
from sklearn.model_selection import train_test_split

def split_train_data(input_path, output_dir, test_size=0.2, random_state=42):
    df = pd.read_csv(input_path)
    train_df, val_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df['label']
    )
    # 保存为独立文件
    train_df.to_csv(os.path.join(output_dir, 'train_split.csv'), index=False)
    val_df.to_csv(os.path.join(output_dir, 'val.csv'), index=False)
```

**关键要点：**
- 使用分层抽样 (`stratify`) 保持类别分布
- 排序索引 (`sort_index()`) 保持文件整洁
- 生成独立的 CSV 文件，而非内存中拆分

### 2. 创建 src/ 包结构

```
src/
├── __init__.py
├── data/
│   ├── __init__.py
│   └── dataset.py          # 数据集类 + 加载函数
├── models/
│   ├── __init__.py
│   └── classifier.py       # 模型封装类
└── utils/
    ├── __init__.py
    ├── logger.py           # 日志工具
    └── metrics.py          # 评估工具
```

**数据模块 (`src/data/dataset.py`)：**
- 创建 `Dataset` 类封装数据加载
- 提供 `load_data()` 便捷函数
- 支持数据归一化等预处理

**模型模块 (`src/models/classifier.py`)：**
- 创建模型封装类，提供统一接口：
  - `train()` - 训练
  - `predict()` - 预测
  - `evaluate()` - 评估并返回指标字典
  - `save()` / `load()` - 模型持久化

### 3. 创建入口脚本

```python
# train.py
import argparse
from src.data import load_data
from src.models import ModelClass
from src.utils import print_results

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', default='data/train_split.csv')
    parser.add_argument('--val', default='data/val.csv')
    parser.add_argument('--n-estimators', type=int, default=100)
    return parser.parse_args()

def main():
    args = parse_args()
    X_train, y_train, X_val, y_val = load_data(args.train, args.val)
    model = ModelClass(n_estimators=args.n_estimators)
    model.train(X_train, y_train)
    results = model.evaluate(X_val, y_val)
    print_results(results)
```

### 4. 配置文件

创建 `configs/config.yaml`：

```yaml
data:
  train_file: "data/train_split.csv"
  val_file: "data/val.csv"
  normalize: true

model:
  name: "random_forest"
  params:
    n_estimators: 100
    random_state: 42
```

### 5. 项目文档

- `README.md` - 项目说明和使用方法
- `requirements.txt` - 依赖列表
- `baseline.md` - Baseline 性能记录和改进方向

## 项目结构模板

```
project/
├── data/
│   ├── train.csv              # 原始数据
│   ├── train_split.csv        # 拆分后的训练集
│   └── val.csv                # 验证集
├── src/
│   ├── data/
│   ├── models/
│   └── utils/
├── scripts/
│   └── split_data.py          # 数据拆分脚本
├── configs/
│   └── config.yaml            # 配置文件
├── train.py                   # 训练入口
├── requirements.txt
├── README.md
└── baseline.md
```

## 关键设计原则

1. **分离关注点**：数据、模型、工具各自独立模块
2. **可配置化**：通过命令行参数或配置文件调整
3. **可复现**：固定随机种子，记录实验配置
4. **可扩展**：模块化设计便于添加新模型
5. **用户友好**：清晰的错误提示和使用说明
