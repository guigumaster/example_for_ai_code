"""
拆分验证集为 val 和 test 两份独立数据集
原始: data/val.csv (8400 samples)
产出: data/val.csv  (4200 samples) — 验证集
      data/test.csv (4200 samples) — 测试集 (模型训练全程不可见)
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def split_val_into_val_test(input_path, output_dir, test_size=0.5, random_state=42):
    """将 val.csv 拆分为 val.csv 和 test.csv"""
    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)
    print(f"Original validation samples: {len(df)}")

    # 分层拆分: 一半继续做 val, 一半做 test
    val_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df['label']
    )

    os.makedirs(output_dir, exist_ok=True)

    val_path = os.path.join(output_dir, 'val.csv')
    test_path = os.path.join(output_dir, 'test.csv')

    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print(f"\nSplit complete:")
    print(f"  Val:  {len(val_df)} samples -> {val_path}")
    print(f"  Test: {len(test_df)} samples -> {test_path}")

    # 打印类别分布
    print(f"\nVal label distribution:\n{val_df['label'].value_counts().sort_index().to_dict()}")
    print(f"Test label distribution:\n{test_df['label'].value_counts().sort_index().to_dict()}")


if __name__ == "__main__":
    input_path = os.path.join(PROJECT_ROOT, "data", "val.csv")
    output_dir = os.path.join(PROJECT_ROOT, "data")

    if not os.path.exists(input_path):
        print(f"Error: {input_path} not found!")
        sys.exit(1)

    # 检查是否已经拆分过（test.csv 已存在则跳过）
    test_path = os.path.join(output_dir, "test.csv")
    if os.path.exists(test_path):
        print(f"test.csv already exists at {test_path}, skipping split.")
        print("  data/val.csv  - exists")
        print("  data/test.csv - exists")
        sys.exit(0)

    split_val_into_val_test(input_path, output_dir)