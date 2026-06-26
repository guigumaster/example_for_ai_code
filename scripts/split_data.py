"""
数据拆分脚本
将原始 train.csv 拆分为 train.csv 和 val.csv
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import os


def split_data(input_path, output_dir, test_size=0.2, random_state=42):
    """拆分数据集"""
    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)
    print(f"Original: {len(df)} samples")

    train_df, val_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df['label']
    )

    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, 'train.csv')
    val_path = os.path.join(output_dir, 'val.csv')

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)

    print(f"\nSplit complete:")
    print(f"  Train: {len(train_df)} samples -> {train_path}")
    print(f"  Val:   {len(val_df)} samples -> {val_path}")


if __name__ == "__main__":
    # 注意：此脚本仅用于初始拆分
    # 当前 data/train.csv 已经是拆分后的训练集
    print("Data already split. Current status:")
    print("  data/train.csv - 33,600 samples")
    print("  data/val.csv - 8,400 samples")
