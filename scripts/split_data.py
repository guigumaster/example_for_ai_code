"""
数据拆分脚本
将完整原始数据集（需用户提供）拆分为 train.csv 和 val.csv
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import os
import sys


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
    return train_path, val_path


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description='Split MNIST CSV data into train/val')
    parser.add_argument('--input', type=str, default=None,
                        help='Path to full CSV (must have label column). If not provided, show current status.')
    parser.add_argument('--output-dir', type=str, default='data',
                        help='Output directory for train.csv and val.csv')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Validation set proportion')
    args = parser.parse_args()

    if args.input:
        split_data(args.input, args.output_dir, test_size=args.test_size)
    else:
        # 显示当前状态
        data_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
        train_path = os.path.join(data_dir, 'train.csv')
        val_path = os.path.join(data_dir, 'val.csv')
        print("Current data status:")
        if os.path.exists(train_path):
            df_train = pd.read_csv(train_path)
            print(f"  data/train.csv - {len(df_train)} samples")
        if os.path.exists(val_path):
            df_val = pd.read_csv(val_path)
            print(f"  data/val.csv - {len(df_val)} samples")
