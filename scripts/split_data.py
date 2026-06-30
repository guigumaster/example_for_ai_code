"""
数据拆分脚本
将原始 CSV 拆分为 train.csv / val.csv / test.csv
当前 data/ 目录已有 train.csv (33600) 和 val.csv (8400),
需要从 train.csv 中再拆分出一部分作为 test.csv,
形成: train=25200, val=8400, test=8400
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import os
import sys
import argparse


def split_train_val_test(input_path, output_dir,
                         train_ratio=0.6, val_ratio=0.2, test_ratio=0.2,
                         random_state=42):
    """
    将原始 CSV 按比例拆分为 train / val / test
    如果输出文件已存在则跳过 (避免重复覆盖)
    """
    train_path = os.path.join(output_dir, 'train.csv')
    val_path = os.path.join(output_dir, 'val.csv')
    test_path = os.path.join(output_dir, 'test.csv')

    # 如果三个文件都已存在，跳过
    if all(os.path.exists(p) for p in [train_path, val_path, test_path]):
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        print(f"Data files already exist:")
        print(f"  Train: {len(train_df)} samples -> {train_path}")
        print(f"  Val:   {len(val_df)} samples -> {val_path}")
        print(f"  Test:  {len(test_df)} samples -> {test_path}")
        return

    print(f"Loading {input_path}...")
    df = pd.read_csv(input_path)
    total = len(df)
    print(f"Original: {total} samples")

    # Step 1: split into train+val and test
    test_size = test_ratio / (train_ratio + val_ratio + test_ratio)
    train_val, test = train_test_split(
        df, test_size=test_ratio, random_state=random_state, stratify=df['label']
    )

    # Step 2: split train+val into train and val
    val_size_from_tv = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val, test_size=val_size_from_tv, random_state=random_state,
        stratify=train_val['label']
    )

    os.makedirs(output_dir, exist_ok=True)

    train.to_csv(train_path, index=False)
    val.to_csv(val_path, index=False)
    test.to_csv(test_path, index=False)

    print(f"\nSplit complete:")
    print(f"  Train: {len(train)} samples -> {train_path}")
    print(f"  Val:   {len(val)} samples -> {val_path}")
    print(f"  Test:  {len(test)} samples -> {test_path}")


def split_existing_train(input_dir, test_size=0.25, random_state=42):
    """
    从已有的 train.csv 中拆分出一部分作为 test.csv
    适用于当前已有 train.csv (33600) 和 val.csv (8400) 的情况。
    拆分后: train ≈ 25200, test ≈ 8400, val 保持不变 (8400)
    """
    train_path = os.path.join(input_dir, 'train.csv')
    val_path = os.path.join(input_dir, 'val.csv')
    test_path = os.path.join(input_dir, 'test.csv')

    # 如果 test.csv 已存在，跳过
    if os.path.exists(test_path):
        train_df = pd.read_csv(train_path)
        val_df = pd.read_csv(val_path)
        test_df = pd.read_csv(test_path)
        print(f"Test set already exists:")
        print(f"  Train: {len(train_df)} samples")
        print(f"  Val:   {len(val_df)} samples")
        print(f"  Test:  {len(test_df)} samples")
        return

    print(f"Loading {train_path}...")
    df = pd.read_csv(train_path)
    print(f"Current train: {len(df)} samples")

    # 从 train 中拆出 test_size 比例作为测试集
    train, test = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df['label']
    )

    # 覆盖原 train.csv
    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)

    print(f"\nSplit complete:")
    print(f"  Train: {len(train)} samples -> {train_path}")
    print(f"  Test:  {len(test)} samples -> {test_path}")
    print(f"  Val:   unchanged -> {val_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split MNIST CSV into train/val/test")
    parser.add_argument('--input_dir', type=str, default=None,
                        help='Data directory (default: PROJECT_ROOT/data)')
    parser.add_argument('--input_csv', type=str, default=None,
                        help='Input CSV file for fresh split (default: None)')
    parser.add_argument('--mode', type=str, default='existing',
                        choices=['existing', 'fresh'],
                        help="'existing': split train.csv into train+test (keep val). "
                             "'fresh': split a single CSV into train/val/test.")
    args = parser.parse_args()

    # 自动推断项目根目录
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    data_dir = args.input_dir or os.path.join(project_root, 'data')

    if args.mode == 'fresh' and args.input_csv:
        split_train_val_test(args.input_csv, data_dir)
    else:
        split_existing_train(data_dir, test_size=0.25)

    print("\nDone. Data splits are ready for training.")