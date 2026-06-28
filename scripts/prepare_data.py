"""
数据准备脚本
将 val.csv 拆分为验证集 (val.csv) 和测试集 (test.csv)，各占 50%
并生成带标签的测试集供评估使用
"""

import pandas as pd
from sklearn.model_selection import train_test_split
import os
import sys

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, 'data')


def prepare_data(val_path=None, random_state=42, test_size=0.5):
    """
    拆分验证集为 val 和 test (带标签)

    Args:
        val_path: val.csv 路径
        random_state: 随机种子
        test_size: 测试集比例
    """
    if val_path is None:
        val_path = os.path.join(DATA_DIR, 'val.csv')

    print(f"Loading {val_path}...")
    df = pd.read_csv(val_path)
    print(f"Original val samples: {len(df)}")

    # 按标签分层抽样，确保类别分布一致
    new_val_df, test_df = train_test_split(
        df, test_size=test_size, random_state=random_state, stratify=df['label']
    )

    # 保存新的 val.csv 和 test.csv
    val_out = os.path.join(DATA_DIR, 'val.csv')
    test_out = os.path.join(DATA_DIR, 'test.csv')

    new_val_df.to_csv(val_out, index=False)
    test_df.to_csv(test_out, index=False)

    print(f"\nSplit complete:")
    print(f"  New Val:  {len(new_val_df)} samples -> {val_out}")
    print(f"  Test:     {len(test_df)} samples -> {test_out}")
    print(f"\nLabel distribution in Test:")
    print(test_df['label'].value_counts().sort_index())

    return val_out, test_out


if __name__ == "__main__":
    prepare_data()