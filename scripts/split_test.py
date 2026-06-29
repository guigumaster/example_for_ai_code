"""
从 val.csv 中拆分出测试集 (test.csv)

原验证集: 8401 行（含表头）
拆分后:
  - val.csv:   ~4200 行（新验证集）
  - test.csv:  ~4200 行（测试集，完全不参与训练/调参）
"""
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
VAL_CSV = DATA_DIR / 'val.csv'

VAL_OUT = DATA_DIR / 'val.csv'       # 覆盖原文件
TEST_OUT = DATA_DIR / 'test.csv'     # 新文件

# 读取
df = pd.read_csv(VAL_CSV)
print(f"原始 val.csv: {len(df)} 行")

# 按标签分层采样，保持各类别比例
from sklearn.model_selection import train_test_split

y = df['label']
df_val, df_test = train_test_split(
    df,
    test_size=0.5,
    random_state=42,
    stratify=y,  # 保证各类别在 val/test 中的比例一致
)

# 保存
df_val.to_csv(VAL_OUT, index=False)
df_test.to_csv(TEST_OUT, index=False)

print(f"新 val.csv: {len(df_val)} 行")
print(f"新 test.csv: {len(df_test)} 行")
print("完成！")