"""
创建固定的3000条采样数据
"""

import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(PROJECT_ROOT)

print("=" * 60)
print("创建采样数据（3000条）")
print("=" * 60)

# 加载原始数据
df = pd.read_csv('data/preprocessed_data.csv')
print(f"原始数据: {len(df)}条")
print(f"原始标签分布: 负面{df['label'].value_counts().get(0,0)}, "
      f"中性{df['label'].value_counts().get(1,0)}, "
      f"正面{df['label'].value_counts().get(2,0)}")

# 分层采样3000条 - 修正
np.random.seed(42)

# 方法：使用 train_test_split 取 train 部分
# train_size=3000 表示取 3000 条作为采样数据
_, temp_indices = train_test_split(
    range(len(df)),
    test_size=3000,  # 改为 test_size=3000
    stratify=df['label'],
    random_state=42
)

# 上面取的是 test 部分，实际上我们需要的是那 3000 条
# 更清晰的方法：直接使用 sample
sampled_indices = df.groupby('label', group_keys=False).apply(
    lambda x: x.sample(n=int(3000 * len(x) / len(df)), random_state=42)
).index.tolist()

# 如果不够3000条，随机补充
if len(sampled_indices) < 3000:
    remaining = list(set(range(len(df))) - set(sampled_indices))
    np.random.seed(42)
    additional = np.random.choice(remaining, 3000 - len(sampled_indices), replace=False)
    sampled_indices.extend(additional)

sampled_indices = sorted(sampled_indices[:3000])

# 保存采样数据
sampled_df = df.iloc[sampled_indices].reset_index(drop=True)
sampled_df.to_csv('data/sampled_3000.csv', index=False)

# 保存索引
np.save('data/sampled_indices.npy', sampled_indices)

print(f"\n✅ 采样完成!")
print(f"   采样数据: {len(sampled_df)}条")
print(f"   保存位置: data/sampled_3000.csv")
print(f"   采样后标签分布: "
      f"负面{sampled_df['label'].value_counts().get(0,0)}, "
      f"中性{sampled_df['label'].value_counts().get(1,0)}, "
      f"正面{sampled_df['label'].value_counts().get(2,0)}")