"""
合并所有景区的原始数据（包括差评补充）
输出：合并后的完整数据文件
"""

import os
import sys
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
os.chdir(PROJECT_ROOT)
sys.path.append(str(PROJECT_ROOT))

print("=" * 60)
print("数据合并处理")
print("=" * 60)


def load_all_raw_data():
    """加载所有原始数据（包括差评补充）"""

    raw_dir = Path("data/raw")
    all_dfs = []

    main_files = [f for f in raw_dir.glob("*.xlsx") if "差评" not in f.name]

    for main_file in main_files:
        scenic_name = main_file.stem
        print(f"\n处理: {scenic_name}")

        df_main = pd.read_excel(main_file)
        print(f"  主文件: {len(df_main)} 条")

        neg_file = raw_dir / f"{scenic_name}差评.xlsx"
        if neg_file.exists():
            df_neg = pd.read_excel(neg_file)
            print(f"  差评文件: {len(df_neg)} 条")
            df_combined = pd.concat([df_main, df_neg], ignore_index=True)
            df_combined = df_combined.drop_duplicates(subset=['评论ID'])
            print(f"  合并后: {len(df_combined)} 条")
        else:
            df_combined = df_main

        df_combined['来源景区'] = scenic_name
        all_dfs.append(df_combined)

    df_all = pd.concat(all_dfs, ignore_index=True)
    print(f"\n总数据量: {len(df_all)} 条")
    print(f"景区数: {df_all['来源景区'].nunique()} 个")

    return df_all


def generate_label(df):
    """根据综合评分生成情感标签"""

    def get_label(score):
        if pd.isna(score):
            return 1
        if score <= 2:
            return 0
        elif score == 3:
            return 1
        else:
            return 2

    df['label'] = df['综合评分'].apply(get_label)
    return df


def basic_statistics(df):
    """生成基础统计信息"""
    stats = []
    for scenic in df['来源景区'].unique():
        scenic_df = df[df['来源景区'] == scenic]
        total = len(scenic_df)
        pos = len(scenic_df[scenic_df['label'] == 2])
        neu = len(scenic_df[scenic_df['label'] == 1])
        neg = len(scenic_df[scenic_df['label'] == 0])
        stats.append({
            '景区': scenic,
            '总评论': total,
            '正面': pos,
            '中性': neu,
            '负面': neg,
            '正面率': pos / total if total > 0 else 0
        })

    stats_df = pd.DataFrame(stats)
    stats_df = stats_df.sort_values('正面率', ascending=False)
    return stats_df


def main():
    # 1. 加载数据
    df = load_all_raw_data()

    # 2. 生成标签
    df = generate_label(df)

    # 3. 统计
    stats_df = basic_statistics(df)

    # 4. 保存
    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_dir / "all_comments_with_label.csv", index=False, encoding='utf-8-sig')
    stats_df.to_csv(output_dir / "statistics.csv", index=False, encoding='utf-8-sig')

    print(f"\n标签分布:")
    print(f"  正面(2): {len(df[df['label'] == 2])} 条")
    print(f"  中性(1): {len(df[df['label'] == 1])} 条")
    print(f"  负面(0): {len(df[df['label'] == 0])} 条")
    print(f"\n✅ 已保存到 data/processed/")

    return df, stats_df


if __name__ == "__main__":
    main()