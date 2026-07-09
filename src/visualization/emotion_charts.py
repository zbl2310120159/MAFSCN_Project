"""
情感分布可视化：饼图、柱状图
"""

import os
import sys
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
os.chdir(PROJECT_ROOT)
sys.path.append(str(PROJECT_ROOT))

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def plot_pie_charts(df):
    """为每个景区生成情感分布饼图"""
    output_dir = Path("results/visualization/emotion_distribution/pie_charts")
    output_dir.mkdir(parents=True, exist_ok=True)

    colors = ['#FF6B6B', '#FFD93D', '#6BCB77']
    labels = ['负面', '中性', '正面']

    for scenic in df['来源景区'].unique():
        scenic_df = df[df['来源景区'] == scenic]
        counts = [
            len(scenic_df[scenic_df['label'] == 0]),
            len(scenic_df[scenic_df['label'] == 1]),
            len(scenic_df[scenic_df['label'] == 2])
        ]

        fig, ax = plt.subplots(figsize=(8, 8))
        wedges, texts, autotexts = ax.pie(
            counts, labels=labels, colors=colors,
            autopct='%1.1f%%', startangle=90
        )
        ax.set_title(f'{scenic} - 情感分布', fontsize=16)

        plt.tight_layout()
        plt.savefig(output_dir / f"{scenic}.png", dpi=150, bbox_inches='tight')
        plt.close()

    print(f"✅ 饼图已保存: {output_dir}")


def plot_bar_charts(df):
    """生成所有景区的情感分布柱状图"""
    output_dir = Path("results/visualization/emotion_distribution/bar_charts")
    output_dir.mkdir(parents=True, exist_ok=True)

    # 按景区统计
    stats = []
    for scenic in df['来源景区'].unique():
        scenic_df = df[df['来源景区'] == scenic]
        stats.append({
            '景区': scenic,
            '负面': len(scenic_df[scenic_df['label'] == 0]),
            '中性': len(scenic_df[scenic_df['label'] == 1]),
            '正面': len(scenic_df[scenic_df['label'] == 2])
        })

    stats_df = pd.DataFrame(stats)
    stats_df = stats_df.sort_values('正面', ascending=False)

    x = np.arange(len(stats_df))
    width = 0.25

    fig, ax = plt.subplots(figsize=(14, 8))
    ax.bar(x - width, stats_df['负面'], width, label='负面', color='#FF6B6B')
    ax.bar(x, stats_df['中性'], width, label='中性', color='#FFD93D')
    ax.bar(x + width, stats_df['正面'], width, label='正面', color='#6BCB77')

    ax.set_xlabel('景区', fontsize=12)
    ax.set_ylabel('评论数量', fontsize=12)
    ax.set_title('各景区情感分布对比', fontsize=16)
    ax.set_xticks(x)
    ax.set_xticklabels(stats_df['景区'], rotation=45, ha='right')
    ax.legend()

    plt.tight_layout()
    plt.savefig(output_dir / "all_scenic_comparison.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✅ 柱状图已保存: {output_dir}")


def plot_positive_rate(df):
    """生成各景区正面率排序图"""
    output_dir = Path("results/visualization/comparison")
    output_dir.mkdir(parents=True, exist_ok=True)

    stats = []
    for scenic in df['来源景区'].unique():
        scenic_df = df[df['来源景区'] == scenic]
        total = len(scenic_df)
        pos = len(scenic_df[scenic_df['label'] == 2])
        stats.append({'景区': scenic, '正面率': pos / total if total > 0 else 0})

    stats_df = pd.DataFrame(stats)
    stats_df = stats_df.sort_values('正面率', ascending=True)

    colors = ['#6BCB77' if p > 0.8 else '#FFD93D' if p > 0.7 else '#FF6B6B' for p in stats_df['正面率']]

    fig, ax = plt.subplots(figsize=(12, 8))
    bars = ax.barh(stats_df['景区'], stats_df['正面率'], color=colors)
    ax.set_xlabel('正面率', fontsize=12)
    ax.set_title('各景区正面率排名', fontsize=16)

    for bar, rate in zip(bars, stats_df['正面率']):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{rate:.1%}', va='center', fontsize=10)

    plt.tight_layout()
    plt.savefig(output_dir / "positive_rate_ranking.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✅ 正面率排名图已保存: {output_dir}")


def main():
    df = pd.read_csv('data/processed/all_comments_with_label.csv')

    plot_pie_charts(df)
    plot_bar_charts(df)
    plot_positive_rate(df)
    print("\n✅ 情感分布图表生成完成！")


if __name__ == "__main__":
    main()