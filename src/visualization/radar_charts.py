"""
景区画像雷达图
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
os.chdir(PROJECT_ROOT)
sys.path.append(str(PROJECT_ROOT))

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def calculate_dimensions(df):
    """计算各景区的维度得分"""
    dimensions = ['风景', '服务', '价格', '设施', '体验']
    keywords = {
        '风景': ['风景', '景色', '景观', '自然', '天池', '雪山', '云海', '冰雕'],
        '服务': ['服务', '态度', '热情', '专业', '导游', '讲解'],
        '价格': ['价格', '门票', '性价比', '便宜', '贵', '划算', '超值'],
        '设施': ['设施', '项目', '索道', '滑梯', '电梯', '厕所', '交通'],
        '体验': ['好玩', '有趣', '震撼', '值得', '推荐', '开心', '难忘']
    }

    results = {}

    for scenic in df['来源景区'].unique():
        scenic_df = df[df['来源景区'] == scenic]
        texts = scenic_df['评论内容'].dropna().astype(str).tolist()
        full_text = ' '.join(texts)

        scores = {}
        for dim, words in keywords.items():
            count = sum(full_text.count(w) for w in words)
            # 归一化到 0-1
            scores[dim] = min(count / 10, 1.0)

        results[scenic] = scores

    return results


def plot_radar_charts(dimension_scores):
    """绘制雷达图"""
    output_dir = Path("results/visualization/radar")
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = list(dimension_scores[list(dimension_scores.keys())[0]].keys())
    N = len(labels)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#FF9FF3', '#54A0FF', '#5F27CD',
              '#FF9F43', '#00D2D3', '#1DD1A1']

    fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(polar=True))

    for i, (scenic, scores) in enumerate(dimension_scores.items()):
        values = [scores[label] for label in labels]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=scenic, color=colors[i % len(colors)])
        ax.fill(angles, values, alpha=0.1, color=colors[i % len(colors)])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylim(0, 1)
    ax.set_title('各景区画像雷达图', fontsize=16, pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    plt.savefig(output_dir / "all_scenic_radar.png", dpi=150, bbox_inches='tight')
    plt.close()

    print(f"✅ 雷达图已保存: {output_dir}")


def main():
    df = pd.read_csv('data/processed/all_comments_with_label.csv')
    dimension_scores = calculate_dimensions(df)
    plot_radar_charts(dimension_scores)


if __name__ == "__main__":
    main()