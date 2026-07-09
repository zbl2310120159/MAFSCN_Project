"""
词云图生成
"""

import os
import sys
import pandas as pd
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
os.chdir(PROJECT_ROOT)
sys.path.append(str(PROJECT_ROOT))

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
plt.rcParams['axes.unicode_minus'] = False


def generate_wordcloud(texts, output_path, title=None, max_words=100):
    """生成词云图"""
    if not texts:
        return

    full_text = ' '.join(texts)

    wc = WordCloud(
        font_path='C:/Windows/Fonts/msyh.ttc',
        width=800,
        height=600,
        max_words=max_words,
        background_color='white',
        colormap='viridis'
    )

    try:
        wc.generate(full_text)
    except:
        # 如果字体找不到，使用默认
        wc = WordCloud(
            width=800, height=600, max_words=max_words,
            background_color='white'
        )
        wc.generate(full_text)

    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(wc, interpolation='bilinear')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=16)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def main():
    df = pd.read_csv('data/processed/all_comments_with_label.csv')

    pos_dir = Path("results/visualization/wordcloud/positive")
    neg_dir = Path("results/visualization/wordcloud/negative")
    pos_dir.mkdir(parents=True, exist_ok=True)
    neg_dir.mkdir(parents=True, exist_ok=True)

    # 生成整体词云
    all_pos = df[df['label'] == 2]['评论内容'].dropna().astype(str).tolist()
    all_neg = df[df['label'] == 0]['评论内容'].dropna().astype(str).tolist()

    generate_wordcloud(all_pos, pos_dir / "all_positive.png", "所有景区正面评论词云")
    generate_wordcloud(all_neg, neg_dir / "all_negative.png", "所有景区负面评论词云")

    # 生成各景区词云
    for scenic in df['来源景区'].unique():
        scenic_df = df[df['来源景区'] == scenic]

        pos_texts = scenic_df[scenic_df['label'] == 2]['评论内容'].dropna().astype(str).tolist()
        neg_texts = scenic_df[scenic_df['label'] == 0]['评论内容'].dropna().astype(str).tolist()

        if pos_texts:
            generate_wordcloud(pos_texts, pos_dir / f"{scenic}.png", f"{scenic} - 正面")
        if neg_texts:
            generate_wordcloud(neg_texts, neg_dir / f"{scenic}.png", f"{scenic} - 负面")

    print(f"✅ 正面词云: {pos_dir}")
    print(f"✅ 负面词云: {neg_dir}")


if __name__ == "__main__":
    main()