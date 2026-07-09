"""
提取各景区的高频关键词
"""

import os
import sys
import pandas as pd
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent.parent
os.chdir(PROJECT_ROOT)
sys.path.append(str(PROJECT_ROOT))


def extract_keywords(df, top_n=15):
    """提取各景区正面和负面的高频关键词"""

    stopwords = {'的', '了', '是', '在', '和', '有', '我', '这', '也', '不', '都', '就',
                 '很', '还', '一个', '非常', '真的', '感觉', '地方', '景区', '景点',
                 '值得', '不错', '体验', '讲解', '导游', '很多', '好玩', '推荐',
                 '没有', '不要', '可以', '就是', '还是', '一次', '时间', '一次',
                 '去了', '看到', '但是', '还是', '然后', '因为', '所以', '如果',
                 '已经', '觉得', '真的', '特别', '超级', '非常', '挺', '太', '比较'}

    results = []

    for scenic in df['来源景区'].unique():
        scenic_df = df[df['来源景区'] == scenic]

        # 正面关键词
        pos_texts = scenic_df[scenic_df['label'] == 2]['评论内容'].dropna().astype(str).tolist()
        pos_words = ' '.join(pos_texts).split()
        pos_words = [w for w in pos_words if w not in stopwords and len(w) >= 2]
        pos_counter = Counter(pos_words)

        # 负面关键词
        neg_texts = scenic_df[scenic_df['label'] == 0]['评论内容'].dropna().astype(str).tolist()
        neg_words = ' '.join(neg_texts).split()
        neg_words = [w for w in neg_words if w not in stopwords and len(w) >= 2]
        neg_counter = Counter(neg_words)

        results.append({
            '景区': scenic,
            '正面关键词': '、'.join([w for w, _ in pos_counter.most_common(top_n)]),
            '负面关键词': '、'.join([w for w, _ in neg_counter.most_common(top_n)])
        })

    return pd.DataFrame(results)


def main():
    df = pd.read_csv('data/processed/all_comments_with_label.csv')
    keywords_df = extract_keywords(df)

    output_dir = Path("data/processed")
    output_dir.mkdir(parents=True, exist_ok=True)
    keywords_df.to_csv(output_dir / "scenic_keywords.csv", index=False, encoding='utf-8-sig')

    print(f"✅ 关键词已保存到 data/processed/scenic_keywords.csv")
    print(f"   {len(keywords_df)} 个景区")


if __name__ == "__main__":
    main()