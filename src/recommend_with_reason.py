"""
带推荐理由的景区推荐系统
结合：BERT多分类推荐 + 情感分析 + 关键词提取
"""

import os
import sys
import socket
import torch
import pandas as pd
import numpy as np
from collections import Counter
from transformers import BertTokenizer
import joblib

# ============================================================
# 切换到项目根目录（参考 interactive_recommend.py）
# ============================================================
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)
print("当前工作目录:", os.getcwd())
print("data目录存在:", os.path.exists('data'))
print("data/preprocessed_data.csv存在:", os.path.exists('data/preprocessed_data.csv'))
# 添加到 Python 路径
sys.path.append(PROJECT_ROOT)

from train_recommend import BERTMultiClassifier

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================
# 加载模型和数据
# ============================================================
def load_all():
    """加载所有需要的模型和数据"""

    # 数据（现在在项目根目录下，可以找到）
    df = pd.read_csv(r'D:\PyCharm\Project\MAFSCN_Project\MAFSCN_Project\data\preprocessed_data.csv')
    scenic_names = df['来源景区'].unique().tolist()

    # BERT（本地路径）
    BERT_PATH = os.path.join(PROJECT_ROOT, 'bert-base-chinese')
    tokenizer = BertTokenizer.from_pretrained(BERT_PATH)

    # 推荐模型
    model = BERTMultiClassifier(len(scenic_names), bert_model_name=BERT_PATH).to(device)
    model_path = os.path.join(PROJECT_ROOT, 'results/models/bert_recommend_model.pth')
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✅ 模型加载成功: {model_path}")
    else:
        print(f"❌ 模型文件不存在: {model_path}")
    model.eval()

    # 编码器
    encoder_path = os.path.join(PROJECT_ROOT, 'results/models/label_encoder.pkl')
    label_encoder = joblib.load(encoder_path) if os.path.exists(encoder_path) else None
    if label_encoder:
        print(f"✅ 编码器加载成功: {encoder_path}")

    return df, scenic_names, tokenizer, model, label_encoder


# ============================================================
# 提取景区关键词
# ============================================================
def get_scenic_keywords(df, scenic_name, label=None, top_n=10):
    """提取景区评论中的高频关键词"""
    scenic_df = df[df['来源景区'] == scenic_name]
    if label is not None:
        scenic_df = scenic_df[scenic_df['label'] == label]

    texts = scenic_df['segmented'].astype(str).tolist()
    all_words = ' '.join(texts).split()

    stopwords = {'的', '了', '是', '在', '和', '有', '我', '这', '也', '不', '都', '就',
                 '很', '还', '一个', '非常', '真的', '感觉', '地方', '景区', '景点',
                 '值得', '不错', '体验', '讲解', '导游', '很多', '好玩', '推荐',
                 '没有', '不要', '可以', '就是', '还是', '一次', '时间'}

    words = [w for w in all_words if w not in stopwords and len(w) >= 2]
    counter = Counter(words)
    return counter.most_common(top_n)


# ============================================================
# 获取代表性评论
# ============================================================
def get_representative_comments(df, scenic_name, label=None, n=3):
    """获取景区的代表性评论"""
    scenic_df = df[df['来源景区'] == scenic_name]
    if label is not None:
        scenic_df = scenic_df[scenic_df['label'] == label]

    texts = scenic_df['评论内容'].dropna().astype(str).tolist()
    texts = [t for t in texts if len(t) > 10]
    texts.sort(key=len, reverse=True)

    return texts[:n]


# ============================================================
# 核心：推荐 + 理由
# ============================================================
def recommend_with_reason(text, df, scenic_names, tokenizer, model, top_k=5):
    """推荐景区并生成理由"""

    # 推荐
    encoding = tokenizer(text, truncation=True, padding='max_length', max_length=128, return_tensors='pt')
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=1)
        top_probs, top_indices = torch.topk(probs, k=top_k, dim=1)

    results = []

    for i in range(top_k):
        idx = top_indices[0][i].item()
        prob = top_probs[0][i].item()
        name = scenic_names[idx]

        # 提取该景区信息
        scenic_df = df[df['来源景区'] == name]
        total = len(scenic_df)
        pos = len(scenic_df[scenic_df['label'] == 2])
        pos_rate = pos / total if total > 0 else 0

        pos_keywords = get_scenic_keywords(df, name, label=2, top_n=6)
        neg_keywords = get_scenic_keywords(df, name, label=0, top_n=4)
        sample_comments = get_representative_comments(df, name, label=2, n=2)

        # 生成推荐理由
        reason_parts = []

        if pos_rate > 0.8:
            reason_parts.append(f"好评率达{pos_rate:.1%}")
        elif pos_rate > 0.7:
            reason_parts.append(f"好评率{pos_rate:.1%}")

        if pos_keywords:
            keywords_str = '、'.join([w for w, _ in pos_keywords[:4]])
            reason_parts.append(f"游客常提「{keywords_str}」")

        if neg_keywords:
            neg_str = '、'.join([w for w, _ in neg_keywords[:2]])
            reason_parts.append(f"⚠️ 部分游客提及「{neg_str}」")

        reason = '；'.join(reason_parts) if reason_parts else "该景区符合您的需求"

        results.append({
            '景区': name,
            '置信度': prob,
            '好评率': pos_rate,
            '正面关键词': [w for w, _ in pos_keywords[:6]],
            '负面关键词': [w for w, _ in neg_keywords[:4]],
            '推荐理由': reason,
            '热门评论': sample_comments[:2] if sample_comments else []
        })

    return results


# ============================================================
# 主程序
# ============================================================
def main():
    print("\n" + "=" * 60)
    print("🏔️ 景区智能推荐系统（带推荐理由）")
    print("=" * 60)

    # 加载
    df, scenic_names, tokenizer, model, label_encoder = load_all()
    print(f"已加载 {len(scenic_names)} 个景区")

    # 显示Web服务访问地址（局域网其他电脑可访问）
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        local_ip = s.getsockname()[0]
        s.close()
        print(f"  🌐 Web服务 - 本机访问: http://127.0.0.1:5000")
    except Exception:
        print(f"  🌐 Web服务 - 本机访问: http://127.0.0.1:5000")


    print("输入一段描述，系统将推荐最匹配的景区并给出理由")
    print("输入 'quit' 退出\n")

    while True:
        text = input("\n🔍 请输入您的需求: ").strip()
        if text.lower() in ['quit', 'exit', 'q']:
            print("👋 再见！")
            break
        if not text:
            continue

        results = recommend_with_reason(text, df, scenic_names, tokenizer, model)

        print("\n🌟 推荐结果:")
        for i, r in enumerate(results, 1):
            print(f"\n{i}. 🏔️ {r['景区']} (置信度: {r['置信度']:.2%})")
            print(f"   好评率: {r['好评率']:.1%}")
            print(f"   💡 {r['推荐理由']}")
            if r['热门评论']:
                print(f"   💬 \"{r['热门评论'][0][:50]}...\"")


if __name__ == "__main__":
    main()