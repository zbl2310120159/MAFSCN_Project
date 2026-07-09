"""
交互式景区推荐系统
基于训练好的BERT多分类模型
"""

import os
import sys
import torch
import pandas as pd
from transformers import BertTokenizer
import joblib

# 项目根目录（绝对路径）
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

# 数据路径
df = pd.read_csv('data/preprocessed_data.csv')

# BERT路径（本地）
BERT_PATH = os.path.join(PROJECT_ROOT, 'bert-base-chinese')

# 模型路径
MODEL_PATH = os.path.join(PROJECT_ROOT, 'results/models/bert_recommend_model.pth')
ENCODER_PATH = os.path.join(PROJECT_ROOT, 'results/models/label_encoder.pkl')

from train_recommend import BERTMultiClassifier

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# 使用绝对路径加载所有文件
# ============================================================

# 1. 数据文件


scenic_names = df['来源景区'].unique().tolist()

# 2. BERT 模型（本地路径）

tokenizer = BertTokenizer.from_pretrained(BERT_PATH)

# 3. 创建模型并传入本地 BERT 路径
model = BERTMultiClassifier(len(scenic_names), bert_model_name=BERT_PATH).to(device)

# 4. 加载训练好的模型权重
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f"✅ 模型加载成功: {MODEL_PATH}")
else:
    print(f"❌ 模型文件不存在: {MODEL_PATH}")
model.eval()

# 5. 加载编码器

if os.path.exists(ENCODER_PATH):
    label_encoder = joblib.load(ENCODER_PATH)
    print(f"✅ 编码器加载成功: {ENCODER_PATH}")
else:
    print(f"❌ 编码器不存在: {ENCODER_PATH}")
    label_encoder = None


def recommend(text, top_k=5):
    """输入文本，推荐景区"""
    encoding = tokenizer(
        text,
        truncation=True,
        padding='max_length',
        max_length=128,
        return_tensors='pt'
    )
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
        results.append({'景区': name, '置信度': prob})
    return results


def main():
    print("\n" + "=" * 60)
    print("🏔️ 景区智能推荐系统（基于BERT多分类）")
    print("参考：谭鸿博等（2025）")
    print("=" * 60)
    print(f"已加载 {len(scenic_names)} 个景区")
    print("输入一段描述，系统将推荐最匹配的景区")
    print("输入 'quit' 退出\n")

    while True:
        text = input("\n🔍 请输入您的需求: ").strip()

        if text.lower() in ['quit', 'exit', 'q']:
            print("👋 再见！")
            break

        if not text:
            continue

        results = recommend(text)

        print("\n🌟 推荐结果:")
        for i, r in enumerate(results, 1):
            print(f"  {i}. {r['景区']} (置信度: {r['置信度']:.2%})")


if __name__ == "__main__":
    main()