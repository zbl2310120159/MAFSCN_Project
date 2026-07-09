"""
评估BERT多分类推荐模型
生成混淆矩阵、分类报告、推荐示例
"""

import os
import sys
import re
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder
from transformers import BertTokenizer, BertModel
from torch.utils.data import Dataset, DataLoader
import joblib

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ============================================================
# 停用词表（与训练时保持一致）
# ============================================================
STOP_WORDS = [
    '的', '了', '是', '在', '和', '有', '我', '这', '也', '不', '都', '就',
    '很', '还', '一个', '非常', '真的', '感觉', '地方', '景区', '景点',
    '值得', '不错', '体验', '讲解', '导游', '很多', '好玩', '推荐',
    '可以去', '下次', '还会', '再来', '一次', '时间', '可以', '比较',
    '有点', '特别', '超级', '真的', '非常', '挺', '很', '太',
    '一下', '一直', '已经', '还有', '只有', '只要', '由于', '于是',
    '虽然', '然而', '而且', '或者', '就是', '只是', '还是', '又',
    '才', '哦', '吧', '呢', '啦', '嘛', '呀', '啊', '嗯',
    '没有', '不要', '不是', '不会', '不能', '不用', '不太', '不怎么',
    '可能', '应该', '需要', '想要', '觉得', '感觉', '希望', '建议',
    '玩', '去', '来', '看', '走', '过', '到', '里', '上', '下',
    '个', '些', '都', '也', '还', '就', '又', '再', '更', '最'
]

def clean_text(text):
    """与训练时完全相同的清洗函数"""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\b\d+\b', '', text)
    text = re.sub(r'\b[a-zA-Z]\b', '', text)
    words = text.split()
    filtered = []
    for w in words:
        w = w.strip()
        if len(w) <= 1:
            continue
        if w in STOP_WORDS:
            continue
        if w.isdigit():
            continue
        filtered.append(w)
    return ' '.join(filtered)


# ============================================================
# 数据集类（与训练时保持一致）
# ============================================================
class ScenicDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=128):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len
    
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer(
            text, truncation=True, padding='max_length',
            max_length=self.max_len, return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }


# ============================================================
# BERT多分类模型
# ============================================================
class BERTMultiClassifier(torch.nn.Module):
    def __init__(self, num_classes, bert_model_name='bert-base-chinese', dropout=0.3):
        super(BERTMultiClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.dropout = torch.nn.Dropout(dropout)
        self.classifier = torch.nn.Linear(768, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits


# ============================================================
# 评估函数
# ============================================================
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    return all_preds, all_labels


# ============================================================
# 主程序
# ============================================================
def main():
    print("=" * 60)
    print("BERT多分类推荐模型 - 评估（使用清洗后数据）")
    print("=" * 60)
    
    # 1. 加载数据
    df = pd.read_csv('data/preprocessed_data.csv')
    scenic_names = df['来源景区'].unique().tolist()
    print(f"景区数: {len(scenic_names)}个")
    
    # 2. 清洗数据（与训练时完全一致）
    print("清洗数据...")
    df['cleaned_text'] = df['segmented'].apply(clean_text)
    
    # 过滤短评论
    df['word_count'] = df['cleaned_text'].str.split().str.len()
    df = df[df['word_count'] >= 5]
    df = df[df['cleaned_text'].str.len() > 0]
    df = df.drop_duplicates(subset=['cleaned_text'])
    
    # 样本均衡（与训练一致）
    MIN_SAMPLES = 500
    df_list = []
    for scenic in df['来源景区'].unique():
        scenic_df = df[df['来源景区'] == scenic]
        if len(scenic_df) < MIN_SAMPLES:
            additional = scenic_df.sample(
                n=MIN_SAMPLES - len(scenic_df), replace=True, random_state=42
            )
            scenic_df = pd.concat([scenic_df, additional])
        df_list.append(scenic_df)
    df = pd.concat(df_list, ignore_index=True)
    
    print(f"清洗后数据量: {len(df)}条")
    
    # 3. 加载编码器
    label_encoder = joblib.load('results/models/label_encoder.pkl')
    print("✅ 编码器加载成功")
    
    # 4. 加载模型
    tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
    model = BERTMultiClassifier(len(scenic_names)).to(device)
    model.load_state_dict(torch.load('results/models/bert_recommend_model.pth', map_location=device))
    model.eval()
    print("✅ 模型加载成功")
    
    # 5. 准备测试集
    from sklearn.model_selection import train_test_split
    texts = df['cleaned_text'].astype(str).tolist()
    labels = label_encoder.transform(df['来源景区'])
    
    _, X_test, _, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"测试集大小: {len(X_test)}条")
    
    test_dataset = ScenicDataset(X_test, y_test, tokenizer, 128)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 6. 预测
    preds, true_labels = evaluate(model, test_loader, device)
    
    # 7. 混淆矩阵
    print("\n生成混淆矩阵...")
    plt.figure(figsize=(14, 12))
    cm = confusion_matrix(true_labels, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=scenic_names, yticklabels=scenic_names,
                annot_kws={'size': 8})
    plt.title('混淆矩阵 - BERT多分类推荐模型', fontsize=16)
    plt.xlabel('预测', fontsize=12)
    plt.ylabel('真实', fontsize=12)
    plt.xticks(rotation=45, ha='right', fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()
    os.makedirs('results/figures', exist_ok=True)
    plt.savefig('results/figures/bert_confusion_matrix.png', dpi=150)
    plt.close()
    print("✅ 混淆矩阵已保存")
    
    # 8. 分类报告
    report = classification_report(true_labels, preds, target_names=scenic_names)
    print("\n" + "=" * 60)
    print("分类报告")
    print("=" * 60)
    print(report)
    
    with open('results/bert_classification_report.txt', 'w', encoding='utf-8') as f:
        f.write("BERT多分类推荐模型 - 分类报告（清洗后数据）\n")
        f.write("=" * 60 + "\n\n")
        f.write(report)
    print("✅ 分类报告已保存")


if __name__ == "__main__":
    main()