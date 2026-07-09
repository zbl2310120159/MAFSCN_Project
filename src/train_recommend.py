"""
基于BERT多分类的景区推荐系统
参考：谭鸿博等（2025）基于在线评论与深度学习的旅游目的地推荐模型
优化：训练轮数 + 数据清洗
"""

import os
import sys
import re
import torch
import torch.nn as nn
from torch.optim import AdamW
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

# 设置项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


# ============================================================
# 增强停用词表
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
    """
    增强文本清洗
    1. 去除多余空格
    2. 去除单独的数字
    3. 去除单字词
    4. 过滤停用词
    """
    if not isinstance(text, str):
        return ""
    
    text = text.strip()
    # 去除多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    # 去除单独的数字（如 "2小时" 保留，但单独的 "2" 去除）
    text = re.sub(r'\b\d+\b', '', text)
    # 去除单独的英文字母（如 "e" "i" 等）
    text = re.sub(r'\b[a-zA-Z]\b', '', text)
    
    # 分词并过滤
    words = text.split()
    # 过滤：去除停用词、去除单字词、去除纯数字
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
# 1. 数据集类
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
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_len,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }


# ============================================================
# 2. BERT多分类模型
# ============================================================
class BERTMultiClassifier(nn.Module):
    def __init__(self, num_classes, bert_model_name='bert-base-chinese', dropout=0.3):
        super(BERTMultiClassifier, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(768, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled = outputs.pooler_output
        pooled = self.dropout(pooled)
        logits = self.classifier(pooled)
        return logits


# ============================================================
# 3. 训练和评估函数
# ============================================================
def train_epoch(model, loader, optimizer, scheduler, criterion, device):
    model.train()
    total_loss = 0
    for batch in tqdm(loader, desc="训练"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        logits = model(input_ids, attention_mask)
        loss = criterion(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
    
    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="评估"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    return all_preds, all_labels


def calculate_top5_accuracy(model, loader, device):
    """计算Top5准确率"""
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Top5评估"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)
            top5_preds = torch.topk(probs, k=5, dim=1).indices
            
            for i, label in enumerate(labels):
                if label in top5_preds[i]:
                    correct += 1
                total += 1
    
    return correct / total


# ============================================================
# 4. 主程序
# ============================================================
def main():
    print("=" * 60)
    print("基于BERT多分类的景区推荐系统（优化版）")
    print("优化：数据清洗 + 10轮训练")
    print("参考：谭鸿博等（2025）")
    print("=" * 60)
    
    # ===== 配置 =====
    BERT_MODEL = 'bert-base-chinese'
    MAX_LEN = 128
    BATCH_SIZE = 32
    EPOCHS = 20                     # 方法一：从5轮增加到10轮
    LEARNING_RATE = 2e-5
    
    # ===== 1. 加载数据 =====
    print("\n[1/7] 加载数据...")
    df = pd.read_csv('data/preprocessed_data.csv')
    print(f"原始数据量: {len(df)}条")
    
    # ===== 2. 数据清洗（方法二） =====
    print("\n[2/7] 数据清洗...")
    
    # 2.1 清洗文本
    print("  清洗评论文本...")
    df['cleaned_text'] = df['segmented'].apply(clean_text)
    
    # 2.2 过滤短评论（少于5个词）
    df['word_count'] = df['cleaned_text'].str.split().str.len()
    before = len(df)
    df = df[df['word_count'] >= 5]
    print(f"  过滤短评论: {before} -> {len(df)}条 (删除{before - len(df)}条)")
    
    # 2.3 过滤空文本
    before = len(df)
    df = df[df['cleaned_text'].str.len() > 0]
    print(f"  过滤空文本: {before} -> {len(df)}条 (删除{before - len(df)}条)")
    
    # 2.4 去除重复文本
    before = len(df)
    df = df.drop_duplicates(subset=['cleaned_text'])
    print(f"  去重: {before} -> {len(df)}条 (删除{before - len(df)}条)")
    
    # 2.5 按景区保持样本均衡（每个景区最多2800条，最少500条）
    scenic_counts = df['来源景区'].value_counts()
    print(f"\n各景区清洗后样本数:")
    for name, count in scenic_counts.items():
        print(f"  {name}: {count}条")
    
    # 对样本过少的景区进行过采样（补充到至少500条）
    MIN_SAMPLES = 500
    df_list = []
    for scenic in df['来源景区'].unique():
        scenic_df = df[df['来源景区'] == scenic]
        if len(scenic_df) < MIN_SAMPLES:
            # 过采样补充
            additional = scenic_df.sample(n=MIN_SAMPLES - len(scenic_df), replace=True, random_state=42)
            scenic_df = pd.concat([scenic_df, additional])
        df_list.append(scenic_df)
    df = pd.concat(df_list, ignore_index=True)
    
    print(f"\n均衡后各景区样本数:")
    for name in df['来源景区'].unique():
        print(f"  {name}: {len(df[df['来源景区'] == name])}条")
    
    # ===== 3. 准备训练数据 =====
    print("\n[3/7] 准备训练数据...")
    texts = df['cleaned_text'].astype(str).tolist()
    scenic_names = df['来源景区'].unique().tolist()
    
    # 标签编码
    label_encoder = LabelEncoder()
    labels = label_encoder.fit_transform(df['来源景区'])
    
    print(f"总评论数: {len(texts)}条")
    print(f"景区数: {len(scenic_names)}个")
    
    # ===== 4. 划分数据集 =====
    print("\n[4/7] 划分数据集...")
    X_temp, X_test, y_temp, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.125, random_state=42, stratify=y_temp
    )
    
    print(f"训练集: {len(X_train)}条")
    print(f"验证集: {len(X_val)}条")
    print(f"测试集: {len(X_test)}条")
    
    # ===== 5. 创建数据加载器 =====
    print("\n[5/7] 创建数据加载器...")
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL)
    
    train_dataset = ScenicDataset(X_train, y_train, tokenizer, MAX_LEN)
    val_dataset = ScenicDataset(X_val, y_val, tokenizer, MAX_LEN)
    test_dataset = ScenicDataset(X_test, y_test, tokenizer, MAX_LEN)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # ===== 6. 创建模型 =====
    print("\n[6/7] 创建模型...")
    model = BERTMultiClassifier(len(scenic_names), BERT_MODEL).to(device)
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")
    
    # ===== 7. 训练 =====
    print(f"\n[7/7] 开始训练 ({EPOCHS}轮)...")
    print("=" * 60)
    
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = len(train_loader) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0
    
    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch+1}/{EPOCHS}")
        print("-" * 40)
        
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        
        val_preds, val_labels = evaluate(model, val_loader, device)
        val_acc = accuracy_score(val_labels, val_preds)
        
        print(f"训练损失: {train_loss:.4f}")
        print(f"验证集准确率: {val_acc:.4f}")
        
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), 'results/models/bert_recommend_model.pth')
            print(f"✅ 保存最佳模型 (准确率={val_acc:.4f})")
    
    # ===== 8. 测试集评估 =====
    print("\n" + "=" * 60)
    print("测试集评估")
    print("=" * 60)
    
    model.load_state_dict(torch.load('results/models/bert_recommend_model.pth'))
    
    test_preds, test_labels = evaluate(model, test_loader, device)
    test_acc = accuracy_score(test_labels, test_preds)
    test_top5_acc = calculate_top5_accuracy(model, test_loader, device)
    
    print(f"\n测试集 Top1准确率: {test_acc:.4f}")
    print(f"测试集 Top5准确率: {test_top5_acc:.4f}")
    
    # ===== 9. 分类报告 =====
    print("\n详细分类报告:")
    print(classification_report(test_labels, test_preds, target_names=scenic_names))
    
    # ===== 10. 推荐示例 =====
    print("\n" + "=" * 60)
    print("推荐示例")
    print("=" * 60)
    
    examples = [
        "天池很漂亮，下次还想来",
        "城堡烟花非常震撼，孩子玩得很开心",
        "排队时间太长，体验很差",
        "感受历史文化的厚重，建筑很宏伟",
        "冰雕真的很精美，哈尔滨之行很值得",
        "风景如画，空气清新，适合登山"
    ]
    
    model.eval()
    for text in examples:
        encoding = tokenizer(text, truncation=True, padding='max_length', max_length=128, return_tensors='pt')
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        
        with torch.no_grad():
            logits = model(input_ids, attention_mask)
            probs = torch.softmax(logits, dim=1)
            top_probs, top_indices = torch.topk(probs, k=5, dim=1)
        
        print(f"\n输入: {text}")
        print("推荐结果:")
        for i in range(5):
            idx = top_indices[0][i].item()
            prob = top_probs[0][i].item()
            name = scenic_names[idx]
            print(f"  {i+1}. {name} (置信度: {prob:.2%})")
    
    # ===== 11. 保存 =====
    import joblib
    os.makedirs('results/models', exist_ok=True)
    joblib.dump(label_encoder, 'results/models/label_encoder.pkl')
    print("\n✅ 模型和编码器已保存")
    print(f"   - 模型: results/models/bert_recommend_model.pth")
    print(f"   - 编码器: results/models/label_encoder.pkl")


if __name__ == "__main__":
    main()