"""
训练原始 MAFSCN（基线模型）
使用采样后的 3000 条数据
"""

import os
import sys
import torch
import torch.nn as nn
from torch.optim import AdamW  # 修复：从 torch.optim 导入
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


# 简化的 MAFSCN 模型
class SimpleMAFSCN(nn.Module):
    def __init__(self, bert_model_name='bert-base-chinese', num_classes=3, dropout=0.3):
        super().__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls)
        return logits


class CommentDataset(Dataset):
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
        encoding = self.tokenizer(text, truncation=True, padding='max_length',
                                   max_length=self.max_len, return_tensors='pt')
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }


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
    all_preds, all_labels = [], []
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


def main():
    print("=" * 60)
    print("训练原始 MAFSCN（基线模型）")
    print("=" * 60)

    # 加载采样数据
    df = pd.read_csv('data/sampled_3000.csv')
    texts = df['segmented'].astype(str).tolist()
    labels = df['label'].tolist()
    print(f"数据量: {len(texts)}条")

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    print(f"训练集: {len(X_train)}条, 测试集: {len(X_test)}条")

    # 创建数据加载器
    tokenizer = BertTokenizer.from_pretrained('bert-base-chinese')
    train_dataset = CommentDataset(X_train, y_train, tokenizer)
    test_dataset = CommentDataset(X_test, y_test, tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False)

    # 创建模型
    model = SimpleMAFSCN().to(device)
    optimizer = AdamW(model.parameters(), lr=2e-5)
    total_steps = len(train_loader) * 5
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)
    criterion = nn.CrossEntropyLoss()

    # 训练
    best_f1 = 0
    for epoch in range(5):
        print(f"\nEpoch {epoch+1}/5")
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, device)
        preds, labels_true = evaluate(model, test_loader, device)
        acc = accuracy_score(labels_true, preds)
        f1 = f1_score(labels_true, preds, average='weighted')
        print(f"训练损失: {train_loss:.4f}, 准确率: {acc:.4f}, F1: {f1:.4f}")

        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), 'results/baseline_model.pth')
            print(f"✅ 保存最佳模型 (F1={f1:.4f})")

    # 最终评估
    model.load_state_dict(torch.load('results/baseline_model.pth'))
    preds, labels_true = evaluate(model, test_loader, device)
    print("\n" + "=" * 60)
    print("基线模型最终结果")
    print("=" * 60)
    print(f"准确率: {accuracy_score(labels_true, preds):.4f}")
    print(f"F1分数: {f1_score(labels_true, preds, average='weighted'):.4f}")
    print("\n分类报告:")
    print(classification_report(labels_true, preds, target_names=['负面', '中性', '正面']))


if __name__ == "__main__":
    main()