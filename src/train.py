"""
重新训练MAFSCN - 修复融合权重学习问题（修复版）
支持断点续训和日志保存
"""

import os

# 设置项目根目录
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer, BertModel, get_linear_schedule_with_warmup
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# 创建结果文件夹
os.makedirs('results/attention', exist_ok=True)
os.makedirs('results/models', exist_ok=True)
os.makedirs('results/logs', exist_ok=True)


def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


set_seed(42)

# 设备配置
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")
if device.type == 'cuda':
    print(f"GPU 名称: {torch.cuda.get_device_name(0)}")
    print(f"GPU 显存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"当前工作目录: {os.getcwd()}")
print(f"数据文件存在: {os.path.exists('data/preprocessed_data.csv')}")
print(f"BERT文件夹存在: {os.path.exists('bert-base-chinese')}")


# ============================================================
# 定义模型
# ============================================================

class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        weights = self.fc(x)
        return x * weights


class SpatialAttention(nn.Module):
    def __init__(self, hidden_size=768):
        super(SpatialAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.ReLU(),
            nn.Linear(hidden_size // 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        weights = self.attention(x)
        return x * weights


class CrossAttention(nn.Module):
    def __init__(self, hidden_size=768):
        super(CrossAttention, self).__init__()
        self.hidden_size = hidden_size
        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.key_proj = nn.Linear(hidden_size, hidden_size)
        self.value_proj = nn.Linear(hidden_size, hidden_size)

    def forward(self, x):
        Q = self.query_proj(x)
        K = self.key_proj(x)
        V = self.value_proj(x)
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.hidden_size ** 0.5)
        attention_weights = torch.softmax(attention_scores, dim=-1)
        output = torch.matmul(attention_weights, V)
        return output + x, attention_weights


class MultiAttentionFusion(nn.Module):
    def __init__(self, hidden_size=768):
        super(MultiAttentionFusion, self).__init__()
        self.channel_attn = ChannelAttention(hidden_size)
        self.spatial_attn = SpatialAttention(hidden_size)
        self.cross_attn = CrossAttention(hidden_size)

        self.fusion_channel = nn.Parameter(torch.tensor(0.5))
        self.fusion_spatial = nn.Parameter(torch.tensor(0.3))
        self.fusion_cross = nn.Parameter(torch.tensor(0.2))

    def forward(self, cls_embedding, sequence_output):
        channel_out = self.channel_attn(cls_embedding)
        spatial_out = self.spatial_attn(sequence_output)
        spatial_out = spatial_out.mean(dim=1)
        cross_out, cross_weights = self.cross_attn(sequence_output)
        cross_out = cross_out.mean(dim=1)

        fusion_logits = torch.stack([self.fusion_channel, self.fusion_spatial, self.fusion_cross])
        fusion_weights = torch.softmax(fusion_logits, dim=0)

        fused = fusion_weights[0] * channel_out + \
                fusion_weights[1] * spatial_out + \
                fusion_weights[2] * cross_out

        return fused, {
            'channel': fusion_weights[0].item(),
            'spatial': fusion_weights[1].item(),
            'cross': fusion_weights[2].item(),
        }, cross_weights


class MAFSCN(nn.Module):
    def __init__(self, bert_model_name, num_classes=3, dropout=0.3):
        super(MAFSCN, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.multi_attention = MultiAttentionFusion(hidden_size=768)
        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        sequence_output = outputs.last_hidden_state
        fused_features, attention_weights, cross_weights = self.multi_attention(cls_embedding, sequence_output)
        logits = self.classifier(fused_features)
        return logits, attention_weights, cross_weights


# ============================================================
# 数据集类
# ============================================================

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
# 训练函数
# ============================================================

def train_epoch(model, loader, optimizer, scheduler, criterion, device):
    model.train()
    total_loss = 0
    for batch in tqdm(loader, desc="训练"):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)

        optimizer.zero_grad()
        logits, _, _ = model(input_ids, attention_mask)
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
    fusion_weights_collect = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="评估"):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device)

            logits, attn_weights, _ = model(input_ids, attention_mask)
            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            fusion_weights_collect.append([
                attn_weights['channel'],
                attn_weights['spatial'],
                attn_weights['cross']
            ])

    return all_preds, all_labels, np.mean(fusion_weights_collect, axis=0)


def save_checkpoint(model, optimizer, scheduler, epoch, best_f1, fusion_weight_history, filepath):
    """保存检查点"""
    torch.save({
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'best_f1': best_f1,
        'fusion_weight_history': fusion_weight_history,
    }, filepath)
    print(f"✅ 检查点已保存: {filepath}")


def load_checkpoint(filepath, model, optimizer, scheduler):
    """加载检查点"""
    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    epoch = checkpoint['epoch']
    best_f1 = checkpoint['best_f1']
    fusion_weight_history = checkpoint['fusion_weight_history']
    print(f"✅ 加载检查点: epoch {epoch}, best_f1={best_f1:.4f}")
    return epoch, best_f1, fusion_weight_history


def save_log(log_data, filepath):
    """保存训练日志"""
    df = pd.DataFrame(log_data)
    df.to_csv(filepath, index=False, encoding='utf-8-sig')
    print(f"✅ 日志已保存: {filepath}")


def plot_fusion_weights_history(history):
    """绘制融合权重随训练轮次的变化曲线"""
    history = np.array(history)

    plt.figure(figsize=(10, 6))
    epochs = range(1, len(history) + 1)

    plt.plot(epochs, history[:, 0], 'o-', label='通道注意力', color='#FF6B6B', linewidth=2, markersize=8)
    plt.plot(epochs, history[:, 1], 's-', label='空间注意力', color='#4ECDC4', linewidth=2, markersize=8)
    plt.plot(epochs, history[:, 2], '^-', label='交叉注意力', color='#45B7D1', linewidth=2, markersize=8)

    plt.axhline(y=0.333, color='gray', linestyle='--', alpha=0.5, label='均匀分布线')
    plt.xlabel('训练轮次 (Epoch)', fontsize=12)
    plt.ylabel('融合权重', fontsize=12)
    plt.title('多注意力融合权重随训练变化曲线', fontsize=14)
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('results/attention/fusion_weights_history.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n✅ 融合权重变化曲线已保存: results/attention/fusion_weights_history.png")


# ============================================================
# 主训练流程
# ============================================================

def main():
    print("\n" + "=" * 60)
    print("MAFSCN模型重新训练（修复融合权重 + 断点续训）")
    print("=" * 60)

    # 配置参数
    BERT_PATH = 'bert-base-chinese'
    CHECKPOINT_PATH = 'results/models/checkpoint_last.pt'
    LOG_PATH = 'results/logs/training_log.csv'
    BEST_MODEL_PATH = 'results/models/best_mafscn_model_fixed.pth'

    NUM_EPOCHS = 20
    BATCH_SIZE = 8
    LEARNING_RATE_BERT = 2e-5
    LEARNING_RATE_FUSION = 5e-3

    # 1. 加载数据
    print("\n[1/6] 加载预处理数据...")
    df = pd.read_csv('data/preprocessed_data.csv')
    texts = df['segmented'].astype(str).tolist()
    labels = df['label'].tolist()
    print(f"总数据量: {len(df)}条")

    labels_np = np.array(labels)
    print(f"\n标签分布:")
    print(f"  负面(0): {(labels_np == 0).sum()}条")
    print(f"  中性(1): {(labels_np == 1).sum()}条")
    print(f"  正面(2): {(labels_np == 2).sum()}条")

    # 2. 划分数据集
    print("\n[2/6] 划分数据集...")
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=0.3, random_state=42, stratify=labels
    )
    print(f"训练集: {len(X_train)}条")
    print(f"测试集: {len(X_test)}条")

    # 3. 创建数据加载器
    print("\n[3/6] 创建数据加载器...")
    tokenizer = BertTokenizer.from_pretrained(BERT_PATH)
    train_dataset = CommentDataset(X_train, y_train, tokenizer)
    test_dataset = CommentDataset(X_test, y_test, tokenizer)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # 4. 创建模型
    print("\n[4/6] 创建模型...")
    model = MAFSCN(bert_model_name=BERT_PATH, num_classes=3).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    # 打印初始融合权重
    with torch.no_grad():
        fusion_logits = torch.stack([
            model.multi_attention.fusion_channel,
            model.multi_attention.fusion_spatial,
            model.multi_attention.fusion_cross
        ])
        init_weights = torch.softmax(fusion_logits, dim=0)
        print(f"\n初始融合原始值: [{model.multi_attention.fusion_channel.item():.3f}, "
              f"{model.multi_attention.fusion_spatial.item():.3f}, "
              f"{model.multi_attention.fusion_cross.item():.3f}]")
        print(f"初始Softmax权重: [{init_weights[0].item():.3f}, "
              f"{init_weights[1].item():.3f}, {init_weights[2].item():.3f}]")

    # 5. 优化器
    print("\n[5/6] 设置优化器...")

    fusion_params = [
        model.multi_attention.fusion_channel,
        model.multi_attention.fusion_spatial,
        model.multi_attention.fusion_cross
    ]
    other_params = [p for n, p in model.named_parameters()
                    if not any(fp is p for fp in fusion_params)]

    optimizer = AdamW([
        {'params': fusion_params, 'lr': LEARNING_RATE_FUSION},
        {'params': other_params, 'lr': LEARNING_RATE_BERT}
    ])

    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=total_steps // 10, num_training_steps=total_steps
    )
    criterion = nn.CrossEntropyLoss()

    # 6. 检查是否有保存的检查点
    start_epoch = 0
    best_f1 = 0
    fusion_weight_history = []
    train_log = []

    if os.path.exists(CHECKPOINT_PATH):
        print(f"\n发现检查点文件，是否从中断处继续训练？")
        user_input = input("输入 y 继续，输入 n 重新开始: ").strip().lower()
        if user_input == 'y':
            start_epoch, best_f1, fusion_weight_history = load_checkpoint(
                CHECKPOINT_PATH, model, optimizer, scheduler
            )
            # 加载已有日志
            if os.path.exists(LOG_PATH):
                train_log = pd.read_csv(LOG_PATH).to_dict('records')
        else:
            print("重新开始训练...")

    # 7. 训练
    print("\n[6/6] 开始训练...")
    print("=" * 60)

    for epoch in range(start_epoch, NUM_EPOCHS):
        print(f"\nEpoch {epoch + 1}/{NUM_EPOCHS}")
        print("-" * 40)

        train_loss = train_epoch(model, train_loader, optimizer, scheduler, criterion, device)

        preds, labels_true, avg_weights = evaluate(model, test_loader, device)
        acc = accuracy_score(labels_true, preds)
        f1 = f1_score(labels_true, preds, average='weighted')

        fusion_weight_history.append(avg_weights)

        # 记录日志
        log_entry = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'accuracy': acc,
            'f1_score': f1,
            'channel_weight': avg_weights[0],
            'spatial_weight': avg_weights[1],
            'cross_weight': avg_weights[2],
            'timestamp': str(datetime.now())
        }
        train_log.append(log_entry)

        print(f"训练损失: {train_loss:.4f}")
        print(f"测试准确率: {acc:.4f}")
        print(f"测试F1分数: {f1:.4f}")
        print(f"融合权重: 通道={avg_weights[0]:.3f}, 空间={avg_weights[1]:.3f}, 交叉={avg_weights[2]:.3f}")

        # 保存最佳模型
        if f1 > best_f1:
            best_f1 = f1
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            print(f"✅ 保存最佳模型 (F1={f1:.4f})")

        # 保存检查点（每轮结束后）
        save_checkpoint(model, optimizer, scheduler, epoch + 1, best_f1, fusion_weight_history, CHECKPOINT_PATH)

        # 保存日志
        save_log(train_log, LOG_PATH)

        # 每轮绘制一次权重变化图
        plot_fusion_weights_history(fusion_weight_history)

    # 8. 最终评估
    print("\n" + "=" * 60)
    print("最终评估结果")
    print("=" * 60)

    model.load_state_dict(torch.load(BEST_MODEL_PATH))
    preds, labels_true, final_weights = evaluate(model, test_loader, device)

    accuracy = accuracy_score(labels_true, preds)
    f1 = f1_score(labels_true, preds, average='weighted')

    print(f"\n准确率 (Accuracy):  {accuracy:.4f}")
    print(f"F1分数:             {f1:.4f}")
    print(f"\n最终融合权重:")
    print(f"  通道注意力: {final_weights[0]:.4f}")
    print(f"  空间注意力: {final_weights[1]:.4f}")
    print(f"  交叉注意力: {final_weights[2]:.4f}")

    print("\n详细分类报告:")
    print(classification_report(labels_true, preds, target_names=['负面', '中性', '正面']))

    # 绘制最终权重变化图
    plot_fusion_weights_history(fusion_weight_history)

    print("\n" + "=" * 60)
    print("训练完成！")
    print(f"模型保存位置: {BEST_MODEL_PATH}")
    print(f"日志保存位置: {LOG_PATH}")
    print(f"检查点保存位置: {CHECKPOINT_PATH}")
    print("=" * 60)

    return model


if __name__ == "__main__":
    from datetime import datetime
    main()