"""
可视化训练结果 - GPU加速 + 采样模式
从已保存的日志和模型生成所有图表
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(PROJECT_ROOT)

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support, classification_report
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

os.makedirs('results/figures', exist_ok=True)


# ============================================================
# 定义模型（与 train.py 完全一致）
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
        fused = fusion_weights[0] * channel_out + fusion_weights[1] * spatial_out + fusion_weights[2] * cross_out
        return fused, {'channel': fusion_weights[0].item(), 'spatial': fusion_weights[1].item(), 'cross': fusion_weights[2].item()}, cross_weights


class MAFSCN(nn.Module):
    def __init__(self, bert_model_name, num_classes=3, dropout=0.3):
        super(MAFSCN, self).__init__()
        from transformers import BertModel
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
        return logits, attention_weights


class CommentDataset(torch.utils.data.Dataset):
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
        encoding = self.tokenizer(text, truncation=True, padding='max_length', max_length=self.max_len, return_tensors='pt')
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label': torch.tensor(label, dtype=torch.long)
        }


# ============================================================
# 绘图函数
# ============================================================

def plot_fusion_weights_curve(history, save_path):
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
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 融合权重变化曲线: {save_path}")


def plot_training_curves(log_df, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].plot(log_df['epoch'], log_df['train_loss'], 'b-o', linewidth=2, markersize=6)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel('训练损失', fontsize=12)
    axes[0].set_title('训练损失曲线', fontsize=14)
    axes[0].grid(True, alpha=0.3)
    axes[1].plot(log_df['epoch'], log_df['accuracy'], 'g-s', linewidth=2, markersize=6)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel('准确率', fontsize=12)
    axes[1].set_title('测试准确率曲线', fontsize=14)
    axes[1].grid(True, alpha=0.3)
    axes[1].set_ylim(0.8, 1.0)
    axes[2].plot(log_df['epoch'], log_df['f1_score'], 'r-^', linewidth=2, markersize=6)
    axes[2].set_xlabel('Epoch', fontsize=12)
    axes[2].set_ylabel('F1分数', fontsize=12)
    axes[2].set_title('测试F1曲线', fontsize=14)
    axes[2].grid(True, alpha=0.3)
    axes[2].set_ylim(0.8, 1.0)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 训练曲线: {save_path}")


def plot_attention_weights_bar(final_weights, save_path):
    labels = ['通道注意力', '空间注意力', '交叉注意力']
    values = [final_weights[0], final_weights[1], final_weights[2]]
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(labels, values, color=colors, edgecolor='black', linewidth=1.5)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01, f'{val:.3f}', ha='center', fontsize=12, fontweight='bold')
    ax.set_ylim(0, 0.8)
    ax.set_ylabel('权重', fontsize=12)
    ax.set_title('多注意力融合最终权重', fontsize=14)
    ax.axhline(y=0.333, color='gray', linestyle='--', alpha=0.7, label='均匀分布(0.333)')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 注意力权重柱状图: {save_path}")


def plot_confusion_matrix(labels_true, labels_pred, save_path):
    cm = confusion_matrix(labels_true, labels_pred)
    cm_percent = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax1, xticklabels=['负面', '中性', '正面'], yticklabels=['负面', '中性', '正面'])
    ax1.set_xlabel('预测标签', fontsize=12)
    ax1.set_ylabel('真实标签', fontsize=12)
    ax1.set_title('混淆矩阵 (数量)', fontsize=14)
    sns.heatmap(cm_percent, annot=True, fmt='.1f', cmap='Oranges', ax=ax2, xticklabels=['负面', '中性', '正面'], yticklabels=['负面', '中性', '正面'])
    ax2.set_xlabel('预测标签', fontsize=12)
    ax2.set_ylabel('真实标签', fontsize=12)
    ax2.set_title('混淆矩阵 (百分比%)', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 混淆矩阵: {save_path}")


def plot_training_summary(log_df, fusion_history, save_path):
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    ax1 = axes[0, 0]
    ax1_twin = ax1.twinx()
    ax1.plot(log_df['epoch'], log_df['train_loss'], 'b-o', linewidth=2, label='训练损失')
    ax1_twin.plot(log_df['epoch'], log_df['accuracy'], 'g-s', linewidth=2, label='准确率')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('训练损失', fontsize=12, color='b')
    ax1_twin.set_ylabel('准确率', fontsize=12, color='g')
    ax1.set_title('训练损失 vs 准确率', fontsize=14)
    ax1.legend(loc='upper left')
    ax1_twin.legend(loc='upper right')
    ax1.grid(True, alpha=0.3)
    ax2 = axes[0, 1]
    history = np.array(fusion_history)
    epochs = range(1, len(history) + 1)
    ax2.plot(epochs, history[:, 0], 'o-', label='通道注意力', color='#FF6B6B', linewidth=2)
    ax2.plot(epochs, history[:, 1], 's-', label='空间注意力', color='#4ECDC4', linewidth=2)
    ax2.plot(epochs, history[:, 2], '^-', label='交叉注意力', color='#45B7D1', linewidth=2)
    ax2.axhline(y=0.333, color='gray', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('融合权重', fontsize=12)
    ax2.set_title('多注意力融合权重变化', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax3 = axes[1, 0]
    ax3.plot(log_df['epoch'], log_df['f1_score'], 'r-^', linewidth=2, markersize=8)
    ax3.set_xlabel('Epoch', fontsize=12)
    ax3.set_ylabel('F1分数', fontsize=12)
    ax3.set_title('F1分数曲线', fontsize=14)
    ax3.set_ylim(0.8, 1.0)
    ax3.grid(True, alpha=0.3)
    ax4 = axes[1, 1]
    final_weights = [history[-1, 0], history[-1, 1], history[-1, 2]]
    labels = ['通道', '空间', '交叉']
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
    ax4.pie(final_weights, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    ax4.set_title(f'最终融合权重 (交叉={final_weights[2]:.3f})', fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ 训练总结图: {save_path}")


def main():
    print("=" * 60)
    print("可视化训练结果 (GPU加速 + 采样模式)")
    print("=" * 60)

    # 加载训练日志
    log_path = 'results/logs/training_log.csv'
    if not os.path.exists(log_path):
        print(f"❌ 未找到训练日志: {log_path}")
        return

    log_df = pd.read_csv(log_path)
    print(f"✅ 加载训练日志: {len(log_df)} 条记录")

    final_epoch = log_df.iloc[-1]
    print(f"\n最终结果 (Epoch {final_epoch['epoch']}):")
    print(f"  准确率: {final_epoch['accuracy']:.4f}")
    print(f"  F1分数: {final_epoch['f1_score']:.4f}")

    # 提取融合权重历史
    fusion_history = log_df[['channel_weight', 'spatial_weight', 'cross_weight']].values.tolist()

    # 检查是否有保存的预测结果
    pred_path = 'results/predictions.npy'
    labels_path = 'results/true_labels.npy'

    if os.path.exists(pred_path) and os.path.exists(labels_path):
        preds = np.load(pred_path)
        labels_true = np.load(labels_path)
        print(f"✅ 加载已保存的预测结果 ({len(preds)} 条)")
    else:
        print("⚠️ 未找到预测结果，正在重新评估...")

        # ========== 配置 ==========
        SAMPLE_SIZE = 2000      # 采样2000条，约10秒
        BATCH_SIZE = 64
        # ==========================

        from transformers import BertTokenizer

        BERT_PATH = 'bert-base-chinese'
        tokenizer = BertTokenizer.from_pretrained(BERT_PATH)

        # 使用 GPU
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"✅ 使用设备: {device}")

        df = pd.read_csv('data/preprocessed_data.csv')
        texts = df['segmented'].astype(str).tolist()
        labels = df['label'].tolist()

        # 划分测试集
        _, X_test, _, y_test = train_test_split(texts, labels, test_size=0.3, random_state=42, stratify=labels)

        # 采样
        sample_idx = np.random.choice(len(X_test), SAMPLE_SIZE, replace=False)
        X_test = [X_test[i] for i in sample_idx]
        y_test = [y_test[i] for i in sample_idx]
        print(f"📊 采样: {SAMPLE_SIZE} 条测试数据")

        # 加载模型
        model = MAFSCN(bert_model_name=BERT_PATH, num_classes=3)
        state_dict = torch.load('results/models/best_mafscn_model_fixed.pth', map_location='cpu')
        model.load_state_dict(state_dict, strict=True)
        model = model.to(device)
        model.eval()

        test_dataset = CommentDataset(X_test, y_test, tokenizer)
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

        all_preds = []
        all_labels = []
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(device)
                attention_mask = batch['attention_mask'].to(device)
                logits, _ = model(input_ids, attention_mask)
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(batch['label'].numpy())

        preds = np.array(all_preds)
        labels_true = np.array(all_labels)

        np.save(pred_path, preds)
        np.save(labels_path, labels_true)
        print(f"✅ 预测结果已保存 ({len(preds)} 条)")

    # 生成图表
    print("\n" + "=" * 60)
    print("生成可视化图表")
    print("=" * 60)

    # 融合权重变化曲线
    plot_fusion_weights_curve(fusion_history, 'results/figures/fusion_weights_curve.png')

    # 训练曲线
    plot_training_curves(log_df, 'results/figures/training_curves.png')

    # 注意力权重柱状图
    final_weights = [fusion_history[-1][0], fusion_history[-1][1], fusion_history[-1][2]]
    plot_attention_weights_bar(final_weights, 'results/figures/attention_weights_bar.png')

    # 混淆矩阵
    plot_confusion_matrix(labels_true, preds, 'results/figures/confusion_matrix.png')

    # 训练总结图
    plot_training_summary(log_df, fusion_history, 'results/figures/training_summary.png')

    print("\n" + "=" * 60)
    print("分类报告 (采样数据)")
    print("=" * 60)
    print(classification_report(labels_true, preds, target_names=['负面', '中性', '正面']))

    print("\n" + "=" * 60)
    print("✅ 所有可视化图表生成完成！")
    print("📁 保存位置: results/figures/")
    print("=" * 60)


if __name__ == "__main__":
    main()