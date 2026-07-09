"""
K-Means聚类分析脚本
从BERT特征提取 → 聚类 → 主题识别 → 可视化
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(PROJECT_ROOT)

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from transformers import BertTokenizer, BertModel
import joblib
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

os.makedirs('results/figures', exist_ok=True)
os.makedirs('results/models', exist_ok=True)


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)


set_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"使用设备: {device}")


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
        return x * self.fc(x)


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
        return x * self.attention(x)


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
        attn = torch.softmax(torch.matmul(Q, K.transpose(-2, -1)) / (self.hidden_size ** 0.5), dim=-1)
        return torch.matmul(attn, V) + x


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
        spatial_out = self.spatial_attn(sequence_output).mean(dim=1)
        cross_out = self.cross_attn(sequence_output).mean(dim=1)
        w = torch.softmax(torch.stack([self.fusion_channel, self.fusion_spatial, self.fusion_cross]), dim=0)
        return w[0] * channel_out + w[1] * spatial_out + w[2] * cross_out, {}


class MAFSCN(nn.Module):
    def __init__(self, bert_model_name, num_classes=3):
        super(MAFSCN, self).__init__()
        self.bert = BertModel.from_pretrained(bert_model_name)
        self.multi_attention = MultiAttentionFusion(hidden_size=768)
        self.classifier = nn.Linear(768, num_classes)
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        fused, _ = self.multi_attention(outputs.last_hidden_state[:, 0, :], outputs.last_hidden_state)
        return self.classifier(fused), {}


# ============================================================
# 主程序
# ============================================================

print("\n" + "=" * 60)
print("K-Means聚类分析")
print("=" * 60)

# 1. 加载数据
print("\n[1/4] 加载数据...")
df = pd.read_csv('data/preprocessed_data.csv')
texts = df['segmented'].astype(str).tolist()
labels = df['label'].tolist()
print(f"总数据量: {len(df)}条")

# 2. 提取特征
print("\n[2/4] 提取BERT特征...")

BERT_PATH = 'bert-base-chinese'
tokenizer = BertTokenizer.from_pretrained(BERT_PATH)
model = MAFSCN(bert_model_name=BERT_PATH, num_classes=3).to(device)

model_path = 'results/models/best_mafscn_model_fixed.pth'
if os.path.exists(model_path):
    model.load_state_dict(torch.load(model_path, map_location=device), strict=False)
    print(f"✅ 加载模型权重")
model.eval()

feature_path = 'results/bert_features_768d.npy'
SAMPLE_SIZE = 10000

if os.path.exists(feature_path):
    print("加载已存在的特征文件...")
    bert_features = np.load(feature_path)
    # 同步 texts 和 labels
    if len(bert_features) != len(texts):
        print(f"重新采样以匹配特征数量...")
        idx = np.random.choice(len(texts), len(bert_features), replace=False)
        texts = [texts[i] for i in idx]
        labels = [labels[i] for i in idx]
else:
    print(f"采样 {SAMPLE_SIZE} 条数据...")
    idx = np.random.choice(len(texts), SAMPLE_SIZE, replace=False)
    texts = [texts[i] for i in idx]
    labels = [labels[i] for i in idx]

    features = []
    for i in tqdm(range(0, len(texts), 64), desc="提取特征"):
        batch = texts[i:i+64]
        enc = tokenizer(batch, padding=True, truncation=True, max_length=128, return_tensors='pt')
        with torch.no_grad():
            out = model.bert(enc['input_ids'].to(device), enc['attention_mask'].to(device))
        features.append(out.last_hidden_state[:, 0, :].cpu().numpy())
    bert_features = np.vstack(features)
    np.save(feature_path, bert_features)

print(f"特征形状: {bert_features.shape}, 文本数量: {len(texts)}")

# 3. 确定K值
print("\n[3/4] 确定最佳K值...")
scaler = StandardScaler()
X = scaler.fit_transform(bert_features)

sse, sil = [], []
for k in range(2, 11):
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X)
    sse.append(km.inertia_)
    sil.append(silhouette_score(X[:5000], km.labels_[:5000]))
    print(f"  K={k}: SSE={km.inertia_:.0f}, Sil={sil[-1]:.3f}")

# 绘图
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
ax[0].plot(range(2, 11), sse, 'bo-')
ax[0].axvline(x=4, color='r', linestyle='--')
ax[0].set_title('肘部法则')
ax[1].plot(range(2, 11), sil, 'gs-')
ax[1].axvline(x=4, color='r', linestyle='--')
ax[1].set_title('轮廓系数')
plt.tight_layout()
plt.savefig('results/figures/elbow_silhouette.png', dpi=150)
plt.close()

# 4. K-Means聚类
print("\n[4/4] 训练K-Means模型...")
K = 4
kmeans = KMeans(n_clusters=K, random_state=42, n_init=20)
cluster_labels = kmeans.fit_predict(X)

joblib.dump(kmeans, 'results/models/kmeans_model.pkl')
joblib.dump(scaler, 'results/models/scaler.pkl')
print("✅ 模型已保存")

# 统计
for i in range(K):
    cnt = (cluster_labels == i).sum()
    print(f"  簇{i}: {cnt}条 ({cnt/len(cluster_labels)*100:.1f}%)")

# 5. 主题关键词
print("\n" + "=" * 60)
print("主题关键词识别")
print("=" * 60)

def get_keywords(texts, labels, cluster_id, top_n=10):
    cluster_texts = [texts[i] for i in range(len(texts)) if labels[i] == cluster_id]
    if len(cluster_texts) < 10:
        return []
    vec = TfidfVectorizer(max_features=50, token_pattern=r'(?u)\b\w+\b',
                          stop_words=['的', '了', '是', '在', '和', '有', '我', '这', '也', '不', '都', '就'])
    tfidf = vec.fit_transform(cluster_texts)
    scores = np.array(tfidf.sum(axis=0)).flatten()
    top = scores.argsort()[-top_n:][::-1]
    return [(vec.get_feature_names_out()[i], scores[i]) for i in top]

topic_names = {}
for i in range(K):
    kw = get_keywords(texts, cluster_labels, i, 8)
    kw_str = ' '.join([w for w, _ in kw])
    print(f"\n簇{i} 关键词: {kw_str}")
    if any(k in kw_str for k in ['风景', '景色', '漂亮', '美']):
        topic_names[i] = '自然景观'
    elif any(k in kw_str for k in ['服务', '态度', '排队', '工作人员']):
        topic_names[i] = '服务质量'
    elif any(k in kw_str for k in ['价格', '门票', '收费', '贵']):
        topic_names[i] = '价格消费'
    else:
        topic_names[i] = '综合体验'

print("\n主题标注:")
for i in range(K):
    print(f"  簇{i} → {topic_names[i]}")

# 6. 可视化
print("\n生成可视化...")
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4']

# PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)
plt.figure(figsize=(12, 10))
for i in range(K):
    plt.scatter(X_pca[cluster_labels==i, 0], X_pca[cluster_labels==i, 1],
                c=colors[i], label=topic_names[i], alpha=0.6, s=15)
plt.legend()
plt.savefig('results/figures/cluster_pca.png', dpi=150)
plt.close()

# t-SNE
print("  t-SNE降维...")
tsne = TSNE(n_components=2, random_state=42, perplexity=30)
X_tsne = tsne.fit_transform(X[:3000])
labels_tsne = cluster_labels[:3000]
plt.figure(figsize=(12, 10))
for i in range(K):
    plt.scatter(X_tsne[labels_tsne==i, 0], X_tsne[labels_tsne==i, 1],
                c=colors[i], label=topic_names[i], alpha=0.6, s=20)
plt.legend()
plt.savefig('results/figures/cluster_tsne.png', dpi=150)
plt.close()

# 柱状图
plt.figure(figsize=(10, 6))
counts = [(cluster_labels == i).sum() for i in range(K)]
bars = plt.bar(range(K), counts, color=colors)
plt.xticks(range(K), [topic_names[i] for i in range(K)], rotation=15)
for bar, cnt in zip(bars, counts):
    plt.text(bar.get_x()+bar.get_width()/2, bar.get_height()+50, str(cnt), ha='center')
plt.savefig('results/figures/cluster_distribution.png', dpi=150)
plt.close()

# 情感分布
emotion_map = {0: '负面', 1: '中性', 2: '正面'}
cross = pd.crosstab(pd.Series(cluster_labels), pd.Series([emotion_map[l] for l in labels]), normalize='index')
cross.plot(kind='bar', stacked=True, color=['#FF6B6B', '#95A5A6', '#2ECC71'], figsize=(10, 6))
plt.xticks(rotation=15)
plt.legend(title='情感')
plt.savefig('results/figures/topic_emotion_distribution.png', dpi=150)
plt.close()

# 保存结果
result_df = pd.DataFrame({
    'text': texts,
    'label': labels,
    'emotion': [emotion_map[l] for l in labels],
    'cluster': cluster_labels,
    'topic': [topic_names[c] for c in cluster_labels]
})
result_df.to_csv('results/clustering_results.csv', index=False)

print("\n" + "=" * 60)
print("✅ K-Means聚类分析完成！")
print("📁 结果保存: results/figures/")
print("=" * 60)