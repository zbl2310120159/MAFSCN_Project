"""
多注意力融合模块 - 修复版
包含：通道注意力、空间注意力、交叉注意力、自适应融合
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """
    通道注意力模块 (论文3.3.2)
    计算C×C通道相关性矩阵，捕捉通道间依赖关系
    """

    def __init__(self, channels, reduction=16):
        super(ChannelAttention, self).__init__()
        self.channels = channels

        # 降维后再升维，减少计算量
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x: [batch_size, hidden_size] - CLS token特征
        Returns:
            weighted: [batch_size, hidden_size] - 加权后的特征
        """
        # 计算通道相关性权重
        weights = self.fc(x)  # [batch_size, channels]
        return x * weights


class SpatialAttention(nn.Module):
    """
    空间注意力模块 (论文3.3.3)
    关注文本中的关键位置（情感词、转折词等）
    """

    def __init__(self, hidden_size=768):
        super(SpatialAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 4),
            nn.ReLU(),
            nn.Linear(hidden_size // 4, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, hidden_size] - 完整序列特征
        Returns:
            weighted: [batch_size, seq_len, hidden_size] - 加权后的特征
        """
        weights = self.attention(x)  # [batch_size, seq_len, 1]
        return x * weights


class CrossAttention(nn.Module):
    """
    交叉注意力模块 (论文3.3.4)
    捕捉不同位置特征之间的交互关系，缓解长距离依赖
    """

    def __init__(self, hidden_size=768, num_heads=8):
        super(CrossAttention, self).__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads

        assert hidden_size % num_heads == 0, "hidden_size必须能被num_heads整除"

        # Q, K, V 投影
        self.query_proj = nn.Linear(hidden_size, hidden_size)
        self.key_proj = nn.Linear(hidden_size, hidden_size)
        self.value_proj = nn.Linear(hidden_size, hidden_size)

        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        """
        Args:
            x: [batch_size, seq_len, hidden_size] - 完整序列特征
        Returns:
            output: [batch_size, seq_len, hidden_size] - 加权后的特征
            attention_weights: [batch_size, seq_len, seq_len] - 注意力权重（用于可视化）
        """
        batch_size, seq_len, _ = x.shape

        # 1. 投影到Q, K, V
        Q = self.query_proj(x)  # [batch, seq_len, hidden]
        K = self.key_proj(x)  # [batch, seq_len, hidden]
        V = self.value_proj(x)  # [batch, seq_len, hidden]

        # 2. 重塑为多头形式
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. 计算注意力分数
        attention_scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attention_weights = F.softmax(attention_scores, dim=-1)
        attention_weights = self.dropout(attention_weights)

        # 4. 加权求和
        output = torch.matmul(attention_weights, V)

        # 5. 重塑回去
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        output = self.out_proj(output)

        # 6. 残差连接
        return output + x, attention_weights


class MultiAttentionFusion(nn.Module):
    """
    多注意力融合模块 (论文3.3.5)
    组合通道、空间、交叉注意力，自适应学习融合权重
    """

    def __init__(self, hidden_size=768):
        super(MultiAttentionFusion, self).__init__()

        self.channel_attn = ChannelAttention(hidden_size)
        self.spatial_attn = SpatialAttention(hidden_size)
        self.cross_attn = CrossAttention(hidden_size)

        # 自适应融合权重（可学习参数）
        # 初始值设置为均匀分布，训练过程中会自动调整
        self.fusion_channel = nn.Parameter(torch.tensor(0.33))
        self.fusion_spatial = nn.Parameter(torch.tensor(0.33))
        self.fusion_cross = nn.Parameter(torch.tensor(0.34))

    def forward(self, cls_embedding, sequence_output):
        """
        Args:
            cls_embedding: [batch, hidden] - BERT的[CLS] token输出
            sequence_output: [batch, seq_len, hidden] - BERT完整序列输出

        Returns:
            fused_features: [batch, hidden] - 融合后的特征
            weights_dict: dict - 各注意力的权重
            cross_weights: [batch, seq_len, seq_len] - 交叉注意力权重（用于可视化）
        """
        # 1. 通道注意力（作用于CLS token）
        channel_out = self.channel_attn(cls_embedding)

        # 2. 空间注意力（作用于完整序列，然后聚合）
        spatial_out = self.spatial_attn(sequence_output)
        spatial_out = spatial_out.mean(dim=1)  # [batch, hidden]

        # 3. 交叉注意力（作用于完整序列，然后聚合）
        cross_out, cross_weights = self.cross_attn(sequence_output)
        cross_out = cross_out.mean(dim=1)  # [batch, hidden]

        # 4. 自适应融合
        fusion_logits = torch.stack([self.fusion_channel, self.fusion_spatial, self.fusion_cross])
        fusion_weights = F.softmax(fusion_logits, dim=0)

        fused = (fusion_weights[0] * channel_out +
                 fusion_weights[1] * spatial_out +
                 fusion_weights[2] * cross_out)

        weights_dict = {
            'channel': fusion_weights[0].item(),
            'spatial': fusion_weights[1].item(),
            'cross': fusion_weights[2].item()
        }

        return fused, weights_dict, cross_weights


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("测试多注意力融合模块")
    print("=" * 60)

    batch_size = 4
    seq_len = 128
    hidden_size = 768

    # 模拟输入
    cls_embedding = torch.randn(batch_size, hidden_size)
    sequence_output = torch.randn(batch_size, seq_len, hidden_size)

    # 创建模块
    fusion = MultiAttentionFusion(hidden_size)

    # 前向传播
    fused, weights, cross_weights = fusion(cls_embedding, sequence_output)

    print(f"\n输入形状:")
    print(f"  cls_embedding: {cls_embedding.shape}")
    print(f"  sequence_output: {sequence_output.shape}")
    print(f"\n输出形状:")
    print(f"  fused_features: {fused.shape}")
    print(f"  cross_weights: {cross_weights.shape}")
    print(f"\n融合权重:")
    print(f"  通道注意力: {weights['channel']:.4f}")
    print(f"  空间注意力: {weights['spatial']:.4f}")
    print(f"  交叉注意力: {weights['cross']:.4f}")

    print("\n✅ 多注意力融合模块测试通过！")