"""
MAFSCN完整模型
Multi-Attention Fusion Sentiment Classification Network
基于BERT的多注意力融合情感分类网络
"""

import os
import sys
import torch
import torch.nn as nn
from transformers import BertModel
from tqdm import tqdm

# 设置国内镜像加速下载
os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config import ModelConfig
from src.models.attention import MultiAttentionFusion


class MAFSCN(nn.Module):
    """
    多注意力融合情感分类网络

    架构：
    1. BERT编码器（提取语义特征）
    2. 多注意力融合模块（通道+空间+交叉注意力）
    3. 分类器（全连接层）
    """

    def __init__(self, bert_model_name='./bert-base-chinese',
                 num_classes=3, dropout=0.3, use_multi_layer=False):
        """
        初始化MAFSCN模型

        Args:
            bert_model_name: BERT模型路径或名称（默认'bert-base-chinese'，会自动下载）
            num_classes: 分类类别数（默认3：负面/中性/正面）
            dropout: Dropout比率
            use_multi_layer: 是否使用BERT多层特征（True则提取浅/中/深层）
        """
        super(MAFSCN, self).__init__()

        self.num_classes = num_classes
        self.hidden_size = ModelConfig.HIDDEN_SIZE
        self.use_multi_layer = use_multi_layer

        # 1. BERT编码器（会自动下载，显示进度条）
        print(f"\n正在加载BERT模型: {bert_model_name}")
        print("首次下载约400MB，请耐心等待...")
        self.bert = BertModel.from_pretrained(bert_model_name)
        print("✅ BERT模型加载完成")

        # 2. 多注意力融合模块
        self.multi_attention = MultiAttentionFusion(hidden_size=self.hidden_size)

        # 3. 分类器
        self.classifier = nn.Sequential(
            nn.Linear(self.hidden_size, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes)
        )

        # 4. 可选：如果使用多层特征，添加特征融合层
        if use_multi_layer:
            self.layer_fusion = nn.Sequential(
                nn.Linear(self.hidden_size * 3, self.hidden_size),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

    def forward(self, input_ids, attention_mask, return_attention_weights=False):
        """
        前向传播

        Args:
            input_ids: [batch_size, seq_len] - 输入token ids
            attention_mask: [batch_size, seq_len] - 注意力掩码
            return_attention_weights: 是否返回注意力权重（用于可视化）

        Returns:
            logits: [batch_size, num_classes] - 分类logits
            weights_dict: dict - 融合权重
            cross_weights: [batch_size, num_heads, seq_len, seq_len] - 交叉注意力权重
        """
        # 1. BERT编码
        if self.use_multi_layer:
            # 提取多层特征
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            hidden_states = outputs.hidden_states  # 13层 [layer, batch, seq, hidden]

            # 提取浅、中、深三层特征
            F1 = hidden_states[-4]  # 浅层（第9层）词汇级语义
            F2 = hidden_states[-8]  # 中层（第5层）句子级上下文
            F3 = hidden_states[-12]  # 深层（第1层）全局语义

            # 取[CLS] token
            cls_f1 = F1[:, 0, :]  # [batch, hidden]
            cls_f2 = F2[:, 0, :]
            cls_f3 = F3[:, 0, :]

            # 融合多层特征
            multi_cls = torch.cat([cls_f1, cls_f2, cls_f3], dim=-1)
            cls_embedding = self.layer_fusion(multi_cls)
            sequence_output = F3  # 使用深层特征作为序列输出

        else:
            # 简单版本：只使用最后一层
            outputs = self.bert(
                input_ids=input_ids,
                attention_mask=attention_mask
            )
            cls_embedding = outputs.last_hidden_state[:, 0, :]  # [batch, hidden]
            sequence_output = outputs.last_hidden_state  # [batch, seq, hidden]

        # 2. 多注意力融合
        fused_features, weights_dict, cross_weights = self.multi_attention(
            cls_embedding, sequence_output
        )

        # 3. 分类
        logits = self.classifier(fused_features)

        if return_attention_weights:
            return logits, weights_dict, cross_weights
        else:
            return logits, weights_dict

    def freeze_bert(self):
        """冻结BERT参数，只训练注意力模块和分类器"""
        for param in self.bert.parameters():
            param.requires_grad = False
        print("✅ BERT参数已冻结")

    def unfreeze_bert(self):
        """解冻BERT参数"""
        for param in self.bert.parameters():
            param.requires_grad = True
        print("✅ BERT参数已解冻")


# 测试代码
if __name__ == "__main__":
    print("=" * 60)
    print("测试MAFSCN完整模型")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n使用设备: {device}")

    # 使用绝对路径（重要！）
    BERT_PATH = r'D:\new\MAFSCN_Project\bert-base-chinese'

    # 检查BERT文件夹是否存在
    if not os.path.exists(BERT_PATH):
        print(f"❌ BERT文件夹不存在: {BERT_PATH}")
        print("请确认bert-base-chinese文件夹在项目根目录")
        exit(1)

    print(f"\nBERT路径: {BERT_PATH}")
    print("创建模型...")

    model = MAFSCN(
        bert_model_name=BERT_PATH,
        num_classes=3,
        dropout=0.3,
        use_multi_layer=False
    )
    model = model.to(device)
    model.eval()

    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n模型参数量:")
    print(f"  总参数: {total_params:,}")
    print(f"  可训练参数: {trainable_params:,}")

    # 模拟输入
    batch_size = 2
    seq_len = 128
    input_ids = torch.randint(0, 10000, (batch_size, seq_len)).to(device)
    attention_mask = torch.ones(batch_size, seq_len).to(device)

    print(f"\n测试前向传播...")
    with torch.no_grad():
        logits, weights_dict = model(input_ids, attention_mask)

    print(f"\n输出形状:")
    print(f"  logits: {logits.shape}")

    # 预测
    preds = torch.argmax(logits, dim=1)
    print(f"  预测类别: {preds.cpu().numpy()} (0=负面, 1=中性, 2=正面)")

    print(f"\n融合权重:")
    print(f"  通道注意力: {weights_dict['channel']:.4f}")
    print(f"  空间注意力: {weights_dict['spatial']:.4f}")
    print(f"  交叉注意力: {weights_dict['cross']:.4f}")

    print("\n" + "=" * 60)
    print("✅ MAFSCN模型测试通过！")
    print("=" * 60)