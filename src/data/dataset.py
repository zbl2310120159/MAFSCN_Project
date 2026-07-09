"""
PyTorch Dataset类
用于加载预处理后的评论数据
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config import DataConfig, PathConfig


class CommentDataset(Dataset):
    """
    景区评论数据集类
    """

    def __init__(self, texts, labels, tokenizer, max_len=None):
        """
        初始化数据集

        Args:
            texts: 文本列表（分词后的文本）
            labels: 标签列表
            tokenizer: BERT tokenizer
            max_len: 最大序列长度
        """
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len if max_len else DataConfig.MAX_SEQ_LEN

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        """
        返回一个样本

        Returns:
            dict: {'input_ids': tensor, 'attention_mask': tensor, 'label': tensor}
        """
        text = str(self.texts[idx])
        label = self.labels[idx]

        # 使用BERT tokenizer编码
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


def load_data():
    """
    加载预处理后的数据

    Returns:
        texts: 文本列表
        labels: 标签列表
        df: 原始DataFrame
    """
    df = pd.read_csv(PathConfig.DATA_PREPROCESSED)

    # 使用分词后的文本
    texts = df['segmented'].astype(str).tolist()
    labels = df['label'].tolist()

    print(f"加载数据: {len(texts)}条")
    print(f"  正面(2): {(np.array(labels) == 2).sum()}条")
    print(f"  中性(1): {(np.array(labels) == 1).sum()}条")
    print(f"  负面(0): {(np.array(labels) == 0).sum()}条")

    return texts, labels, df


if __name__ == '__main__':
    import numpy as np

    texts, labels, df = load_data()
    print(f"\n示例文本: {texts[0][:100]}...")
    print(f"示例标签: {labels[0]}")