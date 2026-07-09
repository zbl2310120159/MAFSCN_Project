"""
配置文件 - 所有超参数集中管理
"""

import torch
import os


# ============================================================
# 路径配置
# ============================================================
class PathConfig:
    # 获取项目根目录（自动识别）
    PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

    # 数据路径 - 使用绝对路径避免出错
    DATA_RAW = os.path.join(PROJECT_ROOT, 'data', 'data.xlsx')
    DATA_PREPROCESSED = os.path.join(PROJECT_ROOT, 'data', 'preprocessed_data.csv')

    # 模型保存路径
    MODEL_DIR = os.path.join(PROJECT_ROOT, 'results', 'models')
    BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'best_mafscn_model.pth')
    KMEANS_MODEL_PATH = os.path.join(MODEL_DIR, 'kmeans_model.pkl')
    SCALER_PATH = os.path.join(MODEL_DIR, 'scaler.pkl')

    # 结果输出路径
    FIGURE_DIR = os.path.join(PROJECT_ROOT, 'results', 'figures')
    LOG_DIR = os.path.join(PROJECT_ROOT, 'results', 'logs')

    # BERT模型路径
    BERT_MODEL_NAME = './bert-base-chinese'

# ============================================================
# 数据预处理配置
# ============================================================
class DataConfig:
    MAX_SEQ_LEN = 128  # 最大序列长度
    TEST_SIZE = 0.3  # 测试集比例
    RANDOM_SEED = 42  # 随机种子

    # 情感标签映射（根据你的数据调整）
    # 假设：评分 1-2分 → 负面(0), 3分 → 中性(1), 4-5分 → 正面(2)
    SENTIMENT_MAP = {
        1: 0,  # 负面
        2: 0,  # 负面
        3: 1,  # 中性
        4: 2,  # 正面
        5: 2  # 正面
    }


# ============================================================
# 模型配置
# ============================================================
class ModelConfig:
    HIDDEN_SIZE = 768  # BERT隐藏层维度
    NUM_CLASSES = 3  # 三分类：负面/中性/正面
    DROPOUT = 0.3  # Dropout率
    REDUCTION = 16  # 通道注意力压缩比


# ============================================================
# 训练配置
# ============================================================
class TrainConfig:
    BATCH_SIZE = 32  # 批次大小（根据GPU内存调整）
    EPOCHS = 10  # 训练轮数
    LEARNING_RATE_BERT = 2e-5  # BERT部分学习率
    LEARNING_RATE_FUSION = 5e-3  # 融合权重学习率（更高）
    WARMUP_RATIO = 0.1  # 预热比例
    MAX_GRAD_NORM = 1.0  # 梯度裁剪
    EARLY_STOP_PATIENCE = 3  # 早停耐心值


# ============================================================
# K-Means聚类配置
# ============================================================
class KMeansConfig:
    K_VALUES = range(2, 11)  # 测试的K值范围
    BEST_K = 4  # 最佳K值（根据肘部法则确定）
    SAMPLE_SIZE_TSNE = 5000  # t-SNE采样数量


# ============================================================
# 设备配置
# ============================================================
def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ============================================================
# 创建必要文件夹
# ============================================================
def create_dirs():
    """创建所有需要的文件夹"""
    dirs = [
        'data',
        PathConfig.MODEL_DIR,
        PathConfig.FIGURE_DIR,
        PathConfig.LOG_DIR,
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    print("✅ 所有文件夹已创建")


# 随机种子
def set_seed(seed=42):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


if __name__ == '__main__':
    create_dirs()
    print(f"设备: {get_device()}")
    print(f"BERT模型路径: {PathConfig.BERT_MODEL_NAME}")