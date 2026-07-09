"""
数据预处理模块
功能：文本清洗、分词、标签生成
"""

import pandas as pd
import jieba
import re
import os
import sys

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from config import DataConfig, PathConfig, set_seed


class DataPreprocessor:
    """数据预处理器"""

    def __init__(self):
        self.stopwords = self._load_stopwords()
        set_seed(DataConfig.RANDOM_SEED)

    def _load_stopwords(self):
        """加载停用词表"""
        # 基础停用词
        stopwords = {
            '的', '了', '是', '在', '我', '有', '和', '就', '不', '人', '都', '一', '一个',
            '也', '很', '到', '说', '去', '会', '这', '那', '要', '可以', '我们', '他们',
            '你们', '自己', '这个', '那个', '什么', '怎么', '为什么', '因为', '所以', '但是',
            '如果', '虽然', '然而', '而且', '或者', '就是', '只是', '还是', '又', '才',
            '哦', '吧', '呢', '啦', '嘛', '呀', '啊', '嗯', '哈哈', '呵呵', '嘻嘻',
            '非常', '比较', '特别', '有点', '一些', '一点', '一下', '一直', '已经',
            '可以', '应该', '需要', '想要', '觉得', '感觉', '知道', '希望', '建议',
            '还有', '只有', '只要', '由于', '于是', '然而', '所以', '因而', '因此',
            '从而', '而且', '并且', '况且', '何况', '与其', '宁可', '还是',
            # 添加景区评论常见无意义词
            '我们', '他们', '你们', '自己', '这个', '那个', '什么', '怎么', '为什么'
        }
        return stopwords

    def clean_text(self, text):
        """
        文本清洗
        去除emoji、特殊字符，保留中文、英文、数字、常用标点
        """
        if pd.isna(text):
            return ""
        text = str(text)

        # 保留：中文、英文、数字、常用标点
        pattern = re.compile(r'[^\u4e00-\u9fa5a-zA-Z0-9，。！？；：""''（）【】、]')
        text = pattern.sub('', text)

        # 去除多余空格
        text = re.sub(r'\s+', ' ', text).strip()

        # 如果清洗后为空，给一个默认值
        if len(text) == 0:
            text = "游客评论"

        return text

    def segment_text(self, text):
        """
        中文分词
        """
        if len(text) < 2:
            return ""

        # 使用jieba分词
        words = jieba.lcut(text)

        # 过滤
        filtered_words = []
        for w in words:
            w = w.strip()
            if len(w) <= 1:  # 去除单字
                continue
            if w in self.stopwords:  # 去除停用词
                continue
            filtered_words.append(w)

        return ' '.join(filtered_words)

    def generate_labels(self, rating):
        """
        根据评分生成情感标签
        """
        return DataConfig.SENTIMENT_MAP.get(rating, 1)  # 默认中性

    def process(self, input_path=None, output_path=None):
        """
        完整预处理流程
        """
        if input_path is None:
            input_path = PathConfig.DATA_RAW
        if output_path is None:
            output_path = PathConfig.DATA_PREPROCESSED

        print("=" * 60)
        print("开始数据预处理")
        print("=" * 60)

        # 1. 读取数据
        print("\n[1/5] 读取原始数据...")
        df = pd.read_excel(input_path)
        print(f"   原始数据量: {len(df)}条")
        print(f"   列名: {list(df.columns)}")

        # 2. 文本清洗
        print("\n[2/5] 文本清洗...")
        df['cleaned_content'] = df['评论内容'].apply(self.clean_text)

        # 展示示例
        print("   示例:")
        for i in range(min(3, len(df))):
            print(f"     原: {df['评论内容'].iloc[i][:50]}...")
            print(f"     后: {df['cleaned_content'].iloc[i][:50]}...")

        # 3. 分词
        print("\n[3/5] 分词处理...")
        df['segmented'] = df['cleaned_content'].apply(self.segment_text)

        # 4. 生成标签
        print("\n[4/5] 生成情感标签...")
        if '评分' in df.columns:
            df['label'] = df['评分'].apply(self.generate_labels)
        else:
            print("   ⚠️ 未找到'评分'列，请检查数据")
            return None

        # 5. 清理空评论
        print("\n[5/5] 清理空评论...")
        before = len(df)
        df = df[df['segmented'] != ''].reset_index(drop=True)
        after = len(df)
        print(f"   删除空评论: {before - after}条")
        print(f"   最终数据: {after}条")

        # 统计信息
        print("\n" + "-" * 40)
        print("预处理统计:")
        print(f"  正面评论(2): {(df['label'] == 2).sum()}条")
        print(f"  中性评论(1): {(df['label'] == 1).sum()}条")
        print(f"  负面评论(0): {(df['label'] == 0).sum()}条")

        # 保存
        df.to_csv(output_path, index=False, encoding='utf-8-sig')
        print(f"\n✅ 预处理完成，保存至: {output_path}")

        return df


def main():
    """主函数"""
    preprocessor = DataPreprocessor()
    df = preprocessor.process()
    return df


if __name__ == '__main__':
    main()