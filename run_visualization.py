"""
一键生成所有可视化图表
"""

import os
import sys
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent
os.chdir(PROJECT_ROOT)

print("=" * 60)
print("开始生成所有可视化图表")
print("=" * 60)

# 1. 数据处理
print("\n[1/4] 数据处理...")
subprocess.run(["python", "src/data_processing/merge_data.py"], check=True)
subprocess.run(["python", "src/data_processing/extract_keywords.py"], check=True)

# 2. 情感分布图
print("\n[2/4] 情感分布图...")
subprocess.run(["python", "src/visualization/emotion_charts.py"], check=True)

# 3. 词云图
print("\n[3/4] 词云图...")
subprocess.run(["python", "src/visualization/wordcloud_charts.py"], check=True)

# 4. 雷达图
print("\n[4/4] 雷达图...")
subprocess.run(["python", "src/visualization/radar_charts.py"], check=True)

print("\n" + "=" * 60)
print("✅ 所有可视化图表已生成！")
print(f"输出目录: results/visualization/")
print("=" * 60)