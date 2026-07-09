"""
MAFSCN 景区智能分析系统 - Web UI
Flask 应用入口
"""

import os
import sys
import socket
import torch
import pandas as pd
import numpy as np
import json
from flask import Flask, render_template, send_from_directory, request, jsonify

# 项目根目录
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

# Windows 中文主机名补丁（必须在任何 socket 操作之前）
if sys.platform == 'win32':
    original_getfqdn = socket.getfqdn
    try:
        original_getfqdn('127.0.0.1')
    except UnicodeDecodeError:
        socket.getfqdn = lambda name: 'localhost'

app = Flask(__name__,
            template_folder=os.path.join(PROJECT_ROOT, 'web', 'templates'),
            static_folder=os.path.join(PROJECT_ROOT, 'web', 'static'))

print(f"[DEBUG] app created at id={id(app)}", flush=True)

# ============================================================
# 全局：加载推荐模型和数据（启动时加载一次）
# ============================================================

print("[OK] 加载景区数据...", flush=True)
scenic_df = pd.read_excel(os.path.join(PROJECT_ROOT, 'data', '景区.xlsx'))
# 列名: 景区名称, 地址, 门票价格, 推荐理由

# 景区名称 → 图片文件夹映射
SCENIC_IMAGE_MAP = {
    '冰雪大世界': '冰雪大世界',
    '兵马俑': '兵马俑',
    '都江堰': '都江堰',
    '峨眉山': '峨眉山',
    '故宫': '故宫',
    '龙门石窟': '龙门石窟',
    '清明上河园': '清明上河园',
    '上海迪士尼': '上海迪士尼',
    '万岁山武侠城': '万岁山',
    '玉龙雪山': '玉龙雪山',
    '云台山': '云台山',
    '长白山': '长白山',
}

# 构建景区信息字典
scenic_info = {}
for _, row in scenic_df.iterrows():
    name = row.iloc[0]
    folder = SCENIC_IMAGE_MAP.get(name, name)
    scenic_info[name] = {
        'name': name,
        'address': row.iloc[1],
        'price': row.iloc[2],
        'reason': row.iloc[3],
        'intro': row.iloc[4] if len(row) > 4 else '',
        'hours': row.iloc[5] if len(row) > 5 else '',
        'policy': row.iloc[6] if len(row) > 6 else '',
        'phone': row.iloc[7] if len(row) > 7 else '',
        'image1': f'/data/scenic_image/{folder}/1.jpg',
        'image2': f'/data/scenic_image/{folder}/2.jpg'
    }

print(f"[OK] 已加载 {len(scenic_info)} 个景区信息", flush=True)

# 加载推荐模型
print("[OK] 加载推荐模型...", flush=True)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

from src.models.bert_classifier import BERTMultiClassifier
from transformers import BertTokenizer

BERT_PATH = os.path.join(PROJECT_ROOT, 'bert-base-chinese')
MODEL_PATH = os.path.join(PROJECT_ROOT, 'results/models/bert_recommend_model.pth')

# 从预处理数据获取景区列表
preproc_df = pd.read_csv(os.path.join(PROJECT_ROOT, 'data', 'preprocessed_data.csv'))
scenic_names = preproc_df['来源景区'].unique().tolist()

tokenizer = BertTokenizer.from_pretrained(BERT_PATH)
model = BERTMultiClassifier(len(scenic_names), bert_model_name=BERT_PATH).to(device)
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f"[OK] 模型加载成功: {MODEL_PATH}", flush=True)
model.eval()

# 加载景区关键词数据
keywords_path = os.path.join(PROJECT_ROOT, 'data', 'processed', 'scenic_keywords.csv')
scenic_keywords = {}
if os.path.exists(keywords_path):
    kw_df = pd.read_csv(keywords_path)
    for _, row in kw_df.iterrows():
        scenic_keywords[row.iloc[0]] = {
            'pos_keywords': row.iloc[1] if pd.notna(row.iloc[1]) else '',
            'neg_keywords': row.iloc[2] if pd.notna(row.iloc[2]) else ''
        }


# ============================================================
# 推荐函数
# ============================================================

def recommend(text, top_k=5):
    """执行推荐"""
    encoding = tokenizer(
        text, truncation=True, padding='max_length',
        max_length=128, return_tensors='pt'
    )
    input_ids = encoding['input_ids'].to(device)
    attention_mask = encoding['attention_mask'].to(device)

    with torch.no_grad():
        logits = model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=1)
        top_probs, top_indices = torch.topk(probs, k=top_k, dim=1)

    results = []
    for i in range(top_k):
        idx = top_indices[0][i].item()
        prob = round(top_probs[0][i].item(), 4)
        name = scenic_names[idx]

        info = scenic_info.get(name, {})
        kw = scenic_keywords.get(name, {})

        results.append({
            'rank': i + 1,
            'scenic': name,
            'confidence': prob,
            'address': info.get('address', ''),
            'price': info.get('price', ''),
            'reason': info.get('reason', ''),
            'image': info.get('image1', ''),
            'pos_keywords': kw.get('pos_keywords', ''),
            'neg_keywords': kw.get('neg_keywords', '')
        })

    return results


# ============================================================
# 路由
# ============================================================

@app.route('/')
def index():
    """主页面"""
    return render_template('index.html')


@app.route('/data/video/<filename>')
def serve_video(filename):
    """提供视频文件"""
    video_dir = os.path.join(PROJECT_ROOT, 'data', '视频')
    return send_from_directory(video_dir, filename)


@app.route('/data/scenic_image/<folder>/<filename>')
def serve_scenic_image(folder, filename):
    """提供景区图片"""
    image_dir = os.path.join(PROJECT_ROOT, 'data', '景区图片', folder)
    return send_from_directory(image_dir, filename)


@app.route('/api/ping')
def api_ping():
    """测试端点"""
    rules = [str(r) for r in app.url_map.iter_rules()]
    print(f"[PING] App id={id(app)}, rules={rules}", flush=True)
    return jsonify({'status': 'ok', 'routes': rules})

@app.route('/api/scenic/detail')
def api_scenic_detail():
    """景区详情 API"""
    name = request.args.get('name', '')
    info = scenic_info.get(name)
    if not info:
        return jsonify({'error': '景区不存在'}), 404
    return jsonify(info)


@app.route('/api/recommend', methods=['POST'])
def api_recommend():
    """推荐 API"""
    data = request.get_json()
    text = data.get('text', '')
    top_k = data.get('top_k', 5)

    if not text.strip():
        return jsonify({'error': '请输入您的需求'}), 400

    results = recommend(text, top_k=top_k)
    return jsonify({'results': results})


# 景区详情页路由
@app.route('/scenic/<name>')
def scenic_detail_page(name):
    """景区详情页面"""
    info = scenic_info.get(name)
    if not info:
        for k, v in scenic_info.items():
            if name in k or k in name:
                info = v
                break
    if not info:
        return '<h1>景区不存在</h1><a href="/">返回首页</a>', 404
    return render_template('scenic_detail.html', info=info)


# ============================================================
# 启动
# ============================================================

if __name__ == '__main__':
    import socket
    import threading
    import webbrowser

    # Windows GBK 终端兼容
    if sys.stdout.encoding and sys.stdout.encoding.lower() in ('gbk', 'gb2312'):
        import io
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

    # 获取本机局域网IP
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        LAN_IP = s.getsockname()[0]
        s.close()
    except Exception:
        LAN_IP = '本机IP地址'

    print("\n" + "=" * 55)
    print("  🏔️  MAFSCN 景区智能推荐系统已启动!")
    print("  本机访问:  http://127.0.0.1:5000")
    print("=" * 55)

    # 启动后自动打开浏览器
    def open_browser():
        url = 'http://127.0.0.1:5000'
        print(f"\n[OK] 正在自动打开浏览器: {url}")
        webbrowser.open(url)

    threading.Timer(1.5, open_browser).start()

    app.run(debug=False, host='0.0.0.0', port=5000)
