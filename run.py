"""
服务器启动入口
"""
import sys
import os
import socket

# Windows GBK 终端兼容
if sys.stdout.encoding and sys.stdout.encoding.lower() in ('gbk', 'gb2312'):
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# 中文主机名补丁
if sys.platform == 'win32':
    try:
        socket.getfqdn('127.0.0.1')
    except UnicodeDecodeError:
        socket.getfqdn = lambda name: 'localhost'

os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'

# 导入 app 模块
import app as app_module

# 获取 Flask app 实例
flask_app = app_module.app

# ====== 在这里注册景区详情路由（直接添加 URL 规则）======

import pandas as pd
from flask import render_template

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# 加载景区信息
scenic_df = pd.read_excel(os.path.join(PROJECT_ROOT, 'data', '景区.xlsx'))
scenic_info = {}
SCENIC_IMAGE_MAP = {
    '冰雪大世界': '冰雪大世界', '兵马俑': '兵马俑', '都江堰': '都江堰',
    '峨眉山': '峨眉山', '故宫': '故宫', '龙门石窟': '龙门石窟',
    '清明上河园': '清明上河园', '上海迪士尼': '上海迪士尼',
    '万岁山武侠城': '万岁山', '玉龙雪山': '玉龙雪山', '云台山': '云台山', '长白山': '长白山',
}
for _, row in scenic_df.iterrows():
    name = row.iloc[0]
    folder = SCENIC_IMAGE_MAP.get(name, name)
    scenic_info[name] = {
        'name': name, 'address': row.iloc[1], 'price': row.iloc[2],
        'reason': row.iloc[3], 'intro': row.iloc[4] if len(row) > 4 else '',
        'hours': row.iloc[5] if len(row) > 5 else '',
        'policy': row.iloc[6] if len(row) > 6 else '',
        'phone': row.iloc[7] if len(row) > 7 else '',
        'image1': f'/data/scenic_image/{folder}/1.jpg',
        'image2': f'/data/scenic_image/{folder}/2.jpg'
    }

# 使用 add_url_rule 直接注册（避免 @decorator 可能的问题）
def scenic_detail(name):
    info = scenic_info.get(name)
    if not info:
        for k, v in scenic_info.items():
            if name in k or k in name:
                info = v
                break
    if not info:
        return '<h1>景区不存在</h1><a href="/">返回首页</a>', 404
    return render_template('scenic_detail.html', info=info)

flask_app.add_url_rule('/scenic/<name>', endpoint='scenic_detail_page', view_func=scenic_detail)

# 验证路由是否注册成功
print(f"[OK] 所有路由: {[r.rule for r in flask_app.url_map.iter_rules() if 'scenic' in r.rule or 'api' in r.rule]}")

if __name__ == '__main__':
    import threading
    import webbrowser

    def open_browser():
        url = 'http://127.0.0.1:5000'
        print(f"\n[OK] 正在自动打开浏览器: {url}")
        webbrowser.open(url)

    threading.Timer(1.5, open_browser).start()

    # 获取本机局域网IP
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        LAN_IP = s.getsockname()[0]
        s.close()
    except Exception:
        LAN_IP = '本机IP地址'

    print("=" * 55)
    print("  🏔️  MAFSCN 景区智能推荐系统已启动!")
    print("  本机访问:      http://127.0.0.1:5000")
    print(f"  局域网访问:     http://{LAN_IP}:5000")
    if LAN_IP != '本机IP地址':
        print("  📢 其他电脑请在浏览器输入上方「局域网访问」地址")
        print("  ⚠️  如无法连接，请检查 Windows 防火墙是否放行端口 5000")
    print("=" * 55)
    from waitress import serve
    serve(flask_app, host='0.0.0.0', port=5000)
