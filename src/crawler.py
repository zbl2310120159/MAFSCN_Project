import re
import requests
import time
import os
import random
from datetime import datetime
from openpyxl import Workbook, load_workbook
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(CURRENT_DIR)
DATA_RAW_DIR = os.path.join(PROJECT_ROOT, "data", "raw")
# ==================== 景区列表 ====================
SCENIC_SPOTS = [
    {"name": "冰雪大世界", "poiId": 80633},
    {"name": "都江堰", "poiId": 76447},
    {"name": "龙门石窟", "poiId": 77498},
    {"name": "清明上河园", "poiId": 10758165},
    {"name": "万岁山武侠城", "poiId": 89889},
    {"name": "长白山", "poiId": 97659},
    {"name": "峨眉山", "poiId": 91796},
    {"name": "云台山", "poiId": 87010},
    {"name": "故宫", "poiId": 75595},
    {"name": "兵马俑", "poiId": 75682},
    {"name": "上海迪士尼", "poiId": 13412802},
    {"name": "玉龙雪山", "poiId": 75919},
]
"""
    {"name": "冰雪大世界", "poiId": 80633},
    {"name": "都江堰", "poiId": 76447},
    {"name": "龙门石窟", "poiId": 77498},
    {"name": "清明上河园", "poiId": 10758165},
    {"name": "万岁山武侠城", "poiId": 89889},
    {"name": "长白山", "poiId": 97659},
    {"name": "峨眉山", "poiId": 91796},
    {"name": "云台山", "poiId": 87010},
    {"name": "故宫", "poiId": 75595},
    {"name": "兵马俑", "poiId": 75682},
    {"name": "上海迪士尼", "poiId": 13412802},
    {"name": "玉龙雪山", "poiId": 75919},
"""
# ==================== Cookie 配置 ====================
COOKIE = "UBT_VID=1775053080563.9f88U4iGsi8m; _bfa=1.1775053080563.9f88U4iGsi8m.1.1783300690922.1783300780848.15.4.290510; GUID=09031023118427407755; MKT_CKID=1775053080939.8ha16.f78m; _jzqco=%7C%7C%7C%7C1783249570231%7C1.1888530215.1775053080941.1783300691137.1783300781136.1783300691137.1783300781136.undefined.0.0.92.92; _RGUID=e4ea3ab6-f33b-43e2-9b8b-4d7dac582d93; Hm_lvt_a8d6737197d542432f4ff4abc6e06384=1783249570,1783252486,1783297076; nfes_isSupportWebP=1; _ga_9BZF483VNQ=GS2.1.s1783300501$o10$g0$t1783300501$j60$l0$h0; _ga=GA1.1.792375499.1775104653; _ga_5DVRDQD429=GS2.1.s1783300501$o10$g0$t1783300501$j60$l0$h72924014; _ga_B77BES1Z8Z=GS2.1.s1783300501$o10$g0$t1783300501$j60$l0$h0; _abtest_userid=fbacf292-7a07-4ba2-846d-9d0e2714fb89; Session=smartlinkcode=U130727&smartlinklanguage=zh&SmartLinkKeyWord=&SmartLinkQuary=&SmartLinkHost=; Union=AllianceID=4902&SID=130727&OUID=&createtime=1783300501&Expires=1783905301015; MKT_Pagesource=PC; Hm_lpvt_a8d6737197d542432f4ff4abc6e06384=1783300502; HMACCOUNT=7ACEA2230E5920CE"

HEADERS = {
    "Cookie": COOKIE,  # 上面的那一大串
    "x-ctx-wclient-req": "0cd0ab4e32acdfdf0af04b4d606bad97",
    "x-ctx-ubt-vid": "1783253217590.cd3dAENcxKyZ",
    "x-ctx-ubt-pageid": "290510",
    "x-ctx-ubt-pvid": "7",
    "x-ctx-ubt-sid": "2"
}

# ==================== 辅助函数 ====================
def clean_cookie(cookie_str):
    if not cookie_str:
        return ""
    cookie_str = re.sub(r'[^\x00-\x7F]+', '', cookie_str)
    cookie_str = cookie_str.replace('...', '')
    cookie_str = re.sub(r';+', ';', cookie_str)
    cookie_str = re.sub(r'\s+', ' ', cookie_str).strip()
    return cookie_str


def init_excel(output_file):
    wb = Workbook()
    ws = wb.active
    ws.title = "评论数据"
    headers = ["评论ID", "用户昵称", "会员等级", "综合评分", "景色评分", "趣味评分", "性价比评分",
               "评论内容", "发布时间", "有用数", "回复数", "图片数量", "图片链接", "IP归属地",
               "游客类型", "来源", "是否有视频"]
    ws.append(headers)
    wb.save(output_file)
    return wb, ws


def append_to_excel(comments, output_file):
    if not os.path.exists(output_file):
        init_excel(output_file)
    wb = load_workbook(output_file)
    ws = wb.active
    for c in comments:
        ws.append([
            c.get("comment_id"), c.get("user_nick"), c.get("user_level"),
            c.get("score"), c.get("score_scenery"), c.get("score_fun"), c.get("score_value"),
            c.get("content"), c.get("publish_time"), c.get("useful_count"), c.get("reply_count"),
            c.get("image_count"), c.get("images"), c.get("ip_located"),
            c.get("tourist_type"), c.get("from_order"), c.get("has_video")
        ])
    wb.save(output_file)


def load_existing_ids(output_file):
    existing_ids = set()
    if os.path.exists(output_file):
        try:
            wb = load_workbook(output_file)
            for row in wb.active.iter_rows(min_row=2, values_only=True):
                if row[0]:
                    existing_ids.add(int(row[0]))
        except:
            pass
    return existing_ids


# ==================== 核心爬取函数 ====================
def get_comments(page_index, poi_id, tag_id=-12, max_retries=3):
    url = "https://m.ctrip.com/restapi/soa2/13444/json/getCommentCollapseList"
    guid = "09031133219545263201"
    timestamp = int(time.time() * 1000)
    random_num = random.randint(100000, 9999999)

    params = {
        "_fxpcqlniredt": guid,
        "x-traceID": f"{guid}-{timestamp}-{random_num}"
    }

    payload = {
        "arg": {
            "channelType": 2,
            "collapseType": 0,
            "commentTagId": tag_id,
            "pageIndex": page_index,
            "pageSize": 10,
            "poiId": poi_id,
            "sourceType": 1,
            "sortType": 6,
            "starType": 0
        },
        "head": {
            "cid": guid,
            "ctok": "",
            "cver": "1.0",
            "lang": "01",
            "sid": "8888",
            "syscode": "09",
            "auth": "",
            "xsid": "",
            "extension": []
        }
    }

    request_headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:149.0) Gecko/20100101 Firefox/149.0",
        "Content-Type": "application/json",
        "Referer": "https://you.ctrip.com/",
        "Origin": "https://you.ctrip.com",
        "Cookie": clean_cookie(COOKIE),
        "Accept": "application/json",
        "Accept-Language": "zh-CN,zh;q=0.9",
        "Connection": "keep-alive"
    }
    if HEADERS.get("x-ctx-wclient-req"):
        request_headers["x-ctx-wclient-req"] = HEADERS["x-ctx-wclient-req"]
    if HEADERS.get("x-ctx-ubt-vid"):
        request_headers["x-ctx-ubt-vid"] = HEADERS["x-ctx-ubt-vid"]

    for attempt in range(max_retries):
        try:
            response = requests.post(url, params=params, json=payload, headers=request_headers, timeout=15)
            if response.status_code == 200:
                return response.json()
        except:
            pass
        time.sleep(2)
    return None


def parse_comments(data):
    if not data:
        return []
    items = data.get("result", {}).get("items")
    if not items:
        return []

    parsed = []
    for item in items:
        if not item:
            continue
        user_info = item.get("userInfo") or {}

        scores = {}
        for s in (item.get("scores") or []):
            if s and isinstance(s, dict):
                scores[s.get("name", "")] = s.get("score", 0)

        images = []
        for img in (item.get("images") or []):
            if img and isinstance(img, dict):
                img_url = img.get("imageSrcUrl")
                if img_url:
                    images.append(img_url)

        publish_time = item.get("publishTime")
        if publish_time and isinstance(publish_time, str):
            match = re.search(r'(\d+)', publish_time)
            if match:
                ts = int(match.group(1)) / 1000
                publish_time = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")

        content = (item.get("content") or "").replace("\n", " ").replace("\r", " ")
        content = re.sub(r'\s+', ' ', content).strip()

        parsed.append({
            "comment_id": item.get("commentId"),
            "user_nick": user_info.get("userNick"),
            "user_level": user_info.get("userMember"),
            "score": item.get("score"),
            "score_scenery": scores.get("景色"),
            "score_fun": scores.get("趣味"),
            "score_value": scores.get("性价比"),
            "content": content,
            "publish_time": publish_time,
            "useful_count": item.get("usefulCount", 0),
            "reply_count": item.get("replyCount", 0),
            "image_count": len(images),
            "images": "\n".join(images) if images else "",
            "ip_located": item.get("ipLocatedName"),
            "tourist_type": item.get("touristTypeDisplay"),
            "from_order": item.get("fromTypeText"),
            "has_video": 1 if (item.get("videos") or []) else 0
        })
    return parsed


def crawl_spot(spot_name, poi_id, max_pages=300, tag_id=-12):
    """爬取单个景区"""
    os.makedirs(DATA_RAW_DIR, exist_ok=True)
    output_file = os.path.join(DATA_RAW_DIR, f"{spot_name}差评.xlsx")

    print(f"\n{'='*50}")
    print(f"正在爬取: {spot_name} (poiId: {poi_id})")
    print(f"{'='*50}")

    existing_ids = load_existing_ids(output_file)
    print(f"已存在: {len(existing_ids)} 条")

    # 获取总页数
    first_page = get_comments(1, poi_id, tag_id)
    if not first_page or first_page.get("code") != 200:
        print(f"❌ 获取 {spot_name} 数据失败")
        return

    total = first_page.get("result", {}).get("totalCount", 0)
    total_pages = min((total + 9) // 10, max_pages)
    print(f"总评论: {total} 条, 共 {total_pages} 页")

    new_count = 0
    for page in range(1, total_pages + 1):
        data = get_comments(page, poi_id, tag_id)
        if not data or data.get("code") != 200:
            continue

        comments = parse_comments(data)
        if not comments:
            continue

        new_comments = [c for c in comments if c["comment_id"] not in existing_ids]
        if new_comments:
            append_to_excel(new_comments, output_file)
            existing_ids.update([c["comment_id"] for c in new_comments])
            new_count += len(new_comments)
            print(f"  第 {page}/{total_pages} 页 ✅ +{len(new_comments)} 条 (累计 {new_count} 条)")

        time.sleep(0.5)

    print(f"✅ {spot_name} 完成! 共 {len(existing_ids)} 条, 本次新增 {new_count} 条")


# ==================== 主函数 ====================
def main():
    print("=" * 50)
    print("携程多景区评论爬虫")
    print("=" * 50)

    for spot in SCENIC_SPOTS:
        crawl_spot(spot["name"], spot["poiId"], max_pages=30, tag_id=-12)

    print("\n" + "=" * 50)
    print("✅ 所有景区爬取完成！")
    print(f"数据保存在: data/raw/")
    print("=" * 50)


if __name__ == "__main__":
    main()