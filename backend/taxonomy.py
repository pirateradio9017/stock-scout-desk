"""Single Source of Truth (SSOT) for Stock Scout Desk sector/cluster normalization & mainline taxonomy.

Eliminates cross-bucket misclassifications across both US & CN wide universes, custom watchlists,
on-demand single-stock queries, Hard-Tech board filtering, and Eastmoney real-time board rules:
- Keeps M1..M9 causal mainlines strictly true to their titles (no legacy publishing/media/telecom
  inside optical-transceiver / AI-software M2; no construction/environmental/waste inside robotics/defense;
  no pure SaaS/solar/mining inside semiconductor hardware M1).
- Auto-loads authoritative read-only metadata (`sw_industry_code`, `gics_sector`, `gics_sub_industry`)
  from `quant-research-desk/data/factors/*/universe_manifest.json` without touching `data/raw/`.
- Provides forward-looking industry-code & keyword guardrails so future universe additions and
  out-of-universe dynamic ticker lookups never silently drift into the wrong mainline again.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from backend.session_rotation import (
    CN_ROTATION_THEMES,
    CN_THEME_META,
)

APP_ROOT = Path(__file__).resolve().parents[1]


def _resolve_quant_root() -> Path:
    env_p = os.environ.get("QUANT_DESK_ROOT", "").strip()
    if env_p:
        return Path(env_p).resolve()
    bundled = APP_ROOT / "quant-research-desk"
    if (bundled / "data" / "factors").is_dir():
        return bundled
    return APP_ROOT.parent / "quant-research-desk"


# ---------------------------------------------------------------------------
# Authoritative M1..M9 Causal Mainline Specs (US & CN)
# ---------------------------------------------------------------------------
MAINLINE_SPECS: dict[str, list[dict[str, Any]]] = {
    "US": [
        {
            "id": "M1",
            "title": "AI算力与半导体硬件链",
            "clusters": {"US_SEMI", "US_TECH", "US_ROBOT"},
            "proxy_etfs": ("SMH", "SOXX", "XLK"),
        },
        {
            "id": "M2",
            "title": "云计算网安与企业软件链",
            "clusters": {"US_CLOUD", "US_CYBER"},
            "proxy_etfs": ("IGV", "CIBR", "HACK", "SKYY"),
        },
        {
            "id": "M3",
            "title": "北美电力核电与算力基建链",
            "clusters": {"US_NUCLEAR", "US_INFRA"},
            "proxy_etfs": ("URA", "NLR", "GRID", "PAVE"),
        },
        {
            "id": "M4",
            "title": "航空防务与高端工业链",
            "clusters": {"US_DEFENSE", "US_IND"},
            "proxy_etfs": ("ITA", "XAR", "XLI"),
        },
        {
            "id": "M5",
            "title": "能源大宗与抗通胀资源链",
            "clusters": {"US_ENERGY", "US_MAT", "US_GOLD", "US_COMMOD"},
            "proxy_etfs": ("XLE", "XOP", "GLD", "COPX"),
        },
        {
            "id": "M6",
            "title": "创新医药与生命科学链",
            "clusters": {"US_BIOTECH", "US_HEALTH"},
            "proxy_etfs": ("XBI", "IBB", "XLV"),
        },
        {
            "id": "M7",
            "title": "金融信用与内需消费链",
            "clusters": {"US_FIN", "US_CONS", "US_AUTO", "US_REIT"},
            "proxy_etfs": ("XLF", "XLY", "ITB", "IYR"),
        },
        {
            "id": "M8",
            "title": "防御红利与跨资产对冲链",
            "clusters": {
                "US_STAPLE",
                "US_UTIL",
                "US_TELECOM",
                "US_RATES",
                "US_BROAD",
                "US_CREDIT",
                "US_SMALL",
                "US_INTL",
            },
            "proxy_etfs": ("XLP", "XLU", "TLT", "SCHD"),
        },
        {
            "id": "M9",
            "title": "传媒娱乐与互动内容链",
            "clusters": {"US_MEDIA", "US_COMM"},
            "proxy_etfs": ("XLC",),
        },
    ],
    "CN": [
        {
            "id": "M1",
            "title": "国产算力与半导体芯片链",
            "clusters": {"CN_SEMI", "CN_CHIP_EQ", "CN_TECH"},
            "proxy_etfs": ("512480.SH", "561980.SH", "588200.SH"),
        },
        {
            "id": "M2",
            "title": "光模块通信与AI软件链",
            "clusters": {"CN_COMM", "CN_AI", "CN_SOFT"},
            "proxy_etfs": ("515880.SH", "159819.SZ", "515230.SH"),
        },
        {
            "id": "M3",
            "title": "机器人智驾与高端装备链",
            "clusters": {"CN_ROBOT", "CN_AUTO", "CN_DEFENSE", "CN_IND"},
            "proxy_etfs": ("562500.SH", "515030.SH", "512660.SH"),
        },
        {
            "id": "M4",
            "title": "新能源储能与电力电网链",
            "clusters": {"CN_BATT", "CN_SOLAR", "CN_UTIL"},
            "proxy_etfs": ("159755.SZ", "516160.SH", "159611.SZ"),
        },
        {
            "id": "M5",
            "title": "资源有色与能源化工链",
            "clusters": {"CN_RES", "CN_GOLD", "CN_OIL", "CN_ENERGY", "CN_MAT"},
            "proxy_etfs": ("512400.SH", "518880.SH", "561360.SH"),
        },
        {
            "id": "M6",
            "title": "创新药与医疗健康链",
            "clusters": {"CN_INNOV_PHARMA", "CN_PHARMA"},
            "proxy_etfs": ("159992.SZ", "512010.SH"),
        },
        {
            "id": "M7",
            "title": "非银金融与高股息红利链",
            "clusters": {"CN_BROKER", "CN_FIN", "CN_BANK", "CN_INS", "CN_DIV", "CN_BOND", "CN_TELECOM"},
            "proxy_etfs": ("512880.SH", "510880.SH", "512800.SH"),
        },
        {
            "id": "M8",
            "title": "内需消费与基建顺周期链",
            "clusters": {
                "CN_CONS",
                "CN_REAL",
                "CN_INFRA",
                "CN_ENV",
                "CN_TRANS",
                "CN_BROAD",
                "CN_MID",
                "CN_SMALL",
                "CN_GROWTH",
                "CN_CROSSBORDER",
                "CN_HK",
            },
            "proxy_etfs": ("159928.SZ", "510300.SH", "513180.SH"),
        },
        {
            "id": "M9",
            "title": "文化传媒与游戏影视链",
            "clusters": {"CN_MEDIA"},
            "proxy_etfs": ("512980.SH", "159869.SZ", "516010.SH"),
        },
    ],
}

# Supplementary ETF proxies for newly normalized sub-clusters (so RRG never loses its sector anchor)
EXTRA_CLUSTER_TO_ETF: dict[str, dict[str, str]] = {
    "US": {
        "US_MEDIA": "XLC",
        "US_TELECOM": "XLU",
    },
    "CN": {
        "CN_INFRA": "510300.SH",
        "CN_ENV": "510880.SH",
        "CN_TELECOM": "510880.SH",
    },
}

# ---------------------------------------------------------------------------
# Explicit Symbol Cluster Corrections (fixing mislabeled entries in manifests)
# ---------------------------------------------------------------------------
US_SYMBOL_CLUSTER_OVERRIDES: dict[str, str] = {
    # Solar mislabeled as US_SEMI
    "FSLR": "US_INFRA",
    "TAN": "US_INFRA",
    # Pure SaaS / cybersecurity / IT consulting / digital apps mislabeled as US_TECH (hardware)
    "ADSK": "US_CLOUD",
    "PTC": "US_CLOUD",
    "TYL": "US_CLOUD",
    "FICO": "US_CLOUD",
    "TOST": "US_CLOUD",
    "DUOL": "US_CLOUD",
    "TWLO": "US_CLOUD",
    "GDDY": "US_CLOUD",
    "VRSN": "US_CLOUD",
    "ROP": "US_CLOUD",
    "ACN": "US_CLOUD",
    "CTSH": "US_CLOUD",
    "IT": "US_CLOUD",
    "IBM": "US_CLOUD",
    "CDW": "US_CLOUD",
    "ADP": "US_CLOUD",
    "PAYX": "US_CLOUD",
    "GEN": "US_CYBER",
    "AKAM": "US_CYBER",
    "FFIV": "US_CYBER",
    # AI platforms / digital ads (stay in cloud/software M2, separate from legacy media)
    "GOOGL": "US_CLOUD",
    "META": "US_CLOUD",
    "APP": "US_CLOUD",
    "RDDT": "US_CLOUD",
    # Legacy telecom & cable carriers (out of M2 software -> M8 telecom dividend/defensive)
    "T": "US_TELECOM",
    "VZ": "US_TELECOM",
    "TMUS": "US_TELECOM",
    "CMCSA": "US_TELECOM",
    "CHTR": "US_TELECOM",
    "ECHO": "US_TELECOM",
    # Legacy media, movies, broadcasting, publishing, advertising, live events, gaming -> M9
    "DIS": "US_MEDIA",
    "NFLX": "US_MEDIA",
    "SPOT": "US_MEDIA",
    "FOXA": "US_MEDIA",
    "FOX": "US_MEDIA",
    "NWSA": "US_MEDIA",
    "NWS": "US_MEDIA",
    "SKYD": "US_MEDIA",
    "OMC": "US_MEDIA",
    "IPG": "US_MEDIA",
    "LYV": "US_MEDIA",
    "TKO": "US_MEDIA",
    "TTWO": "US_MEDIA",
    "RBLX": "US_MEDIA",
    "SE": "US_MEDIA",
    "WBD": "US_MEDIA",
    "PARA": "US_MEDIA",
    "TRI": "US_MEDIA",
    "XLC": "US_MEDIA",
    # Datacenter cooling / power infrastructure in US_IND -> M3
    "MOD": "US_INFRA",
    "HUBB": "US_INFRA",
    "GNRC": "US_INFRA",
    "TT": "US_INFRA",
    "JCI": "US_INFRA",
    # Waste management / pest control / environmental services in US_IND -> defensive M8
    "WM": "US_STAPLE",
    "RSG": "US_STAPLE",
    "ROL": "US_STAPLE",
    "VLTO": "US_UTIL",
    # Passenger airlines & ride-hailing in US_IND -> consumer travel M7
    "UBER": "US_CONS",
    "DAL": "US_CONS",
    "UAL": "US_CONS",
    "LUV": "US_CONS",
    "JETS": "US_CONS",
    # Financial credit / clearing / insurance data in US_IND -> financial M7
    "EFX": "US_FIN",
    "BR": "US_FIN",
    "VRSK": "US_FIN",
    # Chemicals mislabeled as US_IND -> materials M5
    "DD": "US_MAT",
    # Growth broad ETF
    "IWF": "US_BROAD",
    # Auto/AI hardware
    "TSLA": "US_ROBOT",
    "AAPL": "US_TECH",
}

CN_SYMBOL_CLUSTER_OVERRIDES: dict[str, str] = {
    # Ad media mislabeled as CN_COMM -> CN_MEDIA (M9)
    "002027.SZ": "CN_MEDIA",  # 分众传媒
    # Telecom dividend giants -> CN_TELECOM (M7, aligned with China Mobile 600941.SH)
    "600941.SH": "CN_TELECOM",  # 中国移动
    "601728.SH": "CN_TELECOM",  # 中国电信
    "600050.SH": "CN_TELECOM",  # 中国联通
    # AI ETF mislabeled as CN_TECH -> CN_AI (M2)
    "159819.SZ": "CN_AI",  # 人工智能ETF
    # Pure software / AI apps / cyber / IDC / FinTech IT mislabeled as CN_TECH (M1) -> CN_SOFT / CN_AI (M2)
    "002065.SZ": "CN_SOFT",  # 东华软件
    "002153.SZ": "CN_SOFT",  # 石基信息
    "002195.SZ": "CN_AI",  # 岩山科技
    "002212.SZ": "CN_SOFT",  # 天融信
    "002230.SZ": "CN_AI",  # 科大讯飞
    "002410.SZ": "CN_SOFT",  # 广联达
    "300017.SZ": "CN_SOFT",  # 网宿科技
    "300047.SZ": "CN_SOFT",  # 天源迪科
    "300085.SZ": "CN_SOFT",  # 银之杰
    "300166.SZ": "CN_SOFT",  # 东方国信
    "300339.SZ": "CN_SOFT",  # 润和软件
    "300442.SZ": "CN_AI",  # 润泽科技 (IDC)
    "300454.SZ": "CN_SOFT",  # 深信服
    "300496.SZ": "CN_SOFT",  # 中科创达
    "300803.SZ": "CN_SOFT",  # 指南针
    "300925.SZ": "CN_SOFT",  # 法本信息
    "301236.SZ": "CN_SOFT",  # 软通动力
    "301316.SZ": "CN_SOFT",  # 慧博云通
    "301396.SZ": "CN_AI",  # 宏景科技
    "600131.SH": "CN_SOFT",  # 国网信通
    "600536.SH": "CN_SOFT",  # 中国软件
    "600570.SH": "CN_SOFT",  # 恒生电子
    "600588.SH": "CN_SOFT",  # 用友网络
    "600602.SH": "CN_AI",  # 云赛智联
    "600845.SH": "CN_SOFT",  # 宝信软件
    "601360.SH": "CN_AI",  # 三六零
    "603881.SH": "CN_AI",  # 数据港 (IDC)
    "688111.SH": "CN_AI",  # 金山办公
    "688318.SH": "CN_SOFT",  # 财富趋势
    "688343.SH": "CN_AI",  # 云天励飞
    "688561.SH": "CN_SOFT",  # 奇安信
    "688568.SH": "CN_AI",  # 中科星图
    "688615.SH": "CN_AI",  # 合合信息
    "688692.SH": "CN_SOFT",  # 达梦数据
    "002335.SZ": "CN_AI",  # 科华数据 (IDC + UPS)
    # Non-semi resources / chemicals / materials mislabeled as CN_TECH or CN_SEMI -> CN_RES / CN_MAT (M5)
    "000657.SZ": "CN_RES",  # 中钨高新 (钨矿/硬质合金)
    "002080.SZ": "CN_MAT",  # 中材科技 (玻纤/风电叶片)
    "301526.SZ": "CN_MAT",  # 国际复材 (玻纤)
    "002585.SZ": "CN_MAT",  # 双星新材 (聚酯薄膜)
    "002886.SZ": "CN_MAT",  # 沃特股份 (工程塑料)
    "301591.SZ": "CN_MAT",  # 肯特股份 (工程塑料密封件)
    "605488.SH": "CN_MAT",  # 福莱新材 (喷墨材料/涂布膜)
    "605589.SH": "CN_MAT",  # 圣泉集团 (酚醛树脂/化工)
    "600172.SH": "CN_MAT",  # 黄河旋风 (超硬材料)
    "300179.SZ": "CN_MAT",  # 四方达 (油气超硬材料)
    "600330.SH": "CN_MAT",  # 天通股份 (软磁材料/非光模块通信)
    # Lithium battery foil & energy storage mislabeled as CN_TECH / CN_IND -> CN_BATT (M4)
    "600110.SH": "CN_BATT",  # 诺德股份 (锂电铜箔)
    "301511.SZ": "CN_BATT",  # 德福科技 (锂电铜箔)
    "688411.SH": "CN_BATT",  # 海博思创 (储能系统)
    # Power grid / power engineering mislabeled as CN_IND -> CN_UTIL (M4)
    "600089.SH": "CN_UTIL",  # 特变电工
    "601669.SH": "CN_UTIL",  # 中国电建
    "601868.SH": "CN_UTIL",  # 中国能建
    # Auto / smart driving / CNC / defense mislabeled as CN_TECH or CN_CONS -> M3
    "002920.SZ": "CN_AUTO",  # 德赛西威 (智能驾驶域控)
    "002536.SZ": "CN_AUTO",  # 飞龙股份 (汽车热管理/水泵)
    "603270.SH": "CN_IND",  # 金帝股份 (轴承保持架)
    "688188.SH": "CN_ROBOT",  # 柏楚电子 (工业激光数控)
    "002297.SZ": "CN_DEFENSE",  # 博云新材 (飞机刹车副/军工材料)
    "300342.SZ": "CN_DEFENSE",  # 天银机电 (航天星敏感器/雷达)
    "300416.SZ": "CN_IND",  # 苏试试验 (军工/半导体环境试验)
    # Semiconductor equipment mislabeled as CN_IND -> CN_SEMI (M1)
    "300567.SZ": "CN_SEMI",  # 精测电子
    "688627.SH": "CN_SEMI",  # 精智达
    "688630.SH": "CN_SEMI",  # 芯碁微装
    "300260.SZ": "CN_SEMI",  # 新莱应材
    "688596.SH": "CN_SEMI",  # 正帆科技
    # Legacy construction / engineering SOEs & interior decoration mislabeled as CN_IND (M3) -> CN_INFRA (M8)
    "002081.SZ": "CN_INFRA",  # 金螳螂
    "000628.SZ": "CN_INFRA",  # 高新发展
    "600039.SH": "CN_INFRA",  # 四川路桥
    "600170.SH": "CN_INFRA",  # 上海建工
    "600820.SH": "CN_INFRA",  # 隧道股份
    "600970.SH": "CN_INFRA",  # 中材国际
    "601117.SH": "CN_INFRA",  # 中国化学
    "601186.SH": "CN_INFRA",  # 中国铁建
    "601390.SH": "CN_INFRA",  # 中国中铁
    "601611.SH": "CN_INFRA",  # 中国核建
    "601618.SH": "CN_INFRA",  # 中国中冶
    "601668.SH": "CN_INFRA",  # 中国建筑
    "601800.SH": "CN_INFRA",  # 中国交建
    "002131.SZ": "CN_MEDIA",  # 利欧股份 (数字营销占比高，绝非机器人高端装备)
    # Property-chain cement / waterproofing / gypsum / paint mislabeled as CN_MAT (M5) -> CN_REAL (M8)
    "000786.SZ": "CN_REAL",  # 北新建材
    "002271.SZ": "CN_REAL",  # 东方雨虹
    "600585.SH": "CN_REAL",  # 海螺水泥
    "600801.SH": "CN_REAL",  # 华新建材
    "603737.SH": "CN_REAL",  # 三棵树
    # Environmental / water / city gas mislabeled as CN_UTIL (M4) -> CN_ENV (M8) or CN_ENERGY (M5)
    "000598.SZ": "CN_ENV",  # 兴蓉环境
    "000967.SZ": "CN_ENV",  # 盈峰环境
    "002266.SZ": "CN_ENV",  # 浙富控股
    "300140.SZ": "CN_ENV",  # 节能环境
    "600008.SH": "CN_ENV",  # 首创环保
    "603568.SH": "CN_ENV",  # 伟明环保
    "601139.SH": "CN_ENV",  # 深圳燃气 (城市公用燃气，非新能源电力)
    "600803.SH": "CN_ENERGY",  # 新奥股份 (天然气能源)
    # HK sector ETFs mislabeled as generic CN_HK (M8) -> true sector cluster
    "513060.SH": "CN_PHARMA",  # 恒生医疗ETF
    "513120.SH": "CN_INNOV_PHARMA",  # 港股创新药ETF
    "513630.SH": "CN_DIV",  # 港股红利指数ETF
}

# ---------------------------------------------------------------------------
# Explicit Mainline Overrides (aligned with 19 US themes + 14 CN themes + clean fixes)
# ---------------------------------------------------------------------------
US_SYMBOL_MAINLINE_OVERRIDES: dict[str, str] = {
    # M1: AI算力与半导体硬件链（含晶圆/光模块/存储/端侧与机器人硬件）
    "NVDA": "M1", "AVGO": "M1", "TSM": "M1", "AMD": "M1", "MU": "M1", "ASML": "M1",
    "WDC": "M1", "STX": "M1", "SNDK": "M1",
    "MRVL": "M1", "ANET": "M1", "APH": "M1", "COHR": "M1", "LITE": "M1", "ARM": "M1",
    "CLS": "M1", "SMCI": "M1", "KLAC": "M1", "LRCX": "M1", "AMAT": "M1", "SNPS": "M1",
    "CDNS": "M1", "CRDO": "M1", "ALAB": "M1", "SMH": "M1", "SOXX": "M1",
    "AAPL": "M1", "TSLA": "M1",
    # M2: 云计算网安与企业软件链（含零信任网安、云平台与后量子安全；绝不含传统电信/影视娱乐）
    "CRWD": "M2", "PANW": "M2", "FTNT": "M2", "ZS": "M2", "NET": "M2", "S": "M2", "SNOW": "M2",
    "IONQ": "M2", "RGTI": "M2", "QBTS": "M2", "QUBT": "M2", "ARQQ": "M2", "QTUM": "M2",
    "NOW": "M2", "PLTR": "M2", "DDOG": "M2", "MDB": "M2", "APP": "M2", "CRM": "M2",
    "OKTA": "M2", "IOT": "M2", "DOCU": "M2", "HUBS": "M2", "TEAM": "M2", "WDAY": "M2",
    "ADBE": "M2", "INTU": "M2", "SHOP": "M2", "RBRK": "M2",
    "MSFT": "M2", "ORCL": "M2", "GOOGL": "M2", "META": "M2", "AMZN": "M2", "RDDT": "M2",
    "ADSK": "M2", "PTC": "M2", "TYL": "M2", "FICO": "M2", "TOST": "M2", "DUOL": "M2",
    "TWLO": "M2", "GEN": "M2", "AKAM": "M2", "FFIV": "M2", "GDDY": "M2", "VRSN": "M2",
    "ROP": "M2", "ACN": "M2", "CTSH": "M2", "IT": "M2", "IBM": "M2", "CDW": "M2",
    "ADP": "M2", "PAYX": "M2",
    "IGV": "M2", "CIBR": "M2", "HACK": "M2", "SKYY": "M2",
    # M3: 北美电力核电与算力基建链（含新云算力基础设施、光伏与液冷配电）
    "VST": "M3", "CEG": "M3", "GEV": "M3", "OKLO": "M3", "SMR": "M3", "CCJ": "M3",
    "NBIS": "M3", "CRWV": "M3", "IREN": "M3",
    "NRG": "M3", "TLN": "M3", "ETN": "M3", "VRT": "M3", "BE": "M3", "PWR": "M3",
    "EME": "M3", "FIX": "M3", "FSLR": "M3", "TAN": "M3", "MOD": "M3", "HUBB": "M3",
    "GNRC": "M3", "TT": "M3", "JCI": "M3",
    "URA": "M3", "NLR": "M3", "GRID": "M3", "PAVE": "M3",
    # M4: 航空防务与高端工业链（含商业航天）
    "LMT": "M4", "RTX": "M4", "NOC": "M4", "GD": "M4", "GE": "M4", "AXON": "M4",
    "RKLB": "M4", "ASTS": "M4", "KTOS": "M4", "ITA": "M4", "XAR": "M4",
    # M5: 能源大宗与抗通胀资源链（含黄金矿企、化工与战略矿产）
    "GLD": "M5", "GDX": "M5", "NEM": "M5", "FCX": "M5", "MP": "M5", "DD": "M5",
    "XLE": "M5", "XOP": "M5", "XOM": "M5", "CVX": "M5", "OXY": "M5",
    # M6: 创新医药与生命科学链
    "LLY": "M6", "MRNA": "M6", "XBI": "M6", "IBB": "M6",
    # M7: 金融信用与内需消费链（含住宅建筑、数字资产、民航出行与征信服务）
    "XLF": "M7", "KBE": "M7", "JPM": "M7", "BAC": "M7", "MS": "M7",
    "ITB": "M7", "XHB": "M7", "DHI": "M7", "LEN": "M7", "COIN": "M7", "MSTR": "M7",
    "UBER": "M7", "DAL": "M7", "UAL": "M7", "LUV": "M7", "JETS": "M7",
    "EFX": "M7", "BR": "M7", "VRSK": "M7",
    # M8: 防御红利与跨资产对冲链（含电信运营商、垃圾环保防御股与宽基）
    "T": "M8", "VZ": "M8", "TMUS": "M8", "CMCSA": "M8", "CHTR": "M8", "ECHO": "M8",
    "WM": "M8", "RSG": "M8", "ROL": "M8", "VLTO": "M8", "IWF": "M8",
    # M9: 传媒娱乐与互动内容链（影视、流媒体、音乐、新闻出版、广告、游戏、演艺）
    "DIS": "M9", "NFLX": "M9", "SPOT": "M9", "FOXA": "M9", "FOX": "M9",
    "NWSA": "M9", "NWS": "M9", "SKYD": "M9", "OMC": "M9", "IPG": "M9",
    "LYV": "M9", "TKO": "M9", "TTWO": "M9", "RBLX": "M9", "SE": "M9",
    "WBD": "M9", "PARA": "M9", "TRI": "M9", "XLC": "M9",
}

CN_SYMBOL_MAINLINE_OVERRIDES: dict[str, str] = {
    **{
        sym: CN_THEME_META[tname]["mainline"]
        for tname, syms in CN_ROTATION_THEMES.items()
        for sym in syms
    },
    # M1: 国产算力、半导体芯片与设备/EDA
    "601138.SH": "M1", "000977.SZ": "M1", "603019.SH": "M1", "688256.SH": "M1",
    "688041.SH": "M1", "688981.SH": "M1", "002371.SZ": "M1", "688012.SH": "M1",
    "000938.SZ": "M1", "000034.SZ": "M1", "001339.SZ": "M1", "002261.SZ": "M1",
    "301269.SZ": "M1", "301095.SZ": "M1",
    "300567.SZ": "M1", "688627.SH": "M1", "688630.SH": "M1", "300260.SZ": "M1", "688596.SH": "M1",
    # M2: 光模块通信与AI软件链（纯光通信 + AI/企业/网安/IDC软件）
    "300308.SZ": "M2", "300502.SZ": "M2", "300394.SZ": "M2", "002281.SZ": "M2",
    "159819.SZ": "M2", "002335.SZ": "M2",
    # M3: 机器人智驾与高端装备链
    "601689.SH": "M3", "002050.SZ": "M3", "601127.SH": "M3", "002594.SZ": "M3",
    "002920.SZ": "M3", "002536.SZ": "M3", "603270.SH": "M3", "688188.SH": "M3",
    "002297.SZ": "M3", "300342.SZ": "M3", "300416.SZ": "M3",
    # M4: 新能源储能与电力电网链
    "600110.SH": "M4", "301511.SZ": "M4", "688411.SH": "M4",
    "600089.SH": "M4", "601669.SH": "M4", "601868.SH": "M4",
    # M5: 资源有色与能源化工链
    "000657.SZ": "M5", "002080.SZ": "M5", "301526.SZ": "M5",
    "002585.SZ": "M5", "002886.SZ": "M5", "301591.SZ": "M5",
    "605488.SH": "M5", "605589.SH": "M5", "600172.SH": "M5", "300179.SZ": "M5",
    "600330.SH": "M5", "600803.SH": "M5",
    # M6: 创新药与医疗健康链
    "513060.SH": "M6", "513120.SH": "M6",
    # M7: 非银金融与高股息红利链（含三大电信运营商 + 港股红利）
    "600941.SH": "M7", "601728.SH": "M7", "600050.SH": "M7", "513630.SH": "M7",
    # M8: 内需消费与基建顺周期链（含建筑央企、装饰、水泥防水建材、环保水务燃气）
    "002081.SZ": "M8", "000628.SZ": "M8", "600039.SH": "M8", "600170.SH": "M8",
    "600820.SH": "M8", "600970.SH": "M8", "601117.SH": "M8", "601186.SH": "M8",
    "601390.SH": "M8", "601611.SH": "M8", "601618.SH": "M8", "601668.SH": "M8",
    "601800.SH": "M8", "000786.SZ": "M8", "002271.SZ": "M8", "600585.SH": "M8",
    "600801.SH": "M8", "603737.SH": "M8", "000598.SZ": "M8", "000967.SZ": "M8",
    "002266.SZ": "M8", "300140.SZ": "M8", "600008.SH": "M8", "603568.SH": "M8",
    "601139.SH": "M8",
    # M9: 文化传媒与游戏影视链
    "002027.SZ": "M9", "002131.SZ": "M9",
    "512980.SH": "M9", "159869.SZ": "M9", "516010.SH": "M9",
}

# ---------------------------------------------------------------------------
# Read-only Manifest Industry Metadata Index (zero mutation, zero data/raw touch)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _load_manifest_industry_index() -> dict[tuple[str, str], dict[str, str]]:
    """Index (market, SYMBOL) -> {name, sw_industry_code, gics_sector, gics_sub_industry}."""
    idx: dict[tuple[str, str], dict[str, str]] = {}
    q_root = _resolve_quant_root()
    factors_dir = q_root / "data" / "factors"
    if not factors_dir.is_dir():
        return idx

    manifest_files = [
        ("CN", factors_dir / "cn_wide_expansion" / "universe_manifest.json"),
        ("CN", factors_dir / "cn_extra_expansion" / "universe_manifest.json"),
        ("CN", factors_dir / "cn_wide_160" / "universe_manifest.json"),
        ("CN", factors_dir / "cn_tech_expansion" / "universe_manifest.json"),
        ("US", factors_dir / "us_wide_expansion" / "universe_manifest.json"),
        ("US", factors_dir / "us_extra_expansion" / "universe_manifest.json"),
    ]
    for mkt, path in manifest_files:
        if not path.exists():
            continue
        try:
            rows = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(rows, list):
            continue
        for r in rows:
            if not isinstance(r, dict):
                continue
            sym = str(r.get("symbol") or "").strip().upper()
            if not sym:
                continue
            cur = idx.setdefault((mkt, sym), {})
            if r.get("name") and not cur.get("name"):
                cur["name"] = str(r["name"]).strip()
            raw_corr = r.get("correlation_cluster") or r.get("cluster")
            if raw_corr and not cur.get("correlation_cluster"):
                cur["correlation_cluster"] = str(raw_corr).strip()
            if r.get("sw_industry_code") and not cur.get("sw_industry_code"):
                cur["sw_industry_code"] = str(r["sw_industry_code"]).strip()
            if r.get("gics_sector") and not cur.get("gics_sector"):
                cur["gics_sector"] = str(r["gics_sector"]).strip()
            if r.get("gics_sub_industry") and not cur.get("gics_sub_industry"):
                cur["gics_sub_industry"] = str(r["gics_sub_industry"]).strip()
    return idx


def lookup_symbol_industry_meta(market: str, symbol: str) -> dict[str, str]:
    return dict(_load_manifest_industry_index().get((market.upper(), symbol.upper()), {}))


# ---------------------------------------------------------------------------
# Forward-Looking Industry & Keyword Guardrails (prevents future drift)
# ---------------------------------------------------------------------------
_US_SOFTWARE_SUB_KW = (
    "application software",
    "systems software",
    "software - infrastructure",
    "software - application",
    "it consulting",
    "information technology services",
    "internet services & infrastructure",
    "cybersecurity",
    "cloud",
)
_US_MEDIA_SUB_KW = (
    "movies & entertainment",
    "entertainment",
    "broadcasting",
    "publishing",
    "advertising",
    "interactive home entertainment",
    "electronic gaming",
    "multimedia",
)
_US_TELECOM_SUB_KW = (
    "telecommunication",
    "telecom services",
    "cable & satellite",
    "wireless",
)
_US_DEFENSIVE_IND_SUB_KW = (
    "environmental & facilities",
    "waste management",
    "pest",
)
_US_CONSUMER_IND_SUB_KW = (
    "passenger airlines",
    "airlines",
    "passenger ground transportation",
)
_US_FIN_IND_SUB_KW = (
    "data processing & outsourced",
    "research & consulting services",
    "credit services",
    "financial data",
)
_US_POWER_SUB_KW = (
    "solar",
    "uranium",
    "nuclear",
    "independent power producers",
)

_CN_MEDIA_NAME_KW = (
    "传媒",
    "出版",
    "电影",
    "影视",
    "院线",
    "广电",
    "报业",
    "书店",
    "新华文轩",
    "阅文",
    "掌阅",
    "游戏",
    "互娱",
    "网游",
    "文化",
    "广告",
)
_CN_INFRA_ENV_NAME_KW = (
    "建筑",
    "建工",
    "路桥",
    "隧道",
    "铁建",
    "中铁",
    "交建",
    "中冶",
    "装饰",
    "园林",
    "水泥",
    "建材",
    "环保",
    "水务",
    "污水",
    "固废",
    "燃气",
)
_CN_SOFT_NAME_KW = (
    "软件",
    "网安",
    "奇安信",
    "深信服",
    "信创",
    "数据港",
    "云计算",
)

# Eastmoney f100 / Sina / SW industry label -> normalized CN_* cluster rules
_CN_INDUSTRY_LABEL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("CN_MEDIA", ("游戏", "文化传媒", "影视院线", "出版", "广告营销", "数字媒体", "教育", "广播电视", "传媒")),
    ("CN_SEMI", ("半导体", "集成电路", "芯片", "电子化学品")),
    ("CN_TECH", ("元件", "光学光电子", "消费电子", "电子元件", "其他电子", "计算机设备")),
    ("CN_COMM", ("通信设备", "光通信", "通信服务")),
    ("CN_TELECOM", ("电信运营",)),
    ("CN_SOFT", ("软件开发", "IT服务", "互联网服务", "计算机应用")),
    ("CN_ROBOT", ("自动化设备", "机器人")),
    ("CN_DEFENSE", ("航天航空", "航空装备", "航天装备", "军工电子", "地面兵装", "航海装备", "船舶制造")),
    ("CN_AUTO", ("汽车整车", "乘用车", "商用车", "汽车零部件", "摩托车", "汽车服务")),
    ("CN_IND", ("通用设备", "专用设备", "工程机械", "轨交设备", "电机", "仪器仪表", "金属制品")),
    ("CN_BATT", ("电池", "能源金属", "储能")),
    ("CN_SOLAR", ("光伏设备", "风电设备", "其他电源设备")),
    ("CN_UTIL", ("电网设备", "电力行业", "电力", "绿电")),
    ("CN_GOLD", ("贵金属", "黄金")),
    ("CN_RES", ("工业金属", "小金属", "有色金属", "钢铁行业", "钢铁", "采掘行业", "非金属材料")),
    ("CN_ENERGY", ("煤炭行业", "煤炭开采", "焦炭", "石油行业", "油气开采", "炼化及贸易", "油服工程")),
    ("CN_MAT", ("化学制品", "化学原料", "基础化工", "化纤行业", "化学纤维", "塑料", "橡胶", "农化制品", "化肥", "农药", "玻璃玻纤")),
    ("CN_INNOV_PHARMA", ("生物制品", "医疗研发外包")),
    ("CN_PHARMA", ("化学制药", "中药", "医疗器械", "医疗服务", "医药商业")),
    ("CN_BANK", ("银行",)),
    ("CN_BROKER", ("证券",)),
    ("CN_INS", ("保险",)),
    ("CN_FIN", ("多元金融",)),
    ("CN_ENV", ("环保行业", "环境治理", "环保设备", "燃气", "水务", "公用事业")),
    ("CN_INFRA", ("工程建设", "基础建设", "房屋建设", "专业工程", "工程咨询", "装修装饰")),
    ("CN_REAL", ("房地产开发", "房地产服务", "水泥建材", "装修建材")),
    ("CN_TRANS", ("交运物流", "物流行业", "航运港口", "航空机场", "铁路公路")),
    ("CN_CONS", ("酿酒行业", "白酒", "食品饮料", "家电行业", "白色家电", "小家电", "商业百货", "一般零售", "旅游酒店", "纺织服装", "服装家纺", "美容护理", "化妆品", "轻工制造", "造纸印刷", "家居用品", "农牧饲渔", "养殖业", "种植业", "饲料", "商贸零售")),
)

# Fallback company-name industry inference for L0 snapshot rows when upstream omits f100/sw_code
_CN_NAME_FALLBACK_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("CN_SEMI", ("半导体", "微电", "微纳", "芯原", "芯海", "芯朋", "芯导", "国芯", "龙芯", "华芯", "晶圆", "集成", "光罩", "封测")),
    ("CN_COMM", ("通信", "光迅", "光纤", "中际", "新易盛", "天孚", "烽火", "通宇", "盛路", "卫星", "星网")),
    ("CN_SOFT", ("软件", "信息", "数据", "网安", "网络", "互联", "云", "数码", "信创", "智能", "智联")),
    ("CN_TECH", ("光电", "电子", "电路", "光学", "激光", "传感", "显示", "精密", "科技")),
    ("CN_PHARMA", ("医药", "药业", "生物", "医疗", "制药", "健康", "诊断", "基因", "器械", "疫苗", "眼科", "口腔", "堂")),
    ("CN_DEFENSE", ("航天", "航空", "防务", "军工", "兵器", "船舶", "重船")),
    ("CN_AUTO", ("汽车", "汽配", "轮胎", "客车", "重汽", "车业", "车桥")),
    ("CN_ROBOT", ("机器人", "数控", "伺服", "减速")),
    ("CN_BATT", ("锂能", "锂业", "电池", "储能", "电源")),
    ("CN_SOLAR", ("光伏", "风电", "太阳能", "新能")),
    ("CN_UTIL", ("电力", "水电", "热电", "核电", "电投", "能源")),
    ("CN_ENERGY", ("煤业", "煤炭", "焦煤", "神华", "石油", "石化", "油服", "油气")),
    ("CN_GOLD", ("黄金", "金矿", "银业")),
    ("CN_RES", ("矿业", "有色", "铜业", "铝业", "钨业", "钼业", "钴业", "稀土", "钢铁", "特钢", "金属", "钛业", "锌业", "锡业", "镁业")),
    ("CN_MAT", ("化工", "化学", "新材", "材料", "塑业", "橡胶", "化纤", "玻纤", "玻璃", "氟", "硅", "钛白", "化肥", "农药", "树脂", "涂料")),
    ("CN_BANK", ("银行",)),
    ("CN_BROKER", ("证券", "期货")),
    ("CN_INS", ("保险", "人寿")),
    ("CN_FIN", ("金融", "创投", "信托", "租赁", "金控")),
    ("CN_IND", ("重工", "装备", "机械", "机电", "电气", "机床", "轴承", "液压", "工具", "仪器", "仪表", "泵业", "阀门", "电梯")),
    ("CN_REAL", ("地产", "置业", "物业", "城建", "园区")),
    ("CN_TRANS", ("港口", "航运", "海运", "高速", "机场", "铁路", "物流", "交运", "公交")),
    ("CN_CONS", ("酒", "食品", "乳业", "饮品", "味业", "餐饮", "百货", "零售", "商贸", "旅游", "酒店", "家电", "家居", "服饰", "纺织", "农牧", "种业", "牧业", "饲料", "粮油", "纸业", "包装")),
)

_SW_P2_TO_CN_CLUSTER: dict[str, str] = {
    "11": "CN_CONS",
    "21": "CN_ENERGY",
    "22": "CN_MAT",
    "23": "CN_RES",
    "24": "CN_RES",
    "27": "CN_TECH",
    "28": "CN_AUTO",
    "33": "CN_CONS",
    "34": "CN_CONS",
    "35": "CN_CONS",
    "36": "CN_CONS",
    "37": "CN_PHARMA",
    "41": "CN_UTIL",
    "42": "CN_CONS",
    "43": "CN_REAL",
    "45": "CN_CONS",
    "46": "CN_TRANS",
    "48": "CN_BANK",
    "49": "CN_FIN",
    "51": "CN_CONS",
    "61": "CN_REAL",
    "62": "CN_INFRA",
    "63": "CN_BATT",
    "64": "CN_IND",
    "65": "CN_DEFENSE",
    "71": "CN_SOFT",
    "72": "CN_MEDIA",
    "73": "CN_COMM",
    "74": "CN_ENERGY",
    "75": "CN_ENERGY",
    "76": "CN_ENV",
    "77": "CN_CONS",
}


@lru_cache(maxsize=1)
def _load_static_cn_universe_clusters() -> dict[str, tuple[str, str]]:
    """Load read-only static CN symbol -> (cluster, name) map from `advisor.data_loader` without touching raw CSVs."""
    out: dict[str, tuple[str, str]] = {}
    try:
        from advisor.data_loader import get_cn_universe_meta

        for sym, info in get_cn_universe_meta(include_delisted=False, include_watchlist=True, require_csv=False).items():
            cl = str((info or {}).get("cluster") or "").strip().upper()
            nm = str((info or {}).get("name") or "").strip()
            if cl and cl not in {"CN_OTHER", "UNKNOWN", "UNCLASSIFIED"}:
                out[str(sym).strip().upper()] = (cl, nm)
    except Exception:
        pass
    return out


_GENERIC_CORP_SUFFIX_CHARS = frozenset("股份集团控股有限公司实业发展投资AB*STNCDX- ")


def _names_conflict_static_entity(caller_name: str, static_name: str, sym_u: str) -> bool:
    """Detect when a synthetic test fixture reuses a real stock code with an unrelated placeholder name."""
    in_nm = (caller_name or "").strip()
    st_nm = (static_name or "").strip()
    if not in_nm or not st_nm or in_nm.upper() == sym_u or in_nm == st_nm:
        return False
    if in_nm in st_nm or st_nm in in_nm:
        return False
    c_core = "".join(ch for ch in in_nm if ch not in _GENERIC_CORP_SUFFIX_CHARS and not ch.isdigit())
    s_core = "".join(ch for ch in st_nm if ch not in _GENERIC_CORP_SUFFIX_CHARS and not ch.isdigit())
    if not c_core or not s_core:
        return False
    return len(set(c_core) & set(s_core)) == 0


def _infer_cn_cluster_from_industry_label(industry_label: str) -> str:
    lbl = str(industry_label or "").strip()
    if not lbl or lbl in {"-", "--", "UNKNOWN", "UNCLASSIFIED", "CN_OTHER"}:
        return ""
    up = lbl.upper()
    if up.startswith("CN_") and up != "CN_OTHER":
        return up
    for cl_code, kws in _CN_INDUSTRY_LABEL_RULES:
        if any(k in lbl for k in kws):
            return cl_code
    return ""


def _infer_us_cluster_from_industry(sector: str, industry: str, raw_cluster: str) -> str:
    sec_l = (sector or "").strip().lower()
    sub_l = (industry or "").strip().lower()
    if not sub_l and not sec_l:
        return raw_cluster

    if any(k in sub_l for k in _US_POWER_SUB_KW):
        return "US_INFRA"
    if "semiconductor" in sub_l:
        return "US_SEMI"
    if any(k in sub_l for k in _US_MEDIA_SUB_KW):
        return "US_MEDIA"
    if any(k in sub_l for k in _US_TELECOM_SUB_KW):
        return "US_TELECOM"
    if "interactive media" in sub_l:
        return "US_CLOUD"
    if any(k in sub_l for k in _US_SOFTWARE_SUB_KW):
        return "US_CYBER" if ("cyber" in sub_l or "security" in sub_l) else "US_CLOUD"
    if any(k in sub_l for k in _US_DEFENSIVE_IND_SUB_KW):
        return "US_STAPLE"
    if any(k in sub_l for k in _US_CONSUMER_IND_SUB_KW):
        return "US_CONS"
    if any(k in sub_l for k in _US_FIN_IND_SUB_KW):
        return "US_FIN"
    if "human resource" in sub_l:
        return "US_CLOUD"

    if raw_cluster in ("", "US_OTHER"):
        sec_map = {
            "technology": "US_TECH",
            "information technology": "US_TECH",
            "communication services": "US_MEDIA",
            "financial services": "US_FIN",
            "financials": "US_FIN",
            "energy": "US_ENERGY",
            "healthcare": "US_HEALTH",
            "health care": "US_HEALTH",
            "industrials": "US_IND",
            "consumer cyclical": "US_CONS",
            "consumer discretionary": "US_CONS",
            "consumer defensive": "US_STAPLE",
            "consumer staples": "US_STAPLE",
            "utilities": "US_UTIL",
            "basic materials": "US_MAT",
            "materials": "US_MAT",
            "real estate": "US_REIT",
        }
        return sec_map.get(sec_l, raw_cluster or "US_OTHER")
    return raw_cluster


def _infer_cn_cluster_from_sw_and_name(
    sw_code: str,
    name: str,
    raw_cluster: str,
    *,
    industry: str = "",
    sector: str = "",
) -> str:
    c = (sw_code or "").strip()
    p4 = c[:4]
    p2 = c[:2]

    if p2 == "72":
        return "CN_MEDIA"
    if p2 == "71":
        # Shenwan Computer (71): software/IT services belong in CN_SOFT (M2), unless explicit hardware override
        return "CN_SOFT"
    if p2 == "62":
        # Shenwan Building Decoration (62) -> traditional infrastructure (M8), not robotics/defense (M3)
        return "CN_INFRA"
    if p2 == "61":
        # Shenwan Building Materials (61) -> property-chain順周期 (M8), not gold/non-ferrous resources (M5)
        return "CN_REAL"
    if p2 == "76":
        # Shenwan Environmental Protection (76) -> CN_ENV (M8), not renewable power/storage (M4)
        return "CN_ENV"
    if p4 == "4103":
        # City gas utilities -> CN_ENV (M8), not renewable power/grid (M4)
        return "CN_ENV"

    is_unclassified = raw_cluster in ("", "CN_OTHER", "UNKNOWN", "UNCLASSIFIED")

    # Resolve remaining Shenwan industry codes when raw_cluster is missing / CN_OTHER
    if is_unclassified and c:
        if p4 == "2701":
            return "CN_SEMI"
        if p4 == "2405":
            return "CN_GOLD"
        if p4 in {"6301", "6303"}:
            return "CN_SOLAR"
        if p4 == "6305":
            return "CN_UTIL"
        if p4 == "4901":
            return "CN_BROKER"
        if p4 == "4902":
            return "CN_INS"
        if p2 in _SW_P2_TO_CN_CLUSTER:
            return _SW_P2_TO_CN_CLUSTER[p2]

    # Resolve Eastmoney f100 / Sina / sector text when unclassified
    if is_unclassified:
        by_ind = _infer_cn_cluster_from_industry_label(industry) or _infer_cn_cluster_from_industry_label(sector)
        if by_ind:
            return by_ind

    # Forward-looking name-based safety net for out-of-universe CN queries lacking sw_code
    nm = (name or "").strip()
    if nm and not c:
        if any(k in nm for k in _CN_MEDIA_NAME_KW) and raw_cluster in ("", "CN_OTHER", "CN_COMM", "CN_TECH", "CN_MEDIA", "UNKNOWN", "UNCLASSIFIED"):
            return "CN_MEDIA"
        if any(k in nm for k in _CN_INFRA_ENV_NAME_KW) and raw_cluster in ("", "CN_OTHER", "CN_IND", "CN_UTIL", "CN_MAT", "UNKNOWN", "UNCLASSIFIED"):
            return "CN_ENV" if any(x in nm for x in ("环保", "水务", "污水", "固废", "燃气")) else "CN_INFRA"
        if any(k in nm for k in _CN_SOFT_NAME_KW) and raw_cluster in ("", "CN_OTHER", "CN_TECH", "UNKNOWN", "UNCLASSIFIED"):
            return "CN_SOFT"
        if is_unclassified:
            for cl_code, kws in _CN_NAME_FALLBACK_RULES:
                if any(k in nm for k in kws):
                    return cl_code

    return (raw_cluster if not is_unclassified else "") or "CN_OTHER"


def normalize_symbol_cluster(
    market: str,
    symbol: str,
    raw_cluster: str = "",
    *,
    name: str = "",
    sector: str = "",
    industry: str = "",
    sw_industry_code: str = "",
) -> str:
    """Return the clean, normalized correlation cluster for any US/CN symbol."""
    mkt = market.upper()
    sym_u = symbol.upper()
    meta = lookup_symbol_industry_meta(mkt, sym_u)
    static_cl, static_nm = _load_static_cn_universe_clusters().get(sym_u, ("", "")) if mkt == "CN" else ("", "")
    known_nm = str(meta.get("name") or static_nm or "").strip()
    name_conflict = _names_conflict_static_entity(name, known_nm, sym_u)

    cl_overrides = US_SYMBOL_CLUSTER_OVERRIDES if mkt == "US" else CN_SYMBOL_CLUSTER_OVERRIDES
    if not name_conflict and sym_u in cl_overrides:
        return cl_overrides[sym_u]

    eff_name = name or ("" if name_conflict else known_nm)
    eff_raw = (raw_cluster or "").strip()
    if not name_conflict and eff_raw.upper() in {"", "CN_OTHER", "US_OTHER", "UNKNOWN", "UNCLASSIFIED", "NONE"}:
        manifest_cl = meta.get("correlation_cluster", "").strip()
        if manifest_cl and manifest_cl.upper() not in {"CN_OTHER", "US_OTHER", "UNKNOWN", "UNCLASSIFIED"}:
            eff_raw = manifest_cl
        elif mkt == "CN" and static_cl:
            eff_raw = static_cl

    if mkt == "US":
        eff_sec = sector or ("" if name_conflict else meta.get("gics_sector", ""))
        eff_sub = industry or ("" if name_conflict else meta.get("gics_sub_industry", ""))
        return _infer_us_cluster_from_industry(eff_sec, eff_sub, eff_raw or "US_OTHER")

    eff_sw = sw_industry_code or ("" if name_conflict else meta.get("sw_industry_code", ""))
    return _infer_cn_cluster_from_sw_and_name(
        eff_sw,
        eff_name,
        eff_raw or "CN_OTHER",
        industry=industry,
        sector=sector,
    )


def resolve_symbol_mainline(
    market: str,
    symbol: str,
    cluster: str = "",
    *,
    name: str = "",
    sector: str = "",
    industry: str = "",
    sw_industry_code: str = "",
) -> tuple[str, str]:
    """Resolve authoritative (mainline_id, 'M# title') with strict anti-misclassification guards.

    Resolution priority:
    1. Explicit symbol mainline overrides (authoritative thematic & audited corrections)
    2. Exact proxy ETF ownership (prevents proxy ETFs like 159819.SZ from being hijacked by broad clusters)
    3. Normalized cluster (incorporating Shenwan / GICS sub-industry & out-of-universe keyword guardrails)
    4. Market defensive/cyclical fallback (M8)
    """
    mkt = market.upper()
    sym_u = symbol.upper()
    overrides = US_SYMBOL_MAINLINE_OVERRIDES if mkt == "US" else CN_SYMBOL_MAINLINE_OVERRIDES
    specs = MAINLINE_SPECS.get(mkt, MAINLINE_SPECS["US"])
    by_id = {s["id"]: s for s in specs}

    # 1. Explicit curated overrides
    if sym_u in overrides and overrides[sym_u] in by_id:
        spec = by_id[overrides[sym_u]]
        return spec["id"], f"{spec['id']} {spec['title']}"

    # 2. Exact proxy ETF ownership BEFORE broad cluster scan
    for spec in specs:
        if sym_u in spec["proxy_etfs"]:
            return spec["id"], f"{spec['id']} {spec['title']}"

    # 3. Normalized cluster (incorporates SW / GICS sub-industry & name safety net)
    norm_cluster = normalize_symbol_cluster(
        mkt,
        sym_u,
        cluster,
        name=name,
        sector=sector,
        industry=industry,
        sw_industry_code=sw_industry_code,
    )
    for spec in specs:
        if norm_cluster in spec["clusters"]:
            return spec["id"], f"{spec['id']} {spec['title']}"

    # 4. Safe fallback to M8 (broad cyclical/defensive — never falsely claim M1/M2/M9 niche theme)
    fallback = by_id.get("M8", specs[-1])
    return fallback["id"], f"{fallback['id']} {fallback['title']}"


# ---------------------------------------------------------------------------
# Pure Hard-Tech Board Filter (blocks legacy media/telecom/infra/waste/mining)
# ---------------------------------------------------------------------------
_HARD_TECH_CLUSTERS_CLEAN: dict[str, set[str]] = {
    "US": {"US_SEMI", "US_TECH", "US_CLOUD", "US_CYBER", "US_ROBOT", "US_NUCLEAR", "US_DEFENSE"},
    "CN": {"CN_SEMI", "CN_CHIP_EQ", "CN_TECH", "CN_AI", "CN_SOFT", "CN_COMM", "CN_ROBOT"},
}

_HARD_TECH_EXTRA_SYMBOLS: set[str] = {
    # AI datacenter power / cooling / nuclear / smart EV / robotics
    "BE", "VRT", "GEV", "VST", "CEG", "ETN", "MOD", "NBIS", "CRWV", "IREN",
    "601689.SH", "601127.SH", "002920.SZ", "688188.SH", "002050.SZ",
}

_NON_HARD_TECH_SYMBOLS: set[str] = {
    # Legacy telecom, ad media, publishing, entertainment, IT outsourcing/distributors, waste, solar
    "600941.SH", "601728.SH", "600050.SH", "002027.SZ", "002131.SZ", "600330.SH",
    "T", "VZ", "TMUS", "CMCSA", "CHTR", "ECHO",
    "DIS", "NFLX", "SPOT", "FOXA", "FOX", "NWSA", "NWS", "SKYD",
    "OMC", "IPG", "LYV", "TKO", "TTWO", "RBLX", "WBD", "PARA", "PSKY", "MTCH", "TRI",
    "FSLR", "DUOL", "TOST", "CDW", "ACN", "CTSH", "IT", "ADP", "PAYX", "GDDY",
    "WM", "RSG", "ROL", "VLTO", "UBER", "DAL", "UAL", "LUV",
}

_NON_HARD_TECH_MAINLINES: set[str] = {"M5", "M6", "M7", "M8", "M9"}


def is_pure_hard_tech_equity(market: str, item: dict[str, Any]) -> bool:
    """Strict Hard-Tech equity gate aligned with normalized clusters & M1-M9 mainlines."""
    if str(item.get("asset_class") or "").lower() != "equity":
        return False
    mkt = market.upper()
    sym_u = str(item.get("symbol") or "").upper()
    if sym_u in _NON_HARD_TECH_SYMBOLS:
        return False
    if sym_u in _HARD_TECH_EXTRA_SYMBOLS:
        return True

    raw_cl = str(item.get("cluster") or "")
    nm = str(item.get("name") or "")
    norm_cl = normalize_symbol_cluster(mkt, sym_u, raw_cl, name=nm)
    ml_id, _ = resolve_symbol_mainline(mkt, sym_u, norm_cl, name=nm)
    if ml_id in _NON_HARD_TECH_MAINLINES:
        return False
    return norm_cl in _HARD_TECH_CLUSTERS_CLEAN.get(mkt, set())
