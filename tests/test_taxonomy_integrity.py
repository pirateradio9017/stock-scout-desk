"""Comprehensive taxonomy & anti-misclassification integrity regression suite.

Guards against cross-bucket drift across:
1. Full real CN (1,025+) & US (663+) universes
2. Proxy ETF mainline ownership (no broad-cluster hijack like 159819.SZ -> M1)
3. Hard-Tech board purity (`is_pure_hard_tech_equity`)
4. Eastmoney real-time CN board keyword rules (`classify_cn_board_mainline`)
5. Out-of-universe dynamic ticker queries (future additions via GICS/SW/name safety nets)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

APP_ROOT = Path(__file__).resolve().parents[1]
QUANT_ROOT = (
    APP_ROOT / "quant-research-desk"
    if (APP_ROOT / "quant-research-desk" / "advisor").is_dir()
    else APP_ROOT.parent / "quant-research-desk"
)
for p in (APP_ROOT, QUANT_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from advisor.data_loader import get_cn_universe_meta, get_us_universe_meta
from backend.conviction_engine import MAINLINE_SPECS, resolve_symbol_mainline
from backend.eastmoney_cn import classify_cn_board_mainline
from backend.taxonomy import (
    is_pure_hard_tech_equity,
    lookup_symbol_industry_meta,
    normalize_symbol_cluster,
)


def test_cn_media_publishing_and_legacy_telecom_never_enter_m1_or_m2() -> None:
    """Original bug repro (601098.SH 中南传媒 -> M2 光模块通信与AI软件链) + all CN media/publishing/telecom peers."""
    must_be_m9_media = [
        ("601098.SH", "中南传媒", "CN_MEDIA"),
        ("601019.SH", "山东出版", "CN_MEDIA"),
        ("601928.SH", "凤凰传媒", "CN_MEDIA"),
        ("002027.SZ", "分众传媒", "CN_COMM"),  # formerly mislabeled CN_COMM in manifest
        ("600977.SH", "中国电影", "CN_MEDIA"),
        ("300251.SZ", "光线传媒", "CN_MEDIA"),
        ("300413.SZ", "芒果超媒", "CN_MEDIA"),
        ("002517.SZ", "恺英网络", "CN_MEDIA"),
        ("300418.SZ", "昆仑万维", "CN_MEDIA"),
        ("512980.SH", "传媒ETF", "CN_MEDIA"),
        ("159869.SZ", "游戏ETF", "CN_MEDIA"),
    ]
    for sym, name, raw_cl in must_be_m9_media:
        ml_id, ml_title = resolve_symbol_mainline("CN", sym, raw_cl, name=name)
        assert ml_id == "M9", f"{sym}({name}) drifted to {ml_title}"
        assert "光模块" not in ml_title and "半导体" not in ml_title
        assert is_pure_hard_tech_equity("CN", {"symbol": sym, "name": name, "asset_class": "equity", "cluster": raw_cl}) is False

    # Big-3 telecom carriers must all stay in M7 dividend/high-yield, never M2 optical/AI software
    for sym, name in [("600941.SH", "中国移动"), ("601728.SH", "中国电信"), ("600050.SH", "中国联通")]:
        ml_id, ml_title = resolve_symbol_mainline("CN", sym, "CN_COMM", name=name)
        assert ml_id == "M7", f"{sym}({name}) drifted to {ml_title}"
        assert is_pure_hard_tech_equity("CN", {"symbol": sym, "name": name, "asset_class": "equity", "cluster": "CN_COMM"}) is False


def test_cn_cross_bucket_misclassifications_are_fixed() -> None:
    """Verify audited CN cross-bucket fixes across M1-M9."""
    expected = [
        # M1 -> M2 (pure software / IDC / AI ETF)
        ("159819.SZ", "人工智能ETF", "CN_TECH", "M2"),
        ("600588.SH", "用友网络", "CN_TECH", "M2"),
        ("600536.SH", "中国软件", "CN_TECH", "M2"),
        ("300454.SZ", "深信服", "CN_TECH", "M2"),
        ("688561.SH", "奇安信", "CN_TECH", "M2"),
        ("300442.SZ", "润泽科技", "CN_TECH", "M2"),
        ("688692.SH", "达梦数据", "CN_TECH", "M2"),
        # M1 -> M5/M4/M3 (mining / materials / battery foil / smart-driving mislabeled CN_TECH)
        ("000657.SZ", "中钨高新", "CN_TECH", "M5"),
        ("002080.SZ", "中材科技", "CN_TECH", "M5"),
        ("600110.SH", "诺德股份", "CN_TECH", "M4"),
        ("002920.SZ", "德赛西威", "CN_TECH", "M3"),
        ("002536.SZ", "飞龙股份", "CN_TECH", "M3"),
        ("688188.SH", "柏楚电子", "CN_TECH", "M3"),
        # M3 -> M1 (true semi equipment)
        ("300567.SZ", "精测电子", "CN_IND", "M1"),
        ("688630.SH", "芯碁微装", "CN_IND", "M1"),
        # M3 -> M8 (legacy construction SOEs & interior decoration)
        ("601668.SH", "中国建筑", "CN_IND", "M8"),
        ("601390.SH", "中国中铁", "CN_IND", "M8"),
        ("002081.SZ", "金螳螂", "CN_IND", "M8"),
        # M3 -> M4 (power grid / energy storage)
        ("600089.SH", "特变电工", "CN_IND", "M4"),
        ("688411.SH", "海博思创", "CN_IND", "M4"),
        # M4 -> M8 (environmental / water / city gas)
        ("600008.SH", "首创环保", "CN_UTIL", "M8"),
        ("000598.SZ", "兴蓉环境", "CN_UTIL", "M8"),
        ("601139.SH", "深圳燃气", "CN_UTIL", "M8"),
        # M5 -> M8 (property-chain cement & waterproofing)
        ("600585.SH", "海螺水泥", "CN_MAT", "M8"),
        ("000786.SZ", "北新建材", "CN_MAT", "M8"),
        ("002271.SZ", "东方雨虹", "CN_MAT", "M8"),
        # M8 -> M6/M7 (HK sector ETFs)
        ("513060.SH", "恒生医疗ETF", "CN_HK", "M6"),
        ("513120.SH", "港股创新药ETF", "CN_HK", "M6"),
        ("513630.SH", "港股红利指数ETF", "CN_HK", "M7"),
        # True M1 semi/compute servers & EDA stay in M1
        ("688256.SH", "寒武纪", "CN_SEMI", "M1"),
        ("000977.SZ", "浪潮信息", "CN_TECH", "M1"),
        ("301269.SZ", "华大九天", "CN_TECH", "M1"),
        # True M2 optical transceivers stay in M2
        ("300308.SZ", "中际旭创", "CN_COMM", "M2"),
        ("300502.SZ", "新易盛", "CN_COMM", "M2"),
        ("300394.SZ", "天孚通信", "CN_COMM", "M2"),
    ]
    for sym, name, raw_cl, exp_ml in expected:
        ml_id, ml_title = resolve_symbol_mainline("CN", sym, raw_cl, name=name)
        assert ml_id == exp_ml, f"CN {sym}({name}): expected {exp_ml}, got {ml_title}"


def test_us_cross_bucket_misclassifications_are_fixed() -> None:
    """Verify audited US cross-bucket fixes across M1-M9."""
    expected = [
        # Legacy media/entertainment out of M2 -> M9
        ("DIS", "Walt Disney Co", "US_COMM", "M9"),
        ("FOXA", "Fox Corporation (Class A)", "US_COMM", "M9"),
        ("NWSA", "News Corp (Class A)", "US_COMM", "M9"),
        ("OMC", "Omnicom Group", "US_COMM", "M9"),
        ("LYV", "Live Nation Entertainment", "US_COMM", "M9"),
        ("TKO", "TKO Group Holdings", "US_COMM", "M9"),
        ("NFLX", "Netflix Inc", "US_COMM", "M9"),
        ("TTWO", "Take-Two Interactive", "US_COMM", "M9"),
        ("XLC", "Communication Services Select Sector SPDR", "US_COMM", "M9"),
        # Legacy telecom carriers out of M2 -> M8
        ("T", "AT&T Inc", "US_COMM", "M8"),
        ("VZ", "Verizon Communications", "US_COMM", "M8"),
        ("TMUS", "T-Mobile US", "US_COMM", "M8"),
        ("CMCSA", "Comcast Corp", "US_COMM", "M8"),
        ("CHTR", "Charter Communications", "US_COMM", "M8"),
        # Solar & pure SaaS out of M1 semi hardware -> M3 / M2
        ("FSLR", "First Solar", "US_SEMI", "M3"),
        ("DUOL", "Duolingo Inc", "US_TECH", "M2"),
        ("TOST", "Toast Inc", "US_TECH", "M2"),
        ("FICO", "Fair Isaac", "US_TECH", "M2"),
        ("ADSK", "Autodesk", "US_TECH", "M2"),
        ("GEN", "Gen Digital", "US_TECH", "M2"),
        ("ACN", "Accenture plc", "US_TECH", "M2"),
        # Waste / pest control / airlines / ride-hailing / credit bureaus / chemicals out of M4 defense & industrial
        ("WM", "Waste Management", "US_IND", "M8"),
        ("RSG", "Republic Services", "US_IND", "M8"),
        ("ROL", "Rollins, Inc.", "US_IND", "M8"),
        ("UBER", "Uber", "US_IND", "M7"),
        ("DAL", "Delta Air Lines", "US_IND", "M7"),
        ("EFX", "Equifax", "US_IND", "M7"),
        ("DD", "DuPont", "US_IND", "M5"),
        # True AI hardware / cloud / power / defense leaders stay exact
        ("NVDA", "NVIDIA Corp", "US_SEMI", "M1"),
        ("COHR", "Coherent Corp.", "US_TECH", "M1"),
        ("CRWD", "CrowdStrike", "US_TECH", "M2"),
        ("GOOGL", "Alphabet Inc", "US_COMM", "M2"),
        ("VST", "Vistra Corp.", "US_UTIL", "M3"),
        ("LMT", "Lockheed Martin", "US_IND", "M4"),
    ]
    for sym, name, raw_cl, exp_ml in expected:
        ml_id, ml_title = resolve_symbol_mainline("US", sym, raw_cl, name=name)
        assert ml_id == exp_ml, f"US {sym}({name}): expected {exp_ml}, got {ml_title}"


def test_all_proxy_etfs_resolve_to_their_own_mainline() -> None:
    """No mainline proxy ETF may ever be hijacked by an earlier mainline's broad cluster."""
    for mkt, specs in MAINLINE_SPECS.items():
        for spec in specs:
            for etf in spec["proxy_etfs"]:
                ml_id, ml_title = resolve_symbol_mainline(mkt, etf, "CN_TECH" if mkt == "CN" else "US_TECH")
                assert ml_id == spec["id"], f"{mkt} proxy ETF {etf} hijacked by {ml_title} (expected {spec['id']})"


def test_eastmoney_board_classification_guards() -> None:
    """Eastmoney real-time boards must route media/publishing/gaming to M9 and never hijack M2/M3/M4."""
    assert classify_cn_board_mainline("文化传媒") == "M9"
    assert classify_cn_board_mainline("出版") == "M9"
    assert classify_cn_board_mainline("影视院线") == "M9"
    assert classify_cn_board_mainline("游戏") == "M9"
    assert classify_cn_board_mainline("广告营销") == "M9"
    assert classify_cn_board_mainline("光模块") == "M2"
    assert classify_cn_board_mainline("CPO概念") == "M2"
    assert classify_cn_board_mainline("软件开发") == "M2"
    assert classify_cn_board_mainline("建筑装饰") == "M8"
    assert classify_cn_board_mainline("环保行业") == "M8"
    assert classify_cn_board_mainline("航空机场") == "M8"
    assert classify_cn_board_mainline("航空航天") == "M3"
    assert classify_cn_board_mainline("基础化工") == "M5"
    assert classify_cn_board_mainline("电信运营") == "M7"


def test_out_of_universe_dynamic_tickers_cannot_drift_into_wrong_mainlines() -> None:
    """Future universe additions & on-demand dynamic searches must auto-route cleanly."""
    # Fictional CN publishing stock queried dynamically without manifest entry
    ml_id, _ = resolve_symbol_mainline("CN", "609999.SH", "CN_OTHER", name="中原出版传媒")
    assert ml_id == "M9"
    ml_id_sw, _ = resolve_symbol_mainline("CN", "609998.SH", "CN_COMM", name="某新股", sw_industry_code="720901")
    assert ml_id_sw == "M9"
    ml_id_build, _ = resolve_symbol_mainline("CN", "609997.SH", "CN_IND", name="华东建工", sw_industry_code="620101")
    assert ml_id_build == "M8"
    ml_id_env, _ = resolve_symbol_mainline("CN", "609996.SH", "CN_UTIL", name="绿城水务环保", sw_industry_code="760101")
    assert ml_id_env == "M8"

    # Fictional US stocks queried dynamically via Yahoo profile (sector + industry)
    ml_us_ent, _ = resolve_symbol_mainline(
        "US", "FAKEENT", "US_OTHER", sector="Communication Services", industry="Entertainment"
    )
    assert ml_us_ent == "M9"
    ml_us_tel, _ = resolve_symbol_mainline(
        "US", "FAKETEL", "US_OTHER", sector="Communication Services", industry="Telecom Services"
    )
    assert ml_us_tel == "M8"
    ml_us_saas, _ = resolve_symbol_mainline(
        "US", "FAKESAAS", "US_TECH", sector="Technology", industry="Software - Application"
    )
    assert ml_us_saas == "M2"
    ml_us_waste, _ = resolve_symbol_mainline(
        "US", "FAKEWASTE", "US_IND", sector="Industrials", industry="Waste Management"
    )
    assert ml_us_waste == "M8"


def test_full_real_universe_zero_known_taxonomy_violations() -> None:
    """Full-universe sweep over real CN & US manifests enforcing zero Shenwan/GICS taxonomy drift."""
    cn_meta = get_cn_universe_meta(include_watchlist=True, require_csv=False)
    assert len(cn_meta) >= 1000, f'Expected >=1000 CN manifest symbols, got {len(cn_meta)}'
    for sym, info in cn_meta.items():
        name = str(info.get("name") or "")
        raw_cl = str(info.get("cluster") or "")
        norm_cl = normalize_symbol_cluster("CN", sym, raw_cl, name=name)
        ml_id, ml_title = resolve_symbol_mainline("CN", sym, norm_cl, name=name)
        sw = lookup_symbol_industry_meta("CN", sym).get("sw_industry_code", "")

        if sw.startswith("72"):
            assert ml_id == "M9", f"SW72 media {sym}({name}) leaked into {ml_title}"
            assert not is_pure_hard_tech_equity("CN", {**info, "symbol": sym, "cluster": norm_cl})
        if sw.startswith("62") and sym not in {"601669.SH", "601868.SH"}:
            assert ml_id == "M8", f"SW62 construction {sym}({name}) leaked into {ml_title}"
        if sw.startswith("76"):
            assert ml_id == "M8", f"SW76 environmental {sym}({name}) leaked into {ml_title}"
        if sw.startswith("61") and sym != "601112.SH":
            assert ml_id == "M8", f"SW61 building materials {sym}({name}) leaked into {ml_title}"

    us_meta = get_us_universe_meta(include_watchlist=True, require_csv=False)
    assert len(us_meta) >= 600, f'Expected >=600 US manifest symbols, got {len(us_meta)}'
    for sym, info in us_meta.items():
        name = str(info.get("name") or "")
        raw_cl = str(info.get("cluster") or "")
        norm_cl = normalize_symbol_cluster("US", sym, raw_cl, name=name)
        ml_id, ml_title = resolve_symbol_mainline("US", sym, norm_cl, name=name)
        sub = lookup_symbol_industry_meta("US", sym).get("gics_sub_industry", "").lower()

        if any(k in sub for k in ("movies & entertainment", "broadcasting", "publishing", "interactive home entertainment")):
            assert ml_id == "M9", f"US media {sym}({name}) leaked into {ml_title}"
            assert not is_pure_hard_tech_equity("US", {**info, "symbol": sym, "cluster": norm_cl})
        if any(k in sub for k in ("cable & satellite", "wireless telecommunication")):
            assert ml_id in {"M8", "M4"}, f"US telecom {sym}({name}) leaked into {ml_title}"
        if "environmental & facilities" in sub:
            assert ml_id == "M8", f"US waste/env {sym}({name}) leaked into {ml_title}"
        if "passenger airlines" in sub:
            assert ml_id == "M7", f"US airline {sym}({name}) leaked into {ml_title}"
