"""Comprehensive tests for CN National Team capital-flow & cross-validation engine."""
from __future__ import annotations

import json
import threading
import urllib.request
from datetime import date, timedelta

import pytest

from backend import cn_national_team as nt
from backend import server as scout_server


def _make_synthetic_ledger(
    daily_flows_per_etf: list[float],
    bench_rets: list[float],
    citic_chgs: list[int],
    *,
    small_mult: float = 1.0,
    large_mult: float = 1.0,
    im_override_1d: int | None = None,
    if_override_1d: int | None = None,
) -> dict:
    """Build a deterministic N+1 day ledger across all 16 monitored ETFs."""
    n = len(daily_flows_per_etf)
    start = date(2026, 10, 1)
    dates: list[str] = []
    cur = start
    while len(dates) < n + 1:
        if cur.weekday() < 5:
            dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    etf_shares: dict[str, dict[str, float]] = {}
    etf_nav: dict[str, dict[str, float]] = {}
    bench_ret_pct: dict[str, float] = {}
    cffex_citic: dict[str, dict] = {}

    base_sh = {e["code"]: 100e8 for e in nt.NATIONAL_TEAM_ETFS}  # 100亿份 each, NAV=2.0 -> 200亿 each
    etf_shares[dates[0]] = dict(base_sh)
    etf_nav[dates[0]] = {e["code"]: 2.0 for e in nt.NATIONAL_TEAM_ETFS}

    running = dict(base_sh)
    net_short = 80000
    for idx in range(n):
        dt = dates[idx + 1]
        nav = 2.0
        etf_nav[dt] = {e["code"]: nav for e in nt.NATIONAL_TEAM_ETFS}
        bench_ret_pct[dt] = bench_rets[idx]
        day_sh = {}
        for e in nt.NATIONAL_TEAM_ETFS:
            mult = large_mult if e["bucket"] == "LARGE" else (small_mult if e["bucket"] == "SMALL_GROWTH" else 1.0)
            flow_yi = daily_flows_per_etf[idx] * mult
            # flow_yi = delta_shares * nav / 1e8 -> delta_shares = flow_yi * 1e8 / nav
            running[e["code"]] = max(1e8, running[e["code"]] + (flow_yi * 1e8 / nav))
            day_sh[e["code"]] = round(running[e["code"]], 2)
        etf_shares[dt] = day_sh

        chg = citic_chgs[idx]
        net_short += chg
        per_p = chg // 4
        if_c = if_override_1d if (idx == n - 1 and if_override_1d is not None) else per_p
        im_c = im_override_1d if (idx == n - 1 and im_override_1d is not None) else (chg - 3 * per_p)
        cffex_citic[dt] = {
            "date": dt,
            "net_short": net_short,
            "net_short_chg": chg,
            "by_product": {
                "IF": {"buy": 20000, "buy_chg": 0, "sell": 40000, "sell_chg": if_c, "net_short": 20000, "net_short_chg": if_c},
                "IH": {"buy": 10000, "buy_chg": 0, "sell": 18000, "sell_chg": per_p, "net_short": 8000, "net_short_chg": per_p},
                "IC": {"buy": 25000, "buy_chg": 0, "sell": 45000, "sell_chg": per_p, "net_short": 20000, "net_short_chg": per_p},
                "IM": {"buy": 30000, "buy_chg": 0, "sell": 62000, "sell_chg": im_c, "net_short": 32000, "net_short_chg": im_c},
            },
        }

    return {
        "schema_version": 1,
        "updated_at": "2026-12-04 22:00:00 UTC+8",
        "etf_shares": etf_shares,
        "etf_nav": etf_nav,
        "bench_ret_pct": bench_ret_pct,
        "cffex_citic": cffex_citic,
    }


def test_parse_cffex_member_csv_exact_contract_aggregation() -> None:
    sample_csv = """交易日,合约,排名,成交量排名,,,持买单量排名,,,持卖单量排名,,
20261204,IF2612,1,中信期货(代客),34921,13535,国泰君安(代客),23580,2013,中信期货(代客),29172,2242
20261204,IF2612,2,国泰君安(代客),25389,9144,中信期货(代客),22687,4081,国泰君安(代客),18775,2416
20261204,IF2701,1,中信期货(代客),3545,1776,中信期货(代客),3535,1273,中信期货(代客),1935,866
20261204,IF2701,2,中信建投(代客),1000,100,中信建投(代客),1000,100,中信建投(代客),1000,100
"""
    parsed = nt.parse_cffex_member_csv(sample_csv, "IF")
    assert parsed is not None
    # buy: 22687 + 3535 = 26222 (chg: 4081 + 1273 = 5354)
    # sell: 29172 + 1935 = 31107 (chg: 2242 + 866 = 3108)
    assert parsed["buy"] == 26222
    assert parsed["sell"] == 31107
    assert parsed["net_short"] == 31107 - 26222
    assert parsed["net_short_chg"] == 3108 - 5354  # -2246
    # Ensure 中信建投 was NOT mixed into 中信期货
    assert parsed["buy_chg"] == 5354


def test_parse_cyrjg_html_institutional_anchor() -> None:
    html = (
        'var apidata={ content:"<table class=\'w782 comm cyrjg\'><thead><tr><th>公告日期</th></tr></thead>'
        '<tbody><tr><td>2026-06-30</td><td class=\'tor\'>61.65%</td><td class=\'tor\'>32.95%</td>'
        '<td class=\'tor\'>5.40%</td><td class=\'tor\'>189.15</td></tr>'
        '<tr><td>2025-12-31</td><td class=\'tor\'>90.27%</td><td class=\'tor\'>8.98%</td>'
        '<td class=\'tor\'>0.75%</td><td class=\'tor\'>888.30</td></tr></tbody></table>"};'
    )
    rows = nt.parse_cyrjg_html(html)
    assert len(rows) == 2
    assert rows[0]["report_date"] == "2026-06-30"
    assert rows[0]["inst_ratio_pct"] == pytest.approx(61.65)
    assert rows[0]["total_shares_yi"] == pytest.approx(189.15)
    assert rows[1]["inst_ratio_pct"] == pytest.approx(90.27)


def test_counter_trend_support_and_futures_resonance() -> None:
    # 20 trading days: on down days (-1%), +3亿 per ETF (+48亿/day); on up days (+1%), +0.5亿 per ETF (+8亿/day)
    flows = [3.0 if i % 2 == 0 else 0.5 for i in range(20)]
    rets = [-1.0 if i % 2 == 0 else 1.0 for i in range(20)]
    citic = [-400] * 20  # sustained de-hedging (-2000 over 5D)
    ledger = _make_synthetic_ledger(flows, rets, citic)
    periodic = {
        e["code"]: {"report_date": "2026-06-30", "inst_ratio_pct": 70.0, "prev_inst_ratio_pct": 85.0, "report_shares_yi": 50.0}
        for e in nt.NATIONAL_TEAM_ETFS
    }

    res = nt.compute_national_team_deduction(ledger, periodic)
    assert res["available"] is True
    assert res["market_env"]["regime_code"] == "COUNTER_TREND_SUPPORT"
    assert res["market_env"]["down_days_avg_flow_yi"] == pytest.approx(48.0, abs=0.2)
    assert res["market_env"]["up_days_avg_flow_yi"] == pytest.approx(8.0, abs=0.2)
    assert res["persistence"]["grade"] == "HIGH_INFLOW"
    assert res["futures_crosscheck"]["verdict_code"] == "RESONANCE_BULL"
    assert res["kpis"]["weighted_inst_ratio_pct"] == pytest.approx(70.0, abs=0.1)
    assert res["kpis"]["shares_vs_last_report_pct"] > 90.0


def test_single_day_noise_warning_never_calls_bottom_and_hedge_divergence() -> None:
    # 19 quiet/slightly negative days, then 1 big positive spike day (+5亿/ETF = +80亿)
    flows = [-0.6] * 19 + [5.0]
    rets = [-0.5] * 20
    # CITIC adds massive shorts (+3000 over last 5d)
    citic = [0] * 15 + [600, 600, 600, 600, 600]
    ledger = _make_synthetic_ledger(flows, rets, citic)
    res = nt.compute_national_team_deduction(ledger)

    assert res["available"] is True
    assert res["market_env"]["regime_code"] == "SINGLE_DAY_NOISE"
    assert "单日" in res["action_guidance_cn"]
    assert res["futures_crosscheck"]["verdict_code"] == "HEDGE_DIVERGENCE"
    assert "套利" in res["futures_crosscheck"]["detail_cn"] or "对冲" in res["futures_crosscheck"]["detail_cn"]


def test_incomplete_day_never_creates_phantom_outflow() -> None:
    flows = [1.0] * 10
    rets = [0.5] * 10
    citic = [0] * 10
    ledger = _make_synthetic_ledger(flows, rets, citic)
    # Inject a broken partial future day with only 3 ETFs present (neither exchange complete)
    ledger["etf_shares"]["2026-12-30"] = {"510300": 105e8, "510310": 105e8, "510050": 105e8}
    res = nt.compute_national_team_deduction(ledger)
    assert res["available"] is True
    # Must ignore the broken 3-ETF day instead of treating the other 13 ETFs as -100% outflow
    assert res["etf_latest_date"] != "2026-12-30"
    assert res["kpis"]["daily_net_flow_yi"] == pytest.approx(16.0, abs=0.2)
    assert res["pending_partial_day"] is None

    # When ALL 10 SSE ETFs settle while SZSE is still pending, main series stays untouched AND partial flash surfaces!
    last_complete_dt = res["etf_latest_date"]
    sse_day = {c: ledger["etf_shares"][last_complete_dt][c] + 5e8 for c in nt.SSE_NT_CODES}  # +10亿 per SSE ETF (+100亿 total)
    ledger["etf_shares"]["2026-12-31"] = sse_day
    ledger["etf_nav"]["2026-12-31"] = {c: 2.0 for c in nt.SSE_NT_CODES}
    res2 = nt.compute_national_team_deduction(ledger)
    assert res2["etf_latest_date"] == last_complete_dt
    ppd = res2["pending_partial_day"]
    assert ppd is not None and ppd["date"] == "2026-12-31"
    assert ppd["ready_exchange"] == "上交所" and ppd["ready_count"] == 10
    assert ppd["subtotal_flow_yi"] == pytest.approx(100.0, abs=0.2)


def test_parse_sina_circulate_holders_html_fallback() -> None:
    sample_html = """
    <tr><td>截止日期</td><td colspan="4">2026-09-30</td></tr>
    <tr class="tr_2"><td><div align="center">1</div></td><td><div align="center">中央汇金投资有限责任公司</div></td><td><div align="center">124004660940</div></td><td><div align="center">34.793</div></td><td><div align="center">国有股</div></td></tr>
    <tr><td><div align="center">4</div></td><td><div align="center">全国社会保障基金理事会</div></td><td><div align="center">12331645186</div></td><td><div align="center">3.460</div></td><td><div align="center">国有股</div></td></tr>
    <tr><td>截止日期</td><td colspan="4">2026-06-30</td></tr>
    <tr><td><div align="center">8</div></td><td><div align="center">梧桐树投资平台有限责任公司</div></td><td><div align="center">999999</div></td><td><div align="center">1.500</div></td><td><div align="center">国有股</div></td></tr>
    """
    rows = nt.parse_sina_circulate_holders_html(sample_html)
    summary = nt.summarize_stock_national_team_holders(rows, source="SINA")
    assert summary["available"] is True
    assert summary["report_date"] == "2026-09-30"
    assert summary["teams"] == ["汇金", "社保"]
    assert summary["total_float_pct"] == pytest.approx(38.25, abs=0.02)
    assert summary["holders"][0]["change_label"] == "持仓"


def test_stock_national_team_holder_classification_and_period_filter() -> None:
    rows = [
        # Latest quarter (2026-09-30)
        {"end_date": "2026-09-30", "rank": 1, "holder_name": "中央汇金投资有限责任公司", "float_ratio_pct": 34.79, "hold_change": "不变", "hold_num_change": 0},
        {"end_date": "2026-09-30", "rank": 4, "holder_name": "全国社会保障基金理事会", "float_ratio_pct": 3.46, "hold_change": "增持", "hold_num_change": 1200000},
        {"end_date": "2026-09-30", "rank": 5, "holder_name": "中国证券金融股份有限公司", "float_ratio_pct": 0.68, "hold_change": "不变", "hold_num_change": 0},
        {"end_date": "2026-09-30", "rank": 6, "holder_name": "香港中央结算有限公司", "float_ratio_pct": 1.20, "hold_change": "增持", "hold_num_change": 500000},
        # Older quarter (2026-06-30) - MUST be ignored!
        {"end_date": "2026-06-30", "rank": 8, "holder_name": "梧桐树投资平台有限责任公司", "float_ratio_pct": 1.50, "hold_change": "减持", "hold_num_change": -100000},
    ]
    summary = nt.summarize_stock_national_team_holders(rows, source="EASTMONEY")
    assert summary["available"] is True
    assert summary["has_national_team"] is True
    assert summary["report_date"] == "2026-09-30"
    assert summary["teams"] == ["汇金", "社保", "证金"]
    assert "梧桐树" not in summary["teams"]
    assert summary["total_float_pct"] == pytest.approx(34.79 + 3.46 + 0.68, abs=0.02)
    assert summary["change_summary"] == "增持"
    assert "汇金+社保+证金" in summary["badge_text"]


def test_api_cn_national_team_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_payload = {
        "available": True,
        "etf_latest_date": "2026-12-03",
        "cffex_latest_date": "2026-12-04",
        "kpis": {"daily_net_flow_yi": 20.6, "flow_5d_yi": 245.9, "flow_20d_yi": 2521.9},
        "proxy_disclaimer_cn": nt.PROXY_DISCLAIMER_CN,
    }
    monkeypatch.setattr(scout_server, "fetch_cn_national_team_overview", lambda force=False: fake_payload)
    monkeypatch.delenv("SCOUT_PASSCODE", raising=False)
    monkeypatch.delenv("SCOUT_ORIGIN_SECRET", raising=False)

    srv = scout_server.create_server("127.0.0.1", 0)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/cn/national_team", timeout=5) as resp:
            assert resp.status == 200
            body = json.loads(resp.read().decode("utf-8"))
            assert body["ok"] is True
            assert body["national_team"]["available"] is True
            assert body["national_team"]["kpis"]["flow_20d_yi"] == pytest.approx(2521.9)
    finally:
        srv.shutdown()
        srv.server_close()


def test_tactical_verdict_heat_stance_and_im_hedge_trap_under_freeze() -> None:
    """Verify deep deduction: heavy counter-trend support + freeze climate + IM short surge -> LIGHT_DEFENSE_FLOOR (heat 3/5)."""
    # 17 strong down-day buying days, then 3 quiet days (pace pause), then SSE pending flash surge
    flows = [4.0 if i % 2 == 0 else 0.5 for i in range(17)] + [0.1, -0.2, 0.2]
    rets = [-1.2 if i % 2 == 0 else 0.8 for i in range(20)]
    # 5D CITIC near flat overall, but on latest day IF covers -1800 while IM adds +1600 shorts!
    citic = [0] * 15 + [500, 400, 300, 200, -1400]
    ledger = _make_synthetic_ledger(
        flows,
        rets,
        citic,
        small_mult=1.5,
        if_override_1d=-1800,
        im_override_1d=1600,
    )
    last_dt = sorted(ledger["etf_shares"].keys())[-1]
    # Add SSE-only pending next-day surge (+160亿 in SSE ETFs: 2x40亿 + 8x10亿)
    ledger["etf_shares"]["2026-12-31"] = {
        c: ledger["etf_shares"][last_dt][c] + (20e8 if c in {"510300", "510310"} else 5e8)
        for c in nt.SSE_NT_CODES
    }
    ledger["etf_nav"]["2026-12-31"] = {c: 2.0 for c in nt.SSE_NT_CODES}

    freeze_ctx = {
        "regime": "DEFENSIVE",
        "regime_short_cn": "逆风防守",
        "regime_score": 0.0,
        "breadth_above_bbi_pct": 34.3,
        "sentiment_level": "FREEZE",
        "sentiment_label_cn": "情绪冰点(冻结追高)",
        "zt_count": 37,
        "dt_count": 57,
    }
    res = nt.compute_national_team_deduction(ledger, market_context=freeze_ctx)
    tv = res["tactical_verdict"]
    assert tv["stance_code"] == "LIGHT_DEFENSE_FLOOR"
    assert tv["heat_level"] == 3
    assert tv["pace"]["code"] == "RE_IGNITED_ON_DIP"
    assert "沪深300" in tv["focus_direction_cn"] and "IF" in tv["focus_direction_cn"]
    assert "中证1000" in tv["caution_direction_cn"] and "IM" in tv["caution_direction_cn"]
    assert "+1600" in tv["one_line_verdict_cn"]
    assert len(tv["upgrade_triggers"]) >= 2
    assert len(tv["core_reasoning"]) == 3

    # Compact summary carries tactical verdict fields
    compact = nt.build_compact_national_team_summary(res)
    assert compact is not None
    assert compact["stance_code"] == "LIGHT_DEFENSE_FLOOR"
    assert compact["heat_level"] == 3
    assert compact["pending_flash_yi"] is not None and compact["pending_flash_yi"] > 0


def test_tactical_verdict_right_side_offense_and_rally_distribution() -> None:
    """Verify monotonic stance progression across bull resonance offense vs distribution outflow."""
    # Bull resonance + OFFENSE climate -> heat 5/5 RIGHT_SIDE_ADD
    flows_up = [2.5] * 20
    rets_up = [0.6] * 20
    citic_cover = [-500] * 20
    ledger_bull = _make_synthetic_ledger(flows_up, rets_up, citic_cover)
    res_bull = nt.compute_national_team_deduction(
        ledger_bull,
        market_context={"regime": "OFFENSE", "regime_short_cn": "顺风进攻", "regime_score": 82.0, "sentiment_level": "HOT"},
    )
    assert res_bull["tactical_verdict"]["heat_level"] == 5
    assert res_bull["tactical_verdict"]["stance_code"] == "RIGHT_SIDE_ADD"

    # Rally distribution -> heat 1/5 REDUCE_OR_FLAT
    flows_out = [-3.0] * 20
    rets_out = [0.5] * 20
    citic_short = [400] * 20
    ledger_bear = _make_synthetic_ledger(flows_out, rets_out, citic_short)
    res_bear = nt.compute_national_team_deduction(ledger_bear)
    assert res_bear["tactical_verdict"]["heat_level"] == 1
    assert res_bear["tactical_verdict"]["stance_code"] == "REDUCE_OR_FLAT"


def test_picks_page_places_picks_before_national_team_and_exposes_verdict_bridge() -> None:
    """Streamlined layout: Core picks mount before full National Team deep-dive, with top executive verdict bridge."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    html = (root / "frontend" / "index.html").read_text(encoding="utf-8")
    spa_js = (root / "worker" / "src" / "spa_html.js").read_text(encoding="utf-8")

    picks_pos = html.index('<div id="picksContent" class="view-stack"></div>')
    nt_pos = html.index('<section id="picksNationalTeamPanel" class="card nt-card" hidden></section>')
    sec_pos = html.index('<div id="picksSecondaryContent" class="view-stack"></div>')
    assert picks_pos < nt_pos < sec_pos
    assert "picksNtExecStrip" in html
    assert "nt-verdict-hero" in html
    assert "live-breaker-fold" in html
    assert json.dumps(html, ensure_ascii=False) in spa_js
