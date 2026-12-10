"""Feature 2: On-Demand Single-Stock Decision & Entry/Exit Diagnoser (`ask_stock.py`).

Usage:
  .venv/Scripts/python.exe scripts/ask_stock.py NVDA
  .venv/Scripts/python.exe scripts/ask_stock.py 000338
  .venv/Scripts/python.exe scripts/ask_stock.py NVDA MU 600519 512480
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from advisor.advanced_signals import assess_market_regime, compute_rrg_quadrant  # noqa: E402
from advisor.data_loader import (  # noqa: E402
    CN_CLUSTER_TO_ETF,
    US_CLUSTER_TO_ETF,
    FundamentalsStore,
    fetch_single_stock_live,
    load_macro_snapshot,
)
from advisor.playbooks import (  # noqa: E402
    PLAYBOOK_LABELS,
    evaluate_stock_fusion,
    load_calibration_weights,
)


def diagnose_ticker(
    raw_ticker: str,
    fund_store: FundamentalsStore | None = None,
    calibration: dict[str, Any] | None = None,
) -> dict[str, Any]:
    fund_store = fund_store or FundamentalsStore()
    calibration = calibration if calibration is not None else load_calibration_weights()

    market, sym, df_1d, df_1h, meta = fetch_single_stock_live(raw_ticker)
    bench_sym = "SPY" if market == "US" else "510300.SH"
    _, _, bench_df, _, _ = fetch_single_stock_live(bench_sym)

    # Sector RRG
    etf_map = US_CLUSTER_TO_ETF if market == "US" else CN_CLUSTER_TO_ETF
    etf_proxy = etf_map.get(meta.get("cluster", ""))
    rrg = {"rs_ratio": 100.0, "rs_momentum": 100.0, "quadrant": "NEUTRAL"}
    if etf_proxy and etf_proxy != bench_sym and bench_df is not None and not bench_df.empty:
        _, _, sec_df, _, _ = fetch_single_stock_live(etf_proxy)
        if sec_df is not None and not sec_df.empty:
            rrg = compute_rrg_quadrant(sec_df.set_index("date_str")["close"], bench_df.set_index("date_str")["close"])

    macro_info = load_macro_snapshot(market, {}, live=True)
    # Use neutral 0.50 breadth in single-stock fast mode (focuses on benchmark trend + VIX)
    regime_info = assess_market_regime(market, bench_df, 0.50, 0.50, macro_info=macro_info)
    as_of_date = str(df_1d["date_str"].iloc[-1])[:10] if (df_1d is not None and not df_1d.empty and "date_str" in df_1d.columns) else None
    fund = fund_store.get_snapshot(market, sym, as_of_date=as_of_date)

    res = evaluate_stock_fusion(
        market=market,
        symbol=sym,
        name=meta.get("name", sym),
        asset_class=meta.get("asset_class", "equity"),
        cluster=meta.get("cluster", f"{market}_OTHER"),
        df_1d=df_1d,
        bench_df=bench_df,
        rrg=rrg,
        fund=fund,
        regime_info=regime_info,
        df_1h=df_1h,
        calibration=calibration,
        leveraged=bool(meta.get("leveraged", False)),
    )
    res["data_source"] = meta.get("data_source", "LOCAL")
    res["regime"] = regime_info
    return res


def render_diagnosis_markdown(res: dict[str, Any]) -> str:
    if "error" in res:
        return f"## {res['symbol']} 诊断失败\n- 原因：`{res['error']}`（请核对代码是否正确或稍后重试）"

    cur = "$" if res["market"] == "US" else "¥"
    tp = res["trade_plan"]
    ind = res["indicators"]
    smc = res["smc"]
    vp = res["volume_profile"]
    av = res["avwaps"]
    veto = res["veto"]
    reg = res["regime"]
    tz8 = timezone(timedelta(hours=8))
    now_str = datetime.now(tz8).strftime("%Y-%m-%d %H:%M UTC+8")

    fly_line_str = (
        f"⚠️ 过热提醒 ({'; '.join(veto['overheat_reasons'])})"
        if veto["overheat_brake"]
        else f"✅ 温度正常 (Z35={ind['zscore35']:+.2f}, CMF20={ind['cmf20']:+.3f})"
    )
    bl_str = f"❌ 触发拦截 ({'; '.join(veto['blacklist_reasons'])})" if veto["blacklist_veto"] else "✅ 通过"
    ice_str = f"❌ 触发否决 ({'; '.join(veto['ice_reasons'])})" if veto["ice_veto"] else "✅ 未见明显高位出货/滞涨/破位反抽"

    plan_heading = (
        "## 一、精确进出价位计划（可直接对照挂条件单）"
        if res["action"] in {"BUY_NOW", "BUY_BREAKOUT", "WAIT_PULLBACK"}
        else "## 一、关键结构位参考（当前结论为回避/观望，仅供持仓防守与转强观察）"
    )

    lines = [
        f"# 单股实战诊断 · {res['symbol']} ({res['name']})",
        "",
        f"> **最终结论**：**`{res['action']}` — {res['action_label']}**（综合评分 `{res['fusion_score']}/100`）",
        f"> **数据来源**：`{res['data_source']}`（最新K线 `{res['as_of_date']}` | 诊断时间 `{now_str}`）| 大盘天气：`{reg['regime']}`",
        f"> **命中打法**：{(' + '.join(res['triggered_labels'])) if res['triggered_labels'] else '无进攻打法触发（暂不具备高赔率共振）'}",
        f"> **最弱一环**：{res['weakest_link']}",
        "",
        plan_heading,
        "| 项目 | 价位 | 依据与说明 |",
        "|---|---:|---|",
        f"| **最新参考价** | **{cur}{tp['price']}** | 今日 `{ind['ret_1d_pct']:+.2f}%` / 5日 `{ind['ret_5d_pct']:+.2f}%` / 20日 `{ind['ret_20d_pct']:+.2f}%` |",
        f"| **理想买入区（稳健挂单）** | **{cur}{tp['ideal_buy_low']} ~ {cur}{tp['ideal_buy_high']}** | 依托第一结构支撑 `{tp['support_1_label']}({cur}{tp['support_1']})` |",
        f"| **突破确认买点（右侧）** | **{cur}{tp['breakout_trigger']}** | 需放量站稳 20 日临界平台上方 |",
        f"| **追高红线（超过不追）** | **{cur}{tp['chase_limit']}** | 偏离机构成本与 BBI 过远，再追赔率恶化 |",
        f"| **硬止损 / 结构失效位** | **{cur}{tp['stop_loss']}** | 距现价 `-{tp['stop_pct_from_now']}%`（按支撑下方 ATR 缓冲测算，破位无条件认错） |",
        f"| **第一止盈减仓位 (T1)** | **{cur}{tp['target_1']}** | {tp.get('target_1_label', tp['resist_1_label'])}，到位可减仓 1/3~1/2 |",
        f"| **主目标位 (T2)** | **{cur}{tp['target_2']}** | {tp.get('target_2_label', tp['resist_2_label'])} |",
        f"| **ATR 吊灯追踪止损参考** | **{cur}{tp['chandelier_trail']}** | 盈利脱离成本后，余仓用此位向上保护利润（日均波动 ATR={cur}{tp['atr14']}, `{tp['atr_pct']}%`） |",
        f"| **预估盈亏比 (R:R)** | **现价 `{tp['rr_now']}:1` ｜ 回踩 `{tp['rr_ideal']}:1`** | 原则：现价 `< 1.8:1` 宁等回踩不硬追 |",
        "",
        "## 二、硬风控否决门检查",
        f"- **黑名单与流动性**：{bl_str}",
        f"- **量价否决门（最高否决权）**：{ice_str}",
        f"- **放飞线过热刹车 (`Z35 + CMF`)**：{fly_line_str}",
        "",
        "## 三、六大升级打法逐项体检",
        "| 打法 | 状态 | 得分 | 关键信号证据 |",
        "|---|---|---:|---|",
    ]

    for p in res["playbooks"]:
        st = "✅ 命中" if p["triggered"] else "—"
        ev = "；".join(p["reasons"]) if p["reasons"] else "未满足触发条件"
        lines.append(f"| {PLAYBOOK_LABELS[p['id']]} | {st} | {p['score']} | {ev} |")

    ob_str = f"{cur}{smc['bull_ob_zone'][0]}~{cur}{smc['bull_ob_zone'][1]}" if smc.get("bull_ob_zone") else "暂无有效未破看涨OB"
    fvg_str = f"{cur}{smc['bull_fvg_zone'][0]}~{cur}{smc['bull_fvg_zone'][1]}" if smc.get("bull_fvg_zone") else "暂无未补FVG"
    av_ev_str = f"{cur}{av['avwap_event']} (锚定{av['event_anchor_date']})" if av.get("avwap_event") else "DATA_PENDING"
    mtf_1h = res.get("mtf_1h")
    mtf_1h_str = (
        f"{mtf_1h['summary']} (1H收盘 {cur}{mtf_1h['close']}, 1H-BBI {cur}{mtf_1h['bbi_1h']})"
        if mtf_1h
        else "DATA_PENDING（仅基于日线诊断）"
    )
    plat_suffix = f" | MACD平台支撑 `{cur}{smc['macd_platform_support']}`" if smc.get("macd_platform_support") else ""
    fund_notes = "；".join(res["fundamentals"]["notes"]) if res["fundamentals"]["notes"] else "中性"

    lines.extend(
        [
            "",
            "## 四、多维度底层证据（机构量化 + 价格结构 + 经典战法）",
            f"- **机构动量与相对强弱**：残差 IR(剥离大盘) `{ind['resid_ir60']}` | 60日超额 `{ind['rs_excess60_pct']:+.1f}%` | 趋势平滑度 R2 `{ind['clenow_r2']}` | Beta `{ind['beta60']}` | 板块 RRG `{res['rrg']['quadrant']}`",
            f"- **机构成本线 (Anchored VWAP)**：60日低点 AVWAP `{cur}{av['avwap_low60']}` | 60日高点 AVWAP `{cur}{av['avwap_high60']}` | 财报日 AVWAP `{av_ev_str}`",
            f"- **量价筹码峰 (90日 OHLCV 近似，非 Level-2)**：POC `{cur}{vp['poc']}` | 价值区 `{cur}{vp['val']} ~ {cur}{vp['vah']}` | 上方套牢占比 `{vp.get('overhead_supply_pct', 0)*100:.0f}%`",
            f"- **SMC 价格行为结构**：结构 `{smc['structure']}` | 波段前低 `{cur}{smc['last_swing_low']}` / 前高 `{cur}{smc['last_swing_high']}` | 看涨订单块 `{ob_str}` | FVG `{fvg_str}`{plat_suffix}",
            f"- **经典指标共振**：BBI `{cur}{ind['bbi']}` | EMA20 `{cur}{ind['ema20']}` | EMA50 `{cur}{ind['ema50']}` | `MACD(5,15,5)` DIF `{ind['macd_dif']}` / DEA `{ind['macd_dea']}` / HIST `{ind['macd_hist']}` | VR `{ind['vr']}` | 量比 `{ind['vol_ratio20']}x` | 50日涨跌量比 `{ind['ud_vol_ratio50']}`",
            f"- **小时线多周期共振**：{mtf_1h_str}",
            f"- **基本面与财报体检 (`{res['fundamentals']['grade']}`级, `{res['fundamentals']['score']}`分)**：{fund_notes}",
            "",
            "## 五、后续应对 A / B 剧本",
            f"- {res['path_a']}",
            f"- {res['path_b']}",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="随时问票诊断器：买卖结论 + 精确进出价位")
    parser.add_argument("tickers", nargs="+", help="美股或A股代码，例如 NVDA MU 000338 600519.SH")
    args = parser.parse_args()

    fund_store = FundamentalsStore()
    cal = load_calibration_weights()
    for i, raw_t in enumerate(args.tickers):
        if i > 0:
            print("\n" + "=" * 72 + "\n")
        res = diagnose_ticker(raw_t, fund_store=fund_store, calibration=cal)
        print(render_diagnosis_markdown(res))


if __name__ == "__main__":
    main()
