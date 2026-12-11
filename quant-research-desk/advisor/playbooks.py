"""Six-Playbook Institutional Fusion Engine + Unified Entry/Stop/Target Trade Plan.

Upgrades far beyond retail single indicators by combining 6 orthogonal playbooks:
  P1. VCP_BREAKOUT      - Minervini VCP / TTM Squeeze volatility contraction breakout
  P2. RESIDUAL_PULLBACK - Beta-stripped Residual Momentum leader pullback to AVWAP/BBI/OB
  P3. PEAD_QUALITY      - Post-Earnings Announcement Drift + PIT Fundamental Quality
  P4. LIQUIDITY_SWEEP   - SMC Liquidity Sweep / Wyckoff Spring reversal inside trend
  P5. RRG_IGNITION      - RRG Sector Rotation tailwind + bottom volume-price ignition
  P6. DEFENSIVE_SHELTER - Risk-off / all-weather defensive ETFs & low-beta dividend leaders

Protected by 3 Hard Veto Gates:
  1. Blacklist & Liquidity Gate (no crypto, no penny/ST, no thin liquidity)
  2. Ice-God Volume-Price Distribution Veto (highest veto authority)
  3. Fly-Line V2 (Z-Score + CMF) Overheat / Anti-Chasing Brake
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from advisor.advanced_signals import (
    build_symbol_feature_frame,
    classify_market_stage,
    compute_event_avwaps,
    compute_smc_and_structure,
    compute_volume_profile,
)
from advisor.data_loader import CN_DEFENSIVE_SYMBOLS, US_DEFENSIVE_SYMBOLS
from desk.indicators import compute_bbi, compute_macd
from scripts.risk_gate import check_blacklist, is_cn_etf

ROOT_DIR = Path(__file__).resolve().parents[1]
CALIBRATION_PATH = ROOT_DIR / "advisor" / "playbook_stats.json"

PLAYBOOK_RULES_VERSION = "PLAYBOOKS_V3_20261204"
P3_RULE_VERSION = "P3_V3_CN_TTM_20261204"
P3_US_PEAD_WINDOW_DAYS = 45
P3_US_MIN_SURPRISE_PCT = 5.0
PF_DEFINITION_CN = "总盈利/总亏损(20日扣费净收益)"

PLAYBOOK_LABELS: dict[str, str] = {
    "P1_VCP_BREAKOUT": "P1·VCP缩量蓄势突破",
    "P2_RESIDUAL_PULLBACK": "P2·残差龙头回踩成本线",
    "P3_PEAD_QUALITY": "P3·财报惊喜+质量漂移",
    "P4_LIQUIDITY_SWEEP": "P4·趋势扫损回收(Spring)",
    "P5_RRG_IGNITION": "P5·RRG板块轮动+放量启动",
    "P6_DEFENSIVE_SHELTER": "P6·逆风防守/债金避险",
}

ACTION_LABELS: dict[str, str] = {
    "BUY_NOW": "可分批建仓（进入击球区）",
    "BUY_BREAKOUT": "突破确认买（放量过临界价再上）",
    "WAIT_PULLBACK": "好票等回踩（现价偏贵，严禁追高）",
    "HOLD_TRIM": "持股逢高减仓 / 移动止损（不新开仓）",
    "NO_BUY": "观望不买（结构/赔率/量价未达标）",
    "AVOID_EXIT": "坚决回避 / 持仓按失效位离场",
}

FUND_GRADE_CN: dict[str, str] = {
    "A": "A级",
    "B": "B级",
    "C": "C级",
    "D": "D级",
    "ETF": "ETF质地",
    "LEV_ETF": "杠杆ETF",
    "DATA_PENDING": "财报待补",
}


def load_calibration_weights() -> dict[str, Any]:
    if CALIBRATION_PATH.exists():
        try:
            return json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _f(row: pd.Series, key: str, default: float = np.nan) -> float:
    val = row.get(key, default)
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _b(row: pd.Series, key: str) -> bool:
    val = row.get(key, False)
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    return False


# ---------------------------------------------------------------------------
# 1. Fundamental Quality Scorer (PIT SEC / YF EPS / Sina Quarterly)
# ---------------------------------------------------------------------------


US_FINANCIAL_EXEMPT_CLUSTERS = frozenset({"US_FIN", "US_UTIL", "US_ENERGY"})


def compute_pead_sue_and_car(
    df: pd.DataFrame | None,
    *,
    reported_eps: float | None,
    eps_estimate: float | None,
    event_date: str | None,
    eps_yoy_diff: float | None = None,
    bench_df: pd.DataFrame | None = None,
    max_window_days: int = 45,
) -> dict[str, Any]:
    """#40 Price-standardized SUE = (Actual - Est)/Close_{t-1} (with seasonal RW fallback) & CAR[-1,+1]."""
    out: dict[str, Any] = {
        "sue_price": None,
        "sue_source": "UNAVAILABLE",
        "car_m1_p1_pct": None,
        "days_since_event": None,
        "pead_window_fresh": False,
        "pead_sue_car_pass": False,
    }
    if df is None or df.empty or not event_date:
        return out

    if "date_str" in df.columns:
        dates = df["date_str"].astype(str).str[:10].to_numpy()
    elif "timestamp" in df.columns:
        dates = pd.to_datetime(df["timestamp"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d").to_numpy()
    else:
        return out

    closes = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    matches = np.where(dates >= str(event_date)[:10])[0]
    if len(matches) == 0:
        return out
    ev_idx = int(matches[0])
    if ev_idx < 2 or ev_idx >= len(closes):
        return out

    # Enforce PEAD drift freshness window (0 <= days_since_event <= max_window_days, default 45d)
    try:
        as_of_str = str(dates[-1])[:10]
        days_since_event = int((pd.Timestamp(as_of_str) - pd.Timestamp(str(event_date)[:10])).days)
    except Exception:
        days_since_event = None
    pead_window_fresh = (
        days_since_event is not None and 0 <= days_since_event <= int(max_window_days)
    )

    pre_px = float(closes[ev_idx - 1])
    if not np.isfinite(pre_px) or pre_px <= 0.0:
        return out

    # Price-standardized SUE (beats % surprise distortion on near-zero EPS base!)
    sue_val: float | None = None
    sue_src = "UNAVAILABLE"
    if reported_eps is not None and eps_estimate is not None and np.isfinite(reported_eps) and np.isfinite(eps_estimate):
        sue_val = float(reported_eps - eps_estimate) / pre_px
        sue_src = "CONSENSUS_PRICE_SUE"
    elif eps_yoy_diff is not None and np.isfinite(eps_yoy_diff):
        sue_val = float(eps_yoy_diff) / pre_px
        sue_src = "SEASONAL_RW_PRICE_SUE"

    # Announcement window CAR[-1, +1] strictly requiring bar ev_idx+1 already observed (causal!)
    car_pct: float | None = None
    car_benchmark_aligned = bench_df is None
    if ev_idx + 1 < len(closes) and ev_idx - 2 >= 0:
        px_start = float(closes[ev_idx - 2])
        px_end = float(closes[ev_idx + 1])
        if np.isfinite(px_start) and np.isfinite(px_end) and px_start > 0:
            raw_ret = (px_end / px_start) - 1.0
            bench_ret = 0.0
            bench_ok = True
            if bench_df is not None:
                bench_ok = False
                if not bench_df.empty:
                    b_dates = (
                        bench_df["date_str"].astype(str).str[:10].to_numpy()
                        if "date_str" in bench_df.columns
                        else pd.to_datetime(bench_df["timestamp"], utc=True, errors="coerce").dt.strftime("%Y-%m-%d").to_numpy()
                    )
                    b_closes = pd.to_numeric(bench_df["close"], errors="coerce").to_numpy(dtype=float)
                    b0 = np.where(b_dates >= dates[ev_idx - 2])[0]
                    b1 = np.where(b_dates >= dates[ev_idx + 1])[0]
                    if len(b0) and len(b1):
                        bp0, bp1 = float(b_closes[int(b0[0])]), float(b_closes[int(b1[0])])
                        if np.isfinite(bp0) and np.isfinite(bp1) and bp0 > 0:
                            bench_ret = (bp1 / bp0) - 1.0
                            bench_ok = True
            car_benchmark_aligned = bench_ok
            if bench_ok:
                car_pct = round((raw_ret - bench_ret) * 100.0, 2)

    passed = bool(
        pead_window_fresh
        and sue_val is not None
        and sue_val >= 0.0020  # EPS beat >= 0.20% of share price
        and car_pct is not None
        and car_pct > 0.0
        and car_benchmark_aligned
    )
    out.update(
        {
            "sue_price": round(sue_val, 5) if sue_val is not None else None,
            "sue_source": sue_src,
            "car_m1_p1_pct": car_pct,
            "car_benchmark_aligned": car_benchmark_aligned,
            "days_since_event": days_since_event,
            "pead_window_fresh": pead_window_fresh,
            "pead_sue_car_pass": passed,
        }
    )
    return out


def compute_gpa_quality_tier(
    market: str,
    fund: dict[str, Any] | None,
    *,
    cluster: str = "",
) -> dict[str, Any]:
    """#42 Tiered Gross Profitability (GP/A) quality overlay with audit-backed non-punitive fallbacks.

    - US: Tier 1 = gross_prof (non-financials) -> Tier 2 = op_prof -> Tier 3 = roe (financials exempt).
    - CN (Phase 1 Option A): cfo_to_assets_pct (99.5% PIT ready) + roa_pct (+ gross_margin_pct bonus).
    """
    if not fund or not fund.get("available"):
        return {"gpa_value": None, "metric_used": "DATA_PENDING", "tier": "DATA_PENDING", "score_adj": 0}

    mkt = str(market).upper()
    if mkt == "US":
        gp = fund.get("gross_prof")
        op = fund.get("op_prof")
        roe = fund.get("roe")
        exempt = str(cluster).upper() in US_FINANCIAL_EXEMPT_CLUSTERS
        if (not exempt) and gp is not None and np.isfinite(float(gp)):
            v = float(gp)
            tier = "HIGH" if v >= 0.30 else ("MID" if v >= 0.15 else "LOW")
            adj = 6 if tier == "HIGH" else (-5 if tier == "LOW" else 0)
            return {"gpa_value": round(v, 4), "metric_used": "GP/A", "tier": tier, "score_adj": adj}
        if (not exempt) and op is not None and np.isfinite(float(op)):
            v = float(op)
            tier = "HIGH" if v >= 0.15 else ("MID" if v >= 0.06 else "LOW")
            adj = 5 if tier == "HIGH" else (-5 if tier == "LOW" else 0)
            return {"gpa_value": round(v, 4), "metric_used": "OP/A_FALLBACK", "tier": tier, "score_adj": adj}
        if roe is not None and np.isfinite(float(roe)):
            v = float(roe)
            tier = "HIGH" if v >= 0.16 else ("MID" if v >= 0.08 else "LOW")
            adj = 5 if tier == "HIGH" else (-5 if tier == "LOW" else 0)
            return {"gpa_value": round(v, 4), "metric_used": "ROE_EXEMPT" if exempt else "ROE_FALLBACK", "tier": tier, "score_adj": adj}
        return {"gpa_value": None, "metric_used": "DATA_PENDING", "tier": "DATA_PENDING", "score_adj": 0}

    # CN Phase 1 Option A: 99.5%-ready cfo_to_assets_pct + roa_pct quality proxy
    cfo_a = fund.get("cfo_to_assets_pct")
    roa = fund.get("roa_pct")
    if cfo_a is not None and np.isfinite(float(cfo_a)):
        raw_v = float(cfo_a)
        v = raw_v * 100.0 if abs(raw_v) < 1.5 else raw_v
        roa_v = float(roa) if (roa is not None and np.isfinite(float(roa))) else 0.0
        if v >= 8.0 and roa_v >= 4.0:
            return {"gpa_value": round(v, 2), "metric_used": "CN_CFO_ASSETS_ROA", "tier": "HIGH", "score_adj": 6}
        if v < 0.0 or roa_v < 0.0:
            return {"gpa_value": round(v, 2), "metric_used": "CN_CFO_ASSETS_ROA", "tier": "LOW", "score_adj": -6}
        return {"gpa_value": round(v, 2), "metric_used": "CN_CFO_ASSETS_ROA", "tier": "MID", "score_adj": 0}
    return {"gpa_value": None, "metric_used": "DATA_PENDING", "tier": "DATA_PENDING", "score_adj": 0}


def score_fundamentals(
    market: str,
    asset_class: str,
    fund: dict[str, Any],
    as_of_date: str,
    *,
    etf_row: pd.Series | None = None,
    cluster: str = "",
) -> dict[str, Any]:
    if asset_class == "etf":
        if etf_row is None:
            return {
                "score": 60.0,
                "grade": "ETF",
                "grade_cn": FUND_GRADE_CN["ETF"],
                "source": "ETF_FLOW",
                "notes": ["ETF 指数/行业篮子（无单票财报雷）"],
                "red_flags": [],
                "recent_pead": False,
            }
        # ETF Quality & Flow Scorer: replaces meaningless equity ROE/EPS with trend smoothness + flow + RS
        score = 54.0
        notes: list[str] = ["ETF 篮子资产（无单票财报雷）"]
        cmf20 = _f(etf_row, "cmf20", 0.0)
        ud50 = _f(etf_row, "ud_vol_ratio50", 1.0)
        r2 = _f(etf_row, "clenow_r2", 0.0)
        slope = _f(etf_row, "clenow_slope", 0.0)
        rs_ex = _f(etf_row, "rs_excess60", 0.0)
        if cmf20 >= 0.08:
            score += 12
            notes.append(f"资金持续流入(CMF {cmf20:+.2f})")
        elif cmf20 >= 0.02:
            score += 6
        elif cmf20 <= -0.08:
            score -= 10
            notes.append(f"资金净流出(CMF {cmf20:+.2f})")
        if ud50 >= 1.25:
            score += 8
            notes.append(f"50日多空量比占优({ud50:.2f})")
        elif ud50 < 0.85:
            score -= 8
        if slope > 0.08 and r2 >= 0.50:
            score += 10
            notes.append(f"趋势平滑度佳(R2 {r2:.2f})")
        elif slope < -0.08:
            score -= 8
        if rs_ex >= 0.04:
            score += 6
            notes.append(f"60日跑赢基准({rs_ex*100:+.1f}%)")
        elif rs_ex <= -0.06:
            score -= 6
        score = float(np.clip(score, 32.0, 88.0))
        return {
            "score": round(score, 1),
            "grade": "ETF",
            "grade_cn": FUND_GRADE_CN["ETF"],
            "source": "ETF_FLOW",
            "notes": notes[:4],
            "red_flags": [],
            "recent_pead": False,
        }
    if not fund or not fund.get("available"):
        return {
            "score": 50.0,
            "grade": "DATA_PENDING",
            "grade_cn": FUND_GRADE_CN["DATA_PENDING"],
            "source": "PENDING",
            "notes": ["财报数据暂缺，暂按中性计分"],
            "red_flags": [],
            "recent_pead": False,
        }

    score = 50.0
    notes: list[str] = []
    red_flags: list[str] = []
    recent_pead = False
    source = str(fund.get("source") or ("PIT_SEC" if market == "US" else "PIT_SINA"))
    ttm_roe: Any = None
    cfo_ni: Any = None

    if market == "US":
        roe = fund.get("roe")
        gp = fund.get("gross_prof")
        gm = fund.get("gross_margin")
        om = fund.get("operating_margin")
        fcf = fund.get("fcf_to_assets")
        fcf_y = fund.get("fcf_yield")
        rev_yoy = fund.get("rev_yoy")
        surp = fund.get("last_surprise_pct")
        ev_d = fund.get("last_earnings_date")
        t_cash = fund.get("total_cash")
        t_debt = fund.get("total_debt")

        if roe is not None:
            if roe >= 0.20:
                score += 14
                notes.append(f"高ROE({roe*100:.1f}%)")
            elif roe >= 0.10:
                score += 7
            elif roe < 0.0:
                score -= 14
                notes.append(f"ROE为负({roe*100:.1f}%)")
                red_flags.append(f"盈利能力为负(ROE {roe*100:.1f}%)")
        if fcf is not None:
            if fcf >= 0.06:
                score += 10
                notes.append(f"自由现金流强(FCF/Assets {fcf*100:.1f}%)")
            elif fcf < -0.02:
                score -= 10
                notes.append("自由现金流为负")
                red_flags.append("自由现金流为负，需留意资本开支与融资稀释")
        elif fcf_y is not None:
            if fcf_y >= 0.03:
                score += 8
                notes.append(f"自由现金流充沛(FCF收益率 {fcf_y*100:.1f}%)")
            elif fcf_y < -0.02:
                score -= 8
                notes.append(f"自由现金流为负({fcf_y*100:.1f}%)")
                red_flags.append("自由现金流为负，需留意烧钱与融资稀释风险")
        if gp is not None and gp >= 0.30:
            score += 6
        elif gm is not None:
            if gm >= 0.50:
                score += 6
                notes.append(f"高毛利护城河(毛利率 {gm*100:.0f}%)")
            elif gm <= 0.15:
                score -= 5
                notes.append(f"毛利率偏薄({gm*100:.0f}%)")
        if om is not None:
            if om >= 0.20:
                score += 6
                notes.append(f"营业利润率优({om*100:.0f}%)")
            elif om <= -0.10:
                score -= 8
                notes.append(f"主业经营亏损({om*100:.0f}%)")
                red_flags.append(f"主业经营利润率为负({om*100:.0f}%)")
        if rev_yoy is not None:
            if rev_yoy >= 0.15:
                score += 10
                notes.append(f"营收高增({rev_yoy*100:+.1f}% YoY)")
            elif rev_yoy >= 0.08:
                score += 5
                notes.append(f"营收稳增({rev_yoy*100:+.1f}% YoY)")
            elif rev_yoy <= -0.08:
                score -= 10
                notes.append(f"营收下滑({rev_yoy*100:+.1f}% YoY)")
                red_flags.append(f"营收同比下滑({rev_yoy*100:+.1f}%)")
        if t_cash is not None and t_debt is not None:
            if t_cash > t_debt * 1.2 and t_cash > 0:
                score += 4
                notes.append("净现金安全垫充足")
            elif t_debt > max(t_cash, 1.0) * 3.0 and ((fcf is not None and fcf < 0) or (fcf_y is not None and fcf_y < 0)):
                score -= 6
                red_flags.append("净负债偏高且现金流为负，存在再融资/稀释压力")

        if surp is not None and ev_d:
            try:
                days_since = (pd.Timestamp(as_of_date) - pd.Timestamp(ev_d)).days
            except Exception:
                days_since = 999
            if 0 <= days_since <= P3_US_PEAD_WINDOW_DAYS and surp >= P3_US_MIN_SURPRISE_PCT:
                recent_pead = True
                score += 14
                notes.append(f"近{days_since}天EPS超预期({surp:+.1f}%)")
            elif 0 <= days_since <= 75 and surp <= -5.0:
                score -= 15
                notes.append(f"近期EPS不及预期({surp:+.1f}%)")
                red_flags.append(f"近季盈利不及预期(EPS惊喜 {surp:+.1f}%)")
        if fund.get("consec_eps_beat"):
            score += 6
            notes.append("连续两季盈利超预期")
    else:
        # CN Native PIT Fundamentals (seasonal-free TTM ROE, YoY ROE delta, heavy CFO/NI & Rev/NI acceleration)
        ttm_roe = fund.get("ttm_roe_pct")
        if ttm_roe is None:
            ttm_roe = fund.get("roe_pct")
        yoy_roe_d = fund.get("yoy_roe_delta")
        if yoy_roe_d is None:
            yoy_roe_d = fund.get("roe_delta")
        cfo_ni = fund.get("cfo_to_ni_pct")
        ni_yoy = fund.get("ni_yoy_pct")
        rev_yoy = fund.get("rev_yoy_pct")
        rev_acc = fund.get("rev_accel")
        ni_acc = fund.get("ni_accel")
        debt = fund.get("debt_to_assets_pct")
        net_m = fund.get("net_margin_pct")
        is_loss_making = net_m is not None and float(net_m) < 0.0

        # Guard against negative/negative accounting distortion on loss-making companies
        if is_loss_making:
            if cfo_ni is not None and float(cfo_ni) > 0:
                cfo_ni = -abs(float(cfo_ni))
            if ttm_roe is not None and float(ttm_roe) > 0:
                ttm_roe = -abs(float(ttm_roe))
            red_flags.append(f"主业净利率为负({float(net_m):.1f}%)，亏损企业不予正向ROE/现金流加分")

        # 1) CFO/NI Cash-Flow Quality (#1 empirically strongest CN fundamental IC in IS & OOS)
        if cfo_ni is not None:
            if cfo_ni >= 1.00:
                score += 14
                notes.append(f"现金含金量优异(CFO/净利={cfo_ni:.2f}x)")
            elif cfo_ni >= 0.70:
                score += 8
                notes.append(f"现金流扎实(CFO/净利={cfo_ni:.2f}x)")
            elif cfo_ni < 0.0:
                score -= 16
                notes.append(f"经营现金流为负({cfo_ni:.2f}x)")
                red_flags.append(f"经营现金流为负(CFO/净利={cfo_ni:.2f}x)")
            elif cfo_ni < 0.25:
                score -= 11
                notes.append(f"经营现金流偏弱({cfo_ni:.2f}x)")
                red_flags.append(f"经营现金流偏弱(CFO/净利={cfo_ni:.2f}x)")

        # 2) Quarterly Revenue & Net-Income Acceleration (#2/#3 positive-IC CN fundamentals)
        if rev_acc is not None:
            if rev_acc >= 5.0:
                score += 8
                notes.append(f"单季营收加速({rev_acc:+.1f}pct)")
            elif rev_acc <= -10.0:
                score -= 6
                notes.append(f"营收增速明显放缓({rev_acc:+.1f}pct)")
        if ni_acc is not None:
            if ni_acc >= 12.0:
                score += 6
                notes.append(f"单季净利加速({ni_acc:+.1f}pct)")
            elif ni_acc <= -20.0:
                score -= 6

        # 3) Seasonal-free, winsorized TTM ROE & Same-Period YoY ROE Delta
        if ttm_roe is not None:
            ttm_roe_c = float(np.clip(float(ttm_roe), -40.0, 45.0))
            if ttm_roe_c >= 14.0:
                score += 12
                notes.append(f"高TTM ROE({ttm_roe_c:.1f}%)")
            elif ttm_roe_c >= 8.0:
                score += 6
            elif ttm_roe_c < 2.0:
                score -= 13
                notes.append(f"盈利能力偏弱(TTM ROE {ttm_roe_c:.1f}%)")
                red_flags.append(f"盈利能力偏弱(TTM ROE {ttm_roe_c:.1f}%)")
        if yoy_roe_d is not None:
            if yoy_roe_d >= 1.0:
                score += 6
                notes.append(f"ROE同比改善({yoy_roe_d:+.1f}pct)")
            elif yoy_roe_d <= -3.0:
                score -= 5
                notes.append(f"ROE同比回落({yoy_roe_d:+.1f}pct)")

        if ni_yoy is not None:
            if ni_yoy >= 18.0:
                score += 7
                notes.append(f"净利高增({ni_yoy:+.1f}%)")
            elif ni_yoy <= -15.0:
                score -= 11
                notes.append(f"净利同比下滑({ni_yoy:+.1f}%)")
                red_flags.append(f"净利同比下滑({ni_yoy:+.1f}%)")
        if rev_yoy is not None:
            if rev_yoy >= 12.0:
                score += 5
            elif rev_yoy <= -10.0:
                score -= 7
                red_flags.append(f"营收同比下滑({rev_yoy:+.1f}%)")
        if debt is not None and debt >= 80.0:
            score -= 8
            notes.append(f"高负债率({debt:.1f}%)")
            red_flags.append(f"资产负债率偏高({debt:.1f}%)")

        # Unified CN P3 quality-acceleration catalyst (requires verified filing date + QoQ acceleration + cash flow + TTM ROE)
        filing_src = str(fund.get("filing_date_source") or "").upper()
        filing_verified = bool(fund.get("filing_date_verified", filing_src != "STATUTORY_PROXY"))
        has_accel = (rev_acc is not None and rev_acc >= 5.0) or (ni_acc is not None and ni_acc >= 15.0)
        if (
            filing_verified
            and ttm_roe is not None and float(ttm_roe) >= 10.0
            and cfo_ni is not None and float(cfo_ni) >= 0.80
            and has_accel
            and ((ni_yoy is not None and ni_yoy >= 15.0) or (rev_yoy is not None and rev_yoy >= 10.0))
        ):
            recent_pead = True

    gpa_q = compute_gpa_quality_tier(market, fund, cluster=cluster)
    if market == "US":
        if gpa_q.get("metric_used") == "GP/A":
            if gpa_q.get("tier") == "HIGH":
                notes.append("GP/A毛盈利优质(#42)")
            elif gpa_q.get("tier") == "LOW":
                score += float(gpa_q.get("score_adj") or -5)
                notes.append("GP/A毛盈利偏薄")
        elif gpa_q.get("tier") == "HIGH":
            score += 3.0
            notes.append(f"盈利质量优({gpa_q.get('metric_used')})")
        elif gpa_q.get("tier") == "LOW":
            score -= 3.0
    else:
        if gpa_q.get("tier") == "HIGH":
            score += 4.0
            notes.append("现金资产回报优(GP/A代理)")
        elif gpa_q.get("tier") == "LOW":
            score -= 4.0
            notes.append("现金资产回报偏弱")

    score = float(np.clip(score, 0.0, 100.0))
    # Hard Cap (Phase 4.4): negative ROE or negative recurring/deducted profit MUST NEVER earn Grade A
    neg_roe_or_profit = False
    if market == "US":
        roe_chk = fund.get("roe")
        om_chk = fund.get("operating_margin")
        ded_chk = fund.get("deducted_net_profit")
        if (
            (roe_chk is not None and float(roe_chk) <= 0.0)
            or (om_chk is not None and float(om_chk) < 0.0)
            or (ded_chk is not None and float(ded_chk) < 0.0)
        ):
            neg_roe_or_profit = True
    else:
        roe_chk_cn = ttm_roe if ttm_roe is not None else fund.get("roe_pct")
        net_m_chk = fund.get("net_margin_pct")
        ded_chk_cn = fund.get("deducted_net_profit")
        if ded_chk_cn is None:
            ded_chk_cn = fund.get("net_profit_non_gaap")
        if (
            (roe_chk_cn is not None and float(roe_chk_cn) <= 0.0)
            or (net_m_chk is not None and float(net_m_chk) < 0.0)
            or (ded_chk_cn is not None and float(ded_chk_cn) < 0.0)
        ):
            neg_roe_or_profit = True
    if neg_roe_or_profit and score >= 73.0:
        score = 72.0
    grade = "A" if score >= 75 else ("B" if score >= 58 else ("C" if score >= 42 else "D"))
    if neg_roe_or_profit and grade == "A":
        grade = "B"
    if neg_roe_or_profit:
        cap_note = "ROE<=0或扣非净利为负(财报最高B级)"
        if cap_note not in notes:
            notes.append(cap_note)
        if cap_note not in red_flags:
            red_flags.append(cap_note)
    if not notes:
        notes = ["核心财务指标总体中性"]
    if market == "US":
        roe_v = fund.get("roe")
        fcf_v = fund.get("fcf_to_assets") if fund.get("fcf_to_assets") is not None else fund.get("fcf_yield")
        rev_v = fund.get("rev_yoy")
        metrics = {
            "roe_pct": round(float(roe_v) * 100.0, 1) if roe_v is not None and np.isfinite(float(roe_v)) else None,
            "fcf_to_assets_pct": round(float(fcf_v) * 100.0, 1) if fcf_v is not None and np.isfinite(float(fcf_v)) else None,
            "rev_yoy_pct": round(float(rev_v) * 100.0, 1) if rev_v is not None and np.isfinite(float(rev_v)) else None,
            "ni_yoy_pct": None,
            "last_surprise_pct": round(float(fund["last_surprise_pct"]), 1) if fund.get("last_surprise_pct") is not None and np.isfinite(float(fund["last_surprise_pct"])) else None,
            "filed_date": fund.get("last_earnings_date"),
        }
    else:
        ttm_v = ttm_roe if ttm_roe is not None else fund.get("roe_pct")
        cfo_v = cfo_ni
        metrics = {
            "roe_pct": round(float(ttm_v), 1) if ttm_v is not None and np.isfinite(float(ttm_v)) else None,
            "raw_ytd_roe_pct": round(float(fund["roe_pct"]), 1) if fund.get("roe_pct") is not None and np.isfinite(float(fund["roe_pct"])) else None,
            "yoy_roe_delta": round(float(fund["yoy_roe_delta"]), 1) if fund.get("yoy_roe_delta") is not None and np.isfinite(float(fund["yoy_roe_delta"])) else None,
            "fcf_to_assets_pct": round(float(cfo_v) * 100.0, 1) if cfo_v is not None and np.isfinite(float(cfo_v)) else None,
            "cfo_to_ni_pct": round(float(cfo_v), 2) if cfo_v is not None and np.isfinite(float(cfo_v)) else None,
            "rev_yoy_pct": round(float(fund["rev_yoy_pct"]), 1) if fund.get("rev_yoy_pct") is not None and np.isfinite(float(fund["rev_yoy_pct"])) else None,
            "ni_yoy_pct": round(float(fund["ni_yoy_pct"]), 1) if fund.get("ni_yoy_pct") is not None and np.isfinite(float(fund["ni_yoy_pct"])) else None,
            "rev_accel_pct": round(float(fund["rev_accel"]), 1) if fund.get("rev_accel") is not None and np.isfinite(float(fund["rev_accel"])) else None,
            "ni_accel_pct": round(float(fund["ni_accel"]), 1) if fund.get("ni_accel") is not None and np.isfinite(float(fund["ni_accel"])) else None,
            "last_surprise_pct": None,
            "filed_date": fund.get("last_report_date"),
            "filing_date_source": fund.get("filing_date_source"),
            "filing_date_verified": bool(fund.get("filing_date_verified", str(fund.get("filing_date_source") or "").upper() != "STATUTORY_PROXY")),
        }
    metrics["gpa_quality"] = gpa_q
    return {
        "score": round(score, 1),
        "grade": grade,
        "grade_cn": FUND_GRADE_CN.get(grade, f"{grade}级"),
        "source": source,
        "notes": notes[:4],
        "red_flags": red_flags[:3],
        "recent_pead": recent_pead,
        "metrics": metrics,
    }


# ---------------------------------------------------------------------------
# 2. Hard Veto Gates (Blacklist + Ice-God + Fly-Line Overheat)
# ---------------------------------------------------------------------------


def _infer_is_otc(
    market: str,
    symbol: str,
    row: pd.Series | dict[str, Any] | None = None,
    *,
    is_otc: bool | None = None,
    exchange: str = "",
) -> bool:
    """Resolve OTC venue status from explicit metadata, row fields, exchange code, or ticker suffix."""
    if is_otc is not None:
        return bool(is_otc)
    if row is not None:
        raw_flag = row.get("is_otc")
        if raw_flag is not None and not (isinstance(raw_flag, float) and not np.isfinite(raw_flag)):
            if isinstance(raw_flag, (bool, np.bool_)):
                return bool(raw_flag)
            s_flag = str(raw_flag).strip().lower()
            if s_flag in {"true", "1", "yes"}:
                return True
            if s_flag in {"false", "0", "no"}:
                return False
    ex = str(exchange or (row.get("exchange") if row is not None else "") or "").strip().upper()
    if ex and any(tok in ex for tok in ("OTC", "PINK", "GREY", "PNK", "OOTC")):
        return True
    if str(market or "").strip().upper() == "US":
        sym_u = str(symbol or "").strip().upper()
        if sym_u.startswith("OTC:") or sym_u.endswith((".PK", ".OB", ".OTC")):
            return True
    return False


def evaluate_veto_gates(
    market: str,
    symbol: str,
    name: str,
    row: pd.Series,
    asset_class: str = "equity",
    *,
    is_otc: bool | None = None,
    exchange: str = "",
) -> dict[str, Any]:
    px = _f(row, "raw_close", _f(row, "close", 0.0))
    amt20 = _f(row, "amount_ma20", 0.0)
    eff_is_otc = _infer_is_otc(market, symbol, row, is_otc=is_otc, exchange=exchange)

    bl_reasons = check_blacklist(
        {
            "market": market,
            "symbol": symbol,
            "name": name,
            "asset_class": asset_class,
            "entry_price": px,
            "avg_dollar_volume_20d": amt20,
            "is_otc": eff_is_otc,
        }
    )

    ice_reasons: list[str] = []
    if _b(row, "veto_high_bear"):
        ice_reasons.append("量价否决·高位放量大阴(出货警戒)")
    if _b(row, "veto_stagnation"):
        ice_reasons.append("量价否决·放量滞涨长上影")
    if _b(row, "veto_broken_bounce"):
        ice_reasons.append("量价否决·破位反抽/反弹无量")
    if _b(row, "veto_distribution"):
        ice_reasons.append(f"量价否决·近10日达{int(_f(row, 'dist_days_10', 3))}根放量阴线(派发嫌疑)")
    if _b(row, "veto_false_breakout"):
        ice_reasons.append("量价否决·假突破次日放量反杀(诱多失败)")
    if _b(row, "veto_recent_supply_overhang"):
        ice_reasons.append("量价否决·近3日高位派发/假突破尚未收复(套牢反压)")

    supply_fade_reasons: list[str] = []
    if _b(row, "supply_fade_warn"):
        uw_pct = round(_f(row, "upper_wick", 0.0) * 100.0, 0)
        pb_pct = round(_f(row, "pullback_from_high", 0.0) * 100.0, 1)
        vr_v = _f(row, "vol_ratio20", 1.0)
        supply_fade_reasons.append(
            f"放量冲高回落警戒(上影占{uw_pct:.0f}% · 距高回落{pb_pct:.1f}% · 量比{vr_v:.2f}x，待收盘确认承接)"
        )

    overheat_reasons: list[str] = []
    z35 = _f(row, "zscore35", 0.0)
    cmf20 = _f(row, "cmf20", 0.0)
    if _b(row, "fly_overheat"):
        overheat_reasons.append(f"放飞线过热预警(Z35={z35:+.2f}, CMF={cmf20:+.2f})")
    if _b(row, "fly_cmf_div"):
        overheat_reasons.append(f"放飞线CMF资金顶背离(价创新高但资金走弱)")

    return {
        "blacklist_veto": len(bl_reasons) > 0,
        "blacklist_reasons": bl_reasons,
        "ice_veto": len(ice_reasons) > 0,
        "ice_reasons": ice_reasons,
        "supply_fade_warn": len(supply_fade_reasons) > 0,
        "supply_fade_reasons": supply_fade_reasons,
        "overheat_brake": len(overheat_reasons) > 0,
        "overheat_reasons": overheat_reasons,
    }


# ---------------------------------------------------------------------------
# 3. Six Orthogonal Upgraded Playbooks
# ---------------------------------------------------------------------------


def evaluate_p1_vcp_breakout_signal(
    *,
    asset_class: str,
    close: float,
    ema50: float,
    ma200: float,
    ema120: float,
    bb_pct: float,
    squeeze_recent: float,
    atr_ratio: float,
    tight_close_5d: float,
    dist_p20: float,
    rising_lows: bool,
    vol_dryup: float,
    pocket: bool,
    vol_ratio20: float,
    ud_vol50: float,
    rs_new_high: bool,
    ret60: float,
    ann_vol20: float,
    rs_excess: float,
    z35: float,
    ice_veto: bool,
    rrg_quad: str = "NEUTRAL",
    structure: str = "RANGE_CONSOLIDATION",
    recent_pead: bool = False,
) -> tuple[bool, float, list[str]]:
    """Single source of truth for P1_VCP_BREAKOUT across live evaluation and historical calibration."""
    p1_reasons: list[str] = []
    p1_score = 0.0
    long_ma = ma200 if np.isfinite(ma200) else ema120
    trend_ok = bool(
        np.isfinite(close)
        and np.isfinite(ema50)
        and close > ema50
        and (not np.isfinite(long_ma) or close > long_ma * 0.97)
    )
    coiled = (bb_pct <= 0.35) or (squeeze_recent >= 3) or (atr_ratio <= 0.85) or (tight_close_5d <= 0.016)
    near_pivot = -0.04 <= dist_p20 <= 0.055
    if trend_ok and coiled and near_pivot and not ice_veto:
        p1_score = 52.0
        if bb_pct <= 0.25 or squeeze_recent >= 4:
            p1_score += 12
            p1_reasons.append(f"布林/KC深度挤压(宽度分位{bb_pct*100:.0f}%)")
        else:
            p1_reasons.append(f"波动率收敛(ATR短/长={atr_ratio:.2f})")
        if rising_lows or structure in {"BULL_HH_HL", "BULL_BOS", "BULL_CHOCH"}:
            p1_score += 10
            p1_reasons.append("波段低点逐级抬升")
        if vol_dryup <= 0.90:
            p1_score += 9
            p1_reasons.append(f"突破前缩量惜售(5日/50日量={vol_dryup:.2f})")
        if tight_close_5d <= 0.016:
            p1_score += 6
            p1_reasons.append(f"近5日收盘窄幅锁定({tight_close_5d*100:.1f}%)")
        if pocket or (dist_p20 >= -0.005 and vol_ratio20 >= 1.25):
            p1_score += 11
            p1_reasons.append(f"出现口袋支点/放量突破(量比{vol_ratio20:.2f}x)")
        if ud_vol50 >= 1.15:
            p1_score += 6
            p1_reasons.append(f"50日多空量比强势({ud_vol50:.2f})")
        if rs_new_high:
            p1_score += 6
            p1_reasons.append("RS相对强度创60日新高")
        if asset_class == "equity":
            if ret60 >= 0.12 or rrg_quad in {"LEADING", "IMPROVING"}:
                p1_score += 4
            elif ann_vol20 < 0.20 and ret60 < 0.06 and rs_excess < 0.03 and not recent_pead:
                p1_score -= 16
        if z35 > 2.0:
            p1_score -= 15
    final_score = round(min(100.0, max(0.0, p1_score)), 1)
    return final_score >= 66.0, final_score, p1_reasons


def evaluate_p2_residual_pullback_signal(
    *,
    close: float,
    ema50: float,
    ma200: float,
    ema120: float,
    resid_ir: float,
    rs_excess: float,
    clenow_slope: float,
    clenow_r2: float,
    anchors: list[tuple[str, float]],
    ret1: float,
    clv: float,
    vol_ratio20: float,
    healthy_pb: bool,
    rsi2: float,
    ret5: float,
    cmf20: float,
    down_res: float,
    ice_veto: bool,
) -> tuple[bool, float, list[str]]:
    """Single source of truth for P2_RESIDUAL_PULLBACK across live evaluation and historical calibration."""
    p2_reasons: list[str] = []
    p2_score = 0.0
    long_ma = ma200 if np.isfinite(ma200) else ema120
    trend_ok = bool(
        np.isfinite(close)
        and np.isfinite(ema50)
        and close > ema50
        and (not np.isfinite(long_ma) or close > long_ma * 0.97)
    )
    is_leader = (resid_ir >= 0.85 or rs_excess >= 0.06) and clenow_slope > 0.08 and clenow_r2 >= 0.30
    near_anchor_names = [nm for nm, lv in anchors if np.isfinite(lv) and lv > 0 and -0.02 <= (close - lv) / lv <= 0.038]
    not_falling_knife = not (
        (ret1 <= -0.030 and clv <= -0.55)
        or (ret1 <= -0.025 and vol_ratio20 >= 1.10 and clv <= -0.45)
    )
    calm_pullback = not_falling_knife and (healthy_pb or (rsi2 <= 42.0) or (-0.06 <= ret5 <= 0.015))
    if is_leader and trend_ok and near_anchor_names and calm_pullback and not ice_veto:
        p2_score = 56.0
        p2_reasons.append(f"剥离大盘残差IR={resid_ir:.2f} / 趋势平滑R2={clenow_r2:.2f}")
        p2_reasons.append(f"回踩机构成本支撑({', '.join(near_anchor_names[:2])})")
        if resid_ir >= 1.4:
            p2_score += 12
        if clenow_r2 >= 0.55:
            p2_score += 10
        if vol_ratio20 <= 0.92:
            p2_score += 9
            p2_reasons.append(f"回踩缩量洗盘(量比{vol_ratio20:.2f}x)")
        if cmf20 > 0.02:
            p2_score += 7
            p2_reasons.append(f"资金流保持净流入(CMF={cmf20:+.2f})")
        if down_res >= 0.004:
            p2_score += 5
            p2_reasons.append(f"弱市抗跌显著(大盘跌日平均超额{down_res*100:+.1f}%)")
        if rsi2 <= 25:
            p2_score += 6
    final_score = round(min(100.0, max(0.0, p2_score)), 1)
    return final_score >= 66.0, final_score, p2_reasons


def evaluate_p4_liquidity_sweep_signal(
    *,
    close: float,
    open_: float,
    low: float,
    prev_low: float,
    bbi: float,
    ma200: float,
    ema120: float,
    hist: float,
    prev_hist: float,
    rsi2: float,
    prev_rsi2: float,
    vol_ratio20: float,
    cmf20: float,
    liquidity_sweep_bull: bool,
    ice_veto: bool,
    val: float | None = None,
    fund_score: float = 50.0,
    structure: str = "RANGE_CONSOLIDATION",
) -> tuple[bool, float, list[str]]:
    """Single source of truth for P4_LIQUIDITY_SWEEP across live evaluation and historical calibration."""
    p4_reasons: list[str] = []
    p4_score = 0.0
    macro_floor = (not np.isfinite(ma200) or close >= ma200 * 0.93) and (not np.isfinite(ema120) or close >= ema120 * 0.93)
    reclaimed_key = (np.isfinite(bbi) and close >= bbi and np.isfinite(prev_low) and prev_low <= bbi * 1.005) or (
        val is not None and np.isfinite(float(val)) and close >= float(val) and low <= float(val) * 1.005
    )
    sweep = bool(liquidity_sweep_bull) or (reclaimed_key and close > open_ and vol_ratio20 >= 1.0)
    mom_curl = (hist > prev_hist) or (rsi2 > prev_rsi2 and prev_rsi2 <= 30.0)
    if macro_floor and sweep and mom_curl and not ice_veto:
        p4_score = 54.0
        if liquidity_sweep_bull:
            p4_score += 16
            p4_reasons.append("触发SMC流动性扫损回收(跌破前低后放量拉回)")
        else:
            p4_reasons.append("回踩密集成交区/BBI下沿后阳线收复")
        if hist > prev_hist:
            p4_score += 8
            p4_reasons.append("MACD(5,15,5)动能柱企稳拐头")
        if fund_score >= 60.0:
            p4_score += 8
            p4_reasons.append("基本面无雷兜底")
        if cmf20 >= -0.02:
            p4_score += 6
        if structure in {"BULL_HH_HL", "BULL_BOS", "BULL_CHOCH"}:
            p4_score += 6
    final_score = round(min(100.0, max(0.0, p4_score)), 1)
    return final_score >= 66.0, final_score, p4_reasons


def evaluate_p5_rrg_ignition_signal(
    *,
    market: str,
    symbol: str,
    close: float,
    open_: float,
    bbi: float,
    bbi_slope: float,
    dif: float,
    dea: float,
    hist: float,
    prev_hist: float,
    vr: float,
    pos60: float,
    ret5: float,
    ret20: float,
    z35: float,
    vol_ratio20: float,
    ud_vol50: float,
    rs_excess: float,
    cmf20: float,
    pocket: bool,
    bottom_ign: bool,
    rs_new_high: bool,
    ice_veto: bool,
    rrg_quad: str = "NEUTRAL",
    rrg_rs_ratio: Any = None,
    rrg_rs_momentum: Any = None,
    stage_code: str = "STAGE_1_BASE",
    overhead_supply_pct: float = 0.0,
    poc: float | None = None,
) -> tuple[bool, float, list[str]]:
    """Single source of truth for P5_RRG_IGNITION across live evaluation and historical calibration."""
    p5_reasons: list[str] = []
    p5_score = 0.0
    sector_tailwind = rrg_quad in {"LEADING", "IMPROVING"}
    bbi_reclaim = np.isfinite(bbi) and close >= bbi and bbi_slope >= -close * 0.002
    macd_bull = (dif >= dea) or (hist > prev_hist and hist > -abs(close) * 0.003)
    vol_ignite = pocket or (vol_ratio20 >= 1.25 and close > open_)
    is_cn_20cm = str(market).upper() == "CN" and str(symbol).upper().startswith(("300", "301", "688", "689"))
    cn_ret5_cap = 0.20 if is_cn_20cm else 0.14
    not_top_chasing = (
        pos60 <= 0.82
        and ret20 <= 0.22
        and z35 < 2.0
        and (str(market).upper() != "CN" or ret5 <= cn_ret5_cap)
    )
    dead_cat_guard = (
        stage_code == "STAGE_4_DOWNTREND"
        and float(overhead_supply_pct or 0.0) >= 0.75
        and not (vol_ratio20 >= 2.0 and cmf20 > 0.0)
    )
    p5_gate = (sector_tailwind and bbi_reclaim and macd_bull and not_top_chasing and not ice_veto and not dead_cat_guard) or (
        bottom_ign and vol_ratio20 >= 1.55 and rs_excess >= -0.03 and not_top_chasing and not ice_veto and not dead_cat_guard
    )
    if p5_gate:
        if vol_ignite or bottom_ign or (rs_excess >= 0.03 and ud_vol50 >= 1.15):
            p5_score = 54.0 if sector_tailwind else 52.0
            if sector_tailwind:
                p5_reasons.append(f"所属板块处于RRG[{rrg_quad}]象限(RS={rrg_rs_ratio}, 动量={rrg_rs_momentum})")
            if bottom_ign:
                p5_score += 10
                p5_reasons.append(f"★底部强势放量启动(60日{pos60*100:.0f}%分位, 量比{vol_ratio20:.2f}x)")
            if vol_ignite:
                p5_score += 12 if bottom_ign else 14
                p5_reasons.append(f"放量站上BBI启动(量比{vol_ratio20:.2f}x, VR={vr:.0f})")
            if pos60 <= 0.60 and not bottom_ign:
                p5_score += 10
                p5_reasons.append(f"处于近60日相对低位区间({pos60*100:.0f}%分位)，向上空间足")
            if rs_new_high:
                p5_score += 5
                p5_reasons.append("RS相对强度先于股价创60日新高")
            if dif > dea and dif > 0:
                p5_score += 8
                p5_reasons.append("MACD(5,15,5)零轴上方金叉")
            elif dif > dea:
                p5_score += 5
                p5_reasons.append("MACD(5,15,5)低位金叉修复")
            if poc is not None and np.isfinite(float(poc)) and close >= float(poc):
                p5_score += 7
                p5_reasons.append(f"站上90日筹码峰POC({float(poc):.2f})")
            if 85 <= vr <= 220:
                p5_score += 5
    final_score = round(min(100.0, max(0.0, p5_score)), 1)
    return final_score >= 66.0, final_score, p5_reasons


def evaluate_p3_pead_quality_signal(
    *,
    asset_class: str,
    fund_eval: dict[str, Any],
    close: float,
    ema50: float,
    ma200: float,
    ema120: float,
    ice_veto: bool,
    ud_vol50: float,
    dif: float,
    dea: float,
    avwap_event: float | None = None,
    pead_sue_car: dict[str, Any] | None = None,
) -> tuple[bool, float, list[str]]:
    """Single source of truth for P3_PEAD_QUALITY across live evaluation and historical calibration."""
    p3_reasons: list[str] = []
    long_ma = ma200 if np.isfinite(ma200) else ema120
    trend_ok = bool(
        np.isfinite(close)
        and np.isfinite(ema50)
        and close > ema50
        and (not np.isfinite(long_ma) or close > long_ma * 0.97)
    )
    above_ev_avwap = (avwap_event is None) or (np.isfinite(float(avwap_event)) and close >= float(avwap_event) * 0.985)
    sue_car_pass = bool((pead_sue_car or {}).get("pead_sue_car_pass"))
    has_recent_pead = bool(fund_eval.get("recent_pead")) or sue_car_pass
    fund_score = float(fund_eval.get("score") or 0.0)
    vol_ok = np.isfinite(ud_vol50) and ud_vol50 >= 1.10
    macd_ok = np.isfinite(dif) and np.isfinite(dea) and dif >= dea

    if (
        asset_class == "etf"
        or ice_veto
        or not has_recent_pead
        or fund_score < 66.0
        or not trend_ok
        or not above_ev_avwap
        or not vol_ok
        or not macd_ok
    ):
        return False, 0.0, p3_reasons

    p3_score = 48.0 + 18.0  # mandatory PEAD / quality-growth catalyst
    if sue_car_pass:
        car_v = (pead_sue_car or {}).get("car_m1_p1_pct")
        p3_score += 4.0
        p3_reasons.append(f"价格SUE+公告CAR[-1,+1]共振({car_v:+.1f}%)" if car_v is not None else "价格标准化SUE+CAR[-1,+1]共振")
    else:
        p3_reasons.append("财报盈余超预期/业绩加速窗口(PEAD)")
    notes = fund_eval.get("notes") or []
    if fund_score >= 78.0:
        p3_score += 12.0
        p3_reasons.append(f"基本面高质量({fund_eval.get('grade', '-')}级, {', '.join(notes[:2])})")
    else:
        p3_reasons.append(f"基本面扎实({', '.join(notes[:2])})")
    gpa_tier = str(((fund_eval.get("metrics") or {}).get("gpa_quality") or {}).get("tier") or "")
    if gpa_tier == "HIGH":
        p3_score += 5.0
        p3_reasons.append("叠加GP/A高毛利质量护城河(#42)")
    if avwap_event is not None and np.isfinite(float(avwap_event)) and close >= float(avwap_event):
        p3_score += 8.0
        p3_reasons.append(f"站稳财报日机构成本线AVWAP({float(avwap_event):.2f})")
    p3_score += 8.0  # ud_vol50 >= 1.10 verified
    p3_score += 6.0  # dif >= dea verified
    final_score = round(min(100.0, p3_score), 1)
    return final_score >= 68.0, final_score, p3_reasons


def evaluate_playbooks(
    market: str,
    symbol: str,
    asset_class: str,
    feat_df: pd.DataFrame,
    avwaps: dict[str, Any],
    vol_profile: dict[str, Any],
    smc: dict[str, Any],
    rrg: dict[str, Any],
    fund_eval: dict[str, Any],
    veto: dict[str, Any],
    regime: str,
    stage: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run all 6 upgraded institutional playbooks and return detailed trigger/score cards."""
    row = feat_df.iloc[-1]
    prev = feat_df.iloc[-2] if len(feat_df) >= 2 else row

    close = _f(row, "close")
    bbi = _f(row, "bbi")
    bbi_slope = _f(row, "bbi_slope", 0.0)
    ema20 = _f(row, "ema20")
    ema50 = _f(row, "ema50")
    ema120 = _f(row, "ema120")
    ma200 = _f(row, "ma200", ema120)
    dif = _f(row, "macd_dif", 0.0)
    dea = _f(row, "macd_dea", 0.0)
    hist = _f(row, "macd_hist", 0.0)
    prev_hist = _f(prev, "macd_hist", 0.0)
    vr = _f(row, "vr", 100.0)
    rsi2 = _f(row, "rsi2", 50.0)
    ret5 = _f(row, "ret_5d", 0.0)
    ret20 = _f(row, "ret_20d", 0.0)

    resid_ir = _f(row, "resid_ir60", 0.0)
    rs_excess = _f(row, "rs_excess60", 0.0)
    beta60 = _f(row, "beta60", 1.0)
    clenow_slope = _f(row, "clenow_slope", 0.0)
    clenow_r2 = _f(row, "clenow_r2", 0.0)

    bb_pct = _f(row, "bb_pct_120", 0.5)
    atr_ratio = _f(row, "atr_ratio", 1.0)
    squeeze_recent = _f(row, "squeeze_recent", 0.0)
    dist_p20 = _f(row, "dist_pivot20", -0.1)
    vol_dryup = _f(row, "vol_dryup_prev5", 1.0)
    vol_ratio20 = _f(row, "vol_ratio20", 1.0)
    ud_vol50 = _f(row, "ud_vol_ratio50", 1.0)
    cmf20 = _f(row, "cmf20", 0.0)
    z35 = _f(row, "zscore35", 0.0)
    pos60 = _f(row, "pos60", 0.5)

    pocket = _b(row, "pocket_pivot")
    rising_lows = _b(row, "rising_lows")
    healthy_pb = _b(row, "healthy_pullback")
    tight_close_5d = _f(row, "tight_close_5d", 0.05)
    rs_new_high = _b(row, "rs_new_high_60")
    down_res = _f(row, "down_mkt_resilience", 0.0)
    stage_code = (stage or {}).get("code", "STAGE_1_BASE")
    ice_veto = veto["ice_veto"]
    structure = smc.get("structure", "RANGE_CONSOLIDATION")
    rrg_quad = rrg.get("quadrant", "NEUTRAL")

    results: list[dict[str, Any]] = []

    # ---- P1: VCP Volatility Contraction Breakout (unified with calibration) ----
    p1_trig, p1_score, p1_reasons = evaluate_p1_vcp_breakout_signal(
        asset_class=asset_class,
        close=close,
        ema50=ema50,
        ma200=ma200,
        ema120=ema120,
        bb_pct=bb_pct,
        squeeze_recent=squeeze_recent,
        atr_ratio=atr_ratio,
        tight_close_5d=tight_close_5d,
        dist_p20=dist_p20,
        rising_lows=rising_lows,
        vol_dryup=vol_dryup,
        pocket=pocket,
        vol_ratio20=vol_ratio20,
        ud_vol50=ud_vol50,
        rs_new_high=rs_new_high,
        ret60=_f(row, "ret_60d", 0.0),
        ann_vol20=_f(row, "ann_vol20", 0.25),
        rs_excess=rs_excess,
        z35=z35,
        ice_veto=ice_veto,
        rrg_quad=rrg_quad,
        structure=structure,
        recent_pead=bool(fund_eval.get("recent_pead")),
    )
    results.append({"id": "P1_VCP_BREAKOUT", "triggered": p1_trig, "score": p1_score, "reasons": p1_reasons})

    # ---- P2: Residual Momentum Leader Pullback to Institutional Cost Basis (unified with calibration) ----
    anchors: list[tuple[str, float]] = []
    if np.isfinite(bbi):
        anchors.append(("BBI", bbi))
    if np.isfinite(ema20):
        anchors.append(("EMA20", ema20))
    if avwaps.get("avwap_low60"):
        anchors.append(("60日低点AVWAP", float(avwaps["avwap_low60"])))
    if avwaps.get("avwap_event"):
        anchors.append(("财报日AVWAP", float(avwaps["avwap_event"])))
    if smc.get("bull_ob_zone"):
        anchors.append(("SMC看涨订单块", float(smc["bull_ob_zone"][1])))

    p2_trig, p2_score, p2_reasons = evaluate_p2_residual_pullback_signal(
        close=close,
        ema50=ema50,
        ma200=ma200,
        ema120=ema120,
        resid_ir=resid_ir,
        rs_excess=rs_excess,
        clenow_slope=clenow_slope,
        clenow_r2=clenow_r2,
        anchors=anchors,
        ret1=_f(row, "ret_1d", 0.0),
        clv=_f(row, "clv", 0.0),
        vol_ratio20=vol_ratio20,
        healthy_pb=healthy_pb,
        rsi2=rsi2,
        ret5=ret5,
        cmf20=cmf20,
        down_res=down_res,
        ice_veto=ice_veto,
    )
    results.append({"id": "P2_RESIDUAL_PULLBACK", "triggered": p2_trig, "score": p2_score, "reasons": p2_reasons})

    # ---- P3: PEAD Earnings Surprise + PIT Fundamental Quality Drift (unified rule with calibration) ----
    av_ev = avwaps.get("avwap_event")
    p3_trig, p3_score, p3_reasons = evaluate_p3_pead_quality_signal(
        asset_class=asset_class,
        fund_eval=fund_eval,
        close=close,
        ema50=ema50,
        ma200=ma200,
        ema120=ema120,
        ice_veto=ice_veto,
        ud_vol50=ud_vol50,
        dif=dif,
        dea=dea,
        avwap_event=av_ev,
        pead_sue_car=fund_eval.get("pead_sue_car"),
    )
    results.append(
        {
            "id": "P3_PEAD_QUALITY",
            "rule_version": P3_RULE_VERSION,
            "triggered": p3_trig,
            "score": p3_score,
            "reasons": p3_reasons,
        }
    )

    # ---- P4: SMC Liquidity Sweep / Wyckoff Spring Reversal (unified with calibration) ----
    p4_trig, p4_score, p4_reasons = evaluate_p4_liquidity_sweep_signal(
        close=close,
        open_=_f(row, "open"),
        low=_f(row, "low"),
        prev_low=_f(prev, "low"),
        bbi=bbi,
        ma200=ma200,
        ema120=ema120,
        hist=hist,
        prev_hist=prev_hist,
        rsi2=rsi2,
        prev_rsi2=_f(prev, "rsi2", 50.0),
        vol_ratio20=vol_ratio20,
        cmf20=cmf20,
        liquidity_sweep_bull=bool(smc.get("liquidity_sweep_bull")),
        ice_veto=ice_veto,
        val=vol_profile.get("val"),
        fund_score=float(fund_eval.get("score") or 50.0),
        structure=structure,
    )
    results.append({"id": "P4_LIQUIDITY_SWEEP", "triggered": p4_trig, "score": p4_score, "reasons": p4_reasons})

    # ---- P5: RRG Sector Rotation + Bottom / Mid-Base Volume Ignition (unified with calibration) ----
    p5_trig, p5_score, p5_reasons = evaluate_p5_rrg_ignition_signal(
        market=market,
        symbol=symbol,
        close=close,
        open_=_f(row, "open"),
        bbi=bbi,
        bbi_slope=bbi_slope,
        dif=dif,
        dea=dea,
        hist=hist,
        prev_hist=prev_hist,
        vr=vr,
        pos60=pos60,
        ret5=ret5,
        ret20=ret20,
        z35=z35,
        vol_ratio20=vol_ratio20,
        ud_vol50=ud_vol50,
        rs_excess=rs_excess,
        cmf20=cmf20,
        pocket=pocket,
        bottom_ign=_b(row, "bottom_vol_ignition"),
        rs_new_high=rs_new_high,
        ice_veto=ice_veto,
        rrg_quad=rrg_quad,
        rrg_rs_ratio=rrg.get("rs_ratio"),
        rrg_rs_momentum=rrg.get("rs_momentum"),
        stage_code=stage_code,
        overhead_supply_pct=float(vol_profile.get("overhead_supply_pct") or 0.0),
        poc=vol_profile.get("poc"),
    )
    results.append({"id": "P5_RRG_IGNITION", "triggered": p5_trig, "score": p5_score, "reasons": p5_reasons})

    # ---- P6: Defensive / All-Weather Shelter (Strict Defensive ETFs / Staples / Utilities) ----
    p6_reasons: list[str] = []
    p6_score = 0.0
    is_def_sym = (symbol in US_DEFENSIVE_SYMBOLS) or (symbol in CN_DEFENSIVE_SYMBOLS)
    if is_def_sym and np.isfinite(ema50) and close >= ema50 * 0.99 and not ice_veto:
        p6_score = 58.0
        p6_reasons.append(f"核心防守避险资产(Beta={beta60:.2f})")
        if clenow_slope > 0.03 and clenow_r2 >= 0.25:
            p6_score += 15
            p6_reasons.append(f"稳健慢牛趋势(平滑R2={clenow_r2:.2f})")
        if close >= bbi and bbi_slope >= 0:
            p6_score += 10
        if regime == "DEFENSIVE":
            p6_score += 12
            p6_reasons.append("当前大盘逆风，防守资产优先级抬升")
        elif regime == "SELECTIVE":
            p6_score += 5
    p6_trig = p6_score >= 68.0
    results.append({"id": "P6_DEFENSIVE_SHELTER", "triggered": p6_trig, "score": round(min(100.0, p6_score), 1), "reasons": p6_reasons})

    return results


# ---------------------------------------------------------------------------
# 4. Objective Multi-Structure Trade Plan Calculator (Entry / Stop / Targets)
# ---------------------------------------------------------------------------


def _resolve_board_regime_for_plan(symbol: str, market: str, asset_class: str = "equity") -> dict[str, Any]:
    """Import canonical `classify_cn_board_regime` with standalone fallback for isolated quant-research-desk runs."""
    try:
        from backend.decision_plan import classify_cn_board_regime

        return classify_cn_board_regime(symbol, market, asset_class)
    except Exception:
        mkt = str(market or "CN").strip().upper()
        sym_u = str(symbol or "").strip().upper()
        ac = str(asset_class or "equity").strip().lower()
        if mkt != "CN":
            return {
                "board_regime": "US_ETF" if ac == "etf" else "US",
                "sub_board": "US_ETF" if ac == "etf" else "US_EQUITY",
                "label_cn": "美股ETF" if ac == "etf" else "美股",
                "limit_pct": None,
                "chase_atr_mult": 2.5,
                "stop_min_pct": None,
                "stop_max_pct": None,
            }
        if ac == "etf" or sym_u.startswith(("51", "15", "56", "58", "16")):
            return {
                "board_regime": "CN_ETF",
                "sub_board": "CN_ETF",
                "label_cn": "A股ETF",
                "limit_pct": 20 if sym_u.startswith(("588", "159915")) else 10,
                "chase_atr_mult": 2.5,
                "stop_min_pct": None,
                "stop_max_pct": None,
            }
        if sym_u.startswith(("688", "689")):
            return {
                "board_regime": "GEM_STAR_20",
                "sub_board": "STAR_20",
                "label_cn": "科创板(20cm)",
                "limit_pct": 20,
                "chase_atr_mult": 2.6,
                "stop_min_pct": 0.045,
                "stop_max_pct": 0.125,
            }
        if sym_u.startswith(("300", "301")):
            return {
                "board_regime": "GEM_STAR_20",
                "sub_board": "CHINEXT_20",
                "label_cn": "创业板(20cm)",
                "limit_pct": 20,
                "chase_atr_mult": 2.6,
                "stop_min_pct": 0.045,
                "stop_max_pct": 0.125,
            }
        if sym_u.endswith(".BJ") or sym_u.startswith(("8", "4", "920")):
            return {
                "board_regime": "BSE_30",
                "sub_board": "BSE_30",
                "label_cn": "北交所(30cm)",
                "limit_pct": 30,
                "chase_atr_mult": 2.6,
                "stop_min_pct": 0.050,
                "stop_max_pct": 0.140,
            }
        return {
            "board_regime": "MAIN_10",
            "sub_board": "MAIN_10",
            "label_cn": "沪深主板(10cm)",
            "limit_pct": 10,
            "chase_atr_mult": 2.2,
            "stop_min_pct": 0.035,
            "stop_max_pct": 0.090,
        }


def compute_trade_plan(
    market: str,
    feat_df: pd.DataFrame,
    avwaps: dict[str, Any],
    vol_profile: dict[str, Any],
    smc: dict[str, Any],
    *,
    symbol: str = "",
    asset_class: str = "equity",
    is_intraday_bar: bool = False,
    signal_track: str = "PULLBACK_DIP",
) -> dict[str, Any]:
    """Synthesize concrete, broker-ready static EOD entry zone, breakout trigger, stop loss & targets.

    SSOT Invariants (Phase 4):
      - `ideal_buy_low` / `ideal_buy_high` are anchored strictly to confirmed EOD structure (NEVER clamped
        by `min(upper, current_price)` so WAIT_PULLBACK never collapses into `buy_zone_high == current_price`).
      - `stop_loss` is anchored strictly to confirmed prior EOD structure (`prev_eod_EMA50`, `10日波谷`,
        `AVWAP - 1.5*ATR_eod`, etc.) and NEVER drifts downward when intraday price falls.
      - `stop_loss_anchor_label` records the exact formula anchor that produced `stop_loss`.
    """
    row = feat_df.iloc[-1]
    eod_idx = -2 if (is_intraday_bar and len(feat_df) >= 2) else -1
    eod_row = feat_df.iloc[eod_idx]
    eod_df = feat_df.iloc[:-1] if (is_intraday_bar and len(feat_df) >= 2) else feat_df

    close = _f(row, "close")
    eod_close = _f(eod_row, "close", close)
    atr = _f(eod_row, "atr14", eod_close * 0.025)
    if not np.isfinite(atr) or atr <= 0:
        atr = max(eod_close * 0.025, 0.01)

    bbi = _f(eod_row, "bbi", eod_close)
    ema5 = _f(eod_row, "ema5", np.nan)
    ema10 = _f(eod_row, "ema10", np.nan)
    ema20 = _f(eod_row, "ema20", eod_close)
    ema50 = _f(eod_row, "ema50", np.nan)
    if not np.isfinite(ema5) and len(eod_df) >= 5:
        ema5 = float(eod_df["close"].astype(float).ewm(span=5, adjust=False).mean().iloc[-1])
    if not np.isfinite(ema10) and len(eod_df) >= 10:
        ema10 = float(eod_df["close"].astype(float).ewm(span=10, adjust=False).mean().iloc[-1])
    pivot20 = _f(eod_row, "pivot20", eod_close * 1.03)
    pivot60 = _f(eod_row, "pivot60", eod_close * 1.06)
    swing_low_10d = (
        float(eod_df["low"].astype(float).tail(10).min())
        if ("low" in eod_df.columns and len(eod_df) >= 5)
        else (eod_close - 2.0 * atr)
    )
    chand = _f(row, "chandelier_22", close - 2.5 * atr)
    chand_ratchet = _f(row, "chandelier_ratchet_22", chand)
    supertrend_val = _f(row, "supertrend_10_3", np.nan)
    supertrend_bull = _b(row, "supertrend_bull")
    donch_hi20 = _f(row, "donchian_hi20", np.nan)
    donch_hi55 = _f(row, "donchian_hi55", np.nan)
    donch_lo10 = _f(row, "donchian_lo10", np.nan)
    adx14 = _f(row, "adx14", np.nan)
    plus_di14 = _f(row, "plus_di14", np.nan)
    minus_di14 = _f(row, "minus_di14", np.nan)

    # 1. Gather all valid structural supports strictly from confirmed EOD close (static intraday!)
    sup_candidates: list[tuple[str, float]] = []
    for nm, val in [
        ("BBI多空线", bbi),
        ("日线EMA20", ema20),
        ("日线EMA50", ema50),
        ("60日低点AVWAP", avwaps.get("avwap_low60")),
        ("财报日AVWAP", avwaps.get("avwap_event")),
        ("90日筹码峰POC", vol_profile.get("poc")),
        ("筹码价值区下沿VAL", vol_profile.get("val")),
        ("下方密集成交HVN", vol_profile.get("support_hvn")),
        ("SMC波段前低", smc.get("last_swing_low")),
        ("MACD平台支撑", smc.get("macd_platform_support")),
    ]:
        if val is not None and np.isfinite(float(val)) and 0 < float(val) <= eod_close * 1.005:
            sup_candidates.append((nm, float(val)))
    if smc.get("bull_ob_zone"):
        ob_lo, ob_hi = smc["bull_ob_zone"]
        if ob_hi <= eod_close * 1.01:
            sup_candidates.append(("SMC看涨订单块", float(ob_hi)))
    if smc.get("bull_fvg_zone"):
        fvg_lo, fvg_hi = smc["bull_fvg_zone"]
        if fvg_hi <= eod_close * 1.01:
            sup_candidates.append(("SMC失衡区FVG", float(fvg_hi)))

    sup_candidates.sort(key=lambda x: x[1], reverse=True)
    near_sups = [x for x in sup_candidates if eod_close - 2.6 * atr <= x[1] <= eod_close * 0.998]
    if near_sups:
        sup1_name, sup1 = near_sups[0]
    elif sup_candidates:
        sup1_name, sup1 = sup_candidates[0]
    else:
        sup1_name, sup1 = "ATR动态支撑", max(0.01, eod_close - 1.2 * atr)

    deeper_sups = [x for x in sup_candidates if x[1] <= sup1 - 0.6 * atr]
    if deeper_sups:
        sup2_name, sup2 = deeper_sups[0]
    else:
        sup2_name, sup2 = "深层ATR缓冲位", max(0.01, sup1 - 1.5 * atr)

    # 2. Gather valid resistances strictly above confirmed EOD close
    res_candidates: list[tuple[str, float]] = []
    for nm, val in [
        ("20日突破临界位", pivot20),
        ("60日前高压力", pivot60),
        ("60日高点AVWAP", avwaps.get("avwap_high60")),
        ("筹码价值区上沿VAH", vol_profile.get("vah")),
        ("上方密集成交HVN", vol_profile.get("resist_hvn")),
        ("SMC波段前高", smc.get("last_swing_high")),
    ]:
        if val is not None and np.isfinite(float(val)) and float(val) >= eod_close * 1.008:
            res_candidates.append((nm, float(val)))
    res_candidates.sort(key=lambda x: x[1])

    if res_candidates:
        res1_name, res1 = res_candidates[0]
    else:
        res1_name, res1 = "2.5xATR趋势延展", eod_close + 2.5 * atr

    higher_res = [x for x in res_candidates if x[1] >= res1 + 0.8 * atr]
    if higher_res:
        res2_name, res2 = higher_res[0]
    else:
        res2_name, res2 = "4.0xATR主升延展", max(res1 + 1.5 * atr, eod_close + 4.0 * atr)

    # 3. Decoupled Static Buy Zone (NEVER clamped by intraday `min(close, ...)`!)
    board_info = _resolve_board_regime_for_plan(symbol, market, asset_class)
    chase_atr_mult = float(board_info["chase_atr_mult"])
    stop_min_pct = board_info.get("stop_min_pct")
    stop_max_pct = board_info.get("stop_max_pct")
    is_track_a = str(signal_track or "").upper() == "RIGHT_SIDE_LEADER"
    chase_redline = (ema10 + chase_atr_mult * atr) if np.isfinite(ema10) else (ema20 + (chase_atr_mult + 0.5) * atr)
    if is_track_a:
        e10_v = ema10 if np.isfinite(ema10) else ema20
        e5_v = ema5 if np.isfinite(ema5) else max(e10_v, eod_close * 0.995)
        ideal_low = max(0.01, e10_v - 0.25 * atr)
        ideal_high = min(chase_redline * 0.99, max(e5_v + 0.25 * atr, pivot20 * 1.01 if np.isfinite(pivot20) else e5_v + 0.25 * atr))
        if ideal_high <= ideal_low:
            ideal_high = ideal_low + 0.45 * atr
        buy_zone_anchor_label = "EMA5/EMA10强势承接带"
    else:
        ideal_low = max(0.01, sup1 - 0.20 * atr)
        ideal_high = sup1 + 0.35 * atr
        buy_zone_anchor_label = f"{sup1_name}结构买区"
    ideal_mid = 0.5 * (ideal_low + ideal_high)

    breakout_trigger = max(pivot20 * 1.002, ideal_high * 1.005) if np.isfinite(pivot20) else ideal_high * 1.01
    chase_limit = max(chase_redline, ideal_high * 1.015)

    # 4. Static Daily Structural Stop-Loss (anchored to confirmed EOD bar; NEVER drops with intraday close!)
    nd = 2 if market == "US" or close >= 10 else 3
    av_ref = avwaps.get("avwap_event") or avwaps.get("avwap_low60")
    stop_cands: list[tuple[str, float]] = []
    if np.isfinite(ema50) and ema50 > 0:
        stop_cands.append(("日线EMA50", float(ema50)))
    if np.isfinite(swing_low_10d) and swing_low_10d > 0:
        stop_cands.append(("10日波谷", float(swing_low_10d)))
    if av_ref is not None and np.isfinite(float(av_ref)) and float(av_ref) > 0:
        stop_cands.append(("AVWAP-1.5ATR", max(0.01, float(av_ref) - 1.5 * atr)))
    if is_track_a and np.isfinite(ema20) and ema20 > 0:
        stop_cands.append(("日线EMA20-1.0ATR", max(0.01, float(ema20) - 1.0 * atr)))

    if stop_min_pct is not None and stop_max_pct is not None:
        # Board-adaptive CN equity structural stop width band: MAIN_10 [3.5%, 9.0%] vs GEM_STAR_20 [4.5%, 12.5%]
        # Enforce >= 1.35 * ATR_eod anti-whipsaw noise floor (clamped inside board band) so low-vol blue chips
        # keep tight stops while high-beta Main-Board tech leaders avoid 3.5%-floor whipsaws & over-sizing.
        scale = float(10 ** nd)
        pct_floor = max(0.01, math.ceil(ideal_mid * (1.0 - float(stop_max_pct)) * scale) / scale)
        pct_ceil = max(pct_floor, math.floor(ideal_mid * (1.0 - float(stop_min_pct)) * scale) / scale)
        atr_ref = min(ideal_mid, eod_close) if eod_close > 0 else ideal_mid
        atr_ceil = max(0.01, math.floor((atr_ref - 1.35 * atr) * scale) / scale)
        ideal_low_ceil = math.floor((ideal_low * 0.992) * scale) / scale
        max_stop_ceil = max(pct_floor, min(pct_ceil, atr_ceil, ideal_low_ceil))
        # Cap excessive ATR distance (<= 2.8*ATR_eod) so low-vol blue chips never grab a 4.5xATR distant stop
        atr_floor = max(0.01, math.ceil((ideal_mid - 2.8 * atr) * scale) / scale)
        min_stop_floor = max(pct_floor, min(max_stop_ceil, atr_floor))
        in_band_stops = [(nm, v) for nm, v in stop_cands if min_stop_floor <= v <= max_stop_ceil]
        if in_band_stops:
            in_band_stops.sort(key=lambda x: x[1], reverse=True)
            stop_loss_anchor_label, stop_loss = in_band_stops[0]
        else:
            raw_fb = max(0.01, sup1 - 0.85 * atr)
            if raw_fb < min_stop_floor:
                stop_loss = min_stop_floor
                stop_loss_anchor_label = f"{sup1_name}·{board_info['label_cn']}止损上限({float(stop_max_pct)*100:.1f}%)"
            elif raw_fb > max_stop_ceil:
                stop_loss = max_stop_ceil
                if atr_ceil <= pct_ceil + 1e-9 and atr_ceil <= ideal_low_ceil + 1e-9 and max_stop_ceil > pct_floor + 1e-9:
                    stop_loss_anchor_label = f"{sup1_name}·1.35ATR防洗盘"
                elif max_stop_ceil <= pct_floor + 1e-9:
                    stop_loss_anchor_label = f"{sup1_name}·{board_info['label_cn']}止损上限({float(stop_max_pct)*100:.1f}%)"
                else:
                    stop_loss_anchor_label = f"{sup1_name}·{board_info['label_cn']}最小缓冲({float(stop_min_pct)*100:.1f}%)"
            else:
                stop_loss = raw_fb
                stop_loss_anchor_label = f"{sup1_name}-0.85ATR"
        stop_loss = min(pct_ceil, max(pct_floor, round(stop_loss, nd)))
    else:
        is_low_vol_etf = str(asset_class or "equity").lower() == "etf" and eod_close > 0 and (atr / eod_close) < 0.004
        min_stop_floor = max(0.01, ideal_mid - 2.8 * atr)
        max_stop_ceil = min(
            ideal_mid - (0.6 * atr if is_low_vol_etf else 1.1 * atr),
            ideal_low * (0.992 if is_low_vol_etf else 0.985),
        )

        in_band_stops = [(nm, v) for nm, v in stop_cands if min_stop_floor <= v <= max_stop_ceil]
        if in_band_stops:
            in_band_stops.sort(key=lambda x: x[1], reverse=True)
            stop_loss_anchor_label, stop_loss = in_band_stops[0]
        else:
            below_ceil = [(nm, v) for nm, v in stop_cands if max(0.01, ideal_mid - 3.5 * atr) <= v <= max_stop_ceil]
            if below_ceil:
                below_ceil.sort(key=lambda x: x[1], reverse=True)
                stop_loss_anchor_label, stop_loss = below_ceil[0]
            else:
                stop_loss = max(0.01, min(max_stop_ceil, sup1 - 0.85 * atr))
                stop_loss_anchor_label = f"{sup1_name}-0.85ATR"

    risk_now = max(close - stop_loss, 0.01)
    risk_ideal = max(ideal_mid - stop_loss, 0.01)

    # Take profit T1 & T2: HONEST structural resistances (never invent fake 3.0R under resistance!)
    # For Track A blue-sky right-side leaders with clear overhead, use trend momentum targets (+2.5*ATR / +4.0*ATR).
    ov_supply_tp = float(vol_profile.get("overhead_supply_pct") or 0.0)
    dist_hi252_tp = _f(row, "dist_high252", np.nan)
    is_etf_tp = str(asset_class or "equity").lower() == "etf"
    is_true_blue_sky = (not res_candidates) or (
        ov_supply_tp <= 0.15 and np.isfinite(dist_hi252_tp) and dist_hi252_tp >= -0.03
    )
    # Track A right-side leader sitting near immediate breakout pivot with light overhead (<25%):
    # do NOT treat the immediate breakout pivot itself as a hard T1 resistance ceiling!
    is_track_a_clear_breakout = (
        is_track_a
        and not is_etf_tp
        and ov_supply_tp < 0.25
        and (not res_candidates or res1 <= eod_close + 1.2 * atr)
    )

    if res_candidates and not is_true_blue_sky and not is_track_a_clear_breakout:
        t1 = res1
        t1_label = f"结构阻力·{res1_name}"
        if higher_res:
            t2 = res2
            t2_label = f"上层阻力·{res2_name}"
            t2_is_structural = True
        else:
            ext_mult = 1.0 if is_etf_tp else 1.2
            rr_cap = 1.75 if is_etf_tp else 2.2
            t2 = min(res1 + ext_mult * atr, max(res1 * 1.012, eod_close + rr_cap * max(eod_close - stop_loss, 0.01)))
            t2_label = f"阻力突破延展({res1_name}上方{ext_mult:.1f}xATR)"
            t2_is_structural = False
    elif is_etf_tp:
        t1 = eod_close + 1.25 * max(eod_close - stop_loss, 0.01)
        t1_label = "ETF顺势目标T1(1.25R)"
        t2 = min(eod_close + 1.85 * max(eod_close - stop_loss, 0.01), eod_close + 2.8 * atr)
        t2 = max(t2, t1 + 0.35 * max(eod_close - stop_loss, 0.01))
        t2_label = "ETF稳健蓝海目标(封顶1.85R)"
        t2_is_structural = True
    elif is_track_a or is_true_blue_sky:
        # Blue-sky right-side leader: dynamic trend momentum targets (+2.5*ATR / +4.0*ATR from entry anchor)
        entry_anchor_tp = max(eod_close, ideal_mid)
        t1 = entry_anchor_tp + 2.5 * atr
        t1_label = "主升动量目标T1(2.5xATR)"
        t2 = entry_anchor_tp + 4.0 * atr
        t2_label = "主升趋势延展T2(4.0xATR·上方无明显套牢)"
        t2_is_structural = True
    else:
        t1 = eod_close + 1.8 * max(eod_close - stop_loss, 0.01)
        t1_label = "1.8R蓝海顺势目标"
        t2 = max(t1 + 1.0 * max(eod_close - stop_loss, 0.01), eod_close + 3.0 * max(eod_close - stop_loss, 0.01))
        t2_label = "3.0R蓝海主升目标(上方无明显套牢阻力)"
        t2_is_structural = True

    real_resist1_rr = (res1 - close) / risk_now if res_candidates else ((t1 - close) / risk_now)
    rr_now = (t2 - close) / risk_now
    rr_ideal = (t2 - ideal_mid) / risk_ideal
    stop_pct_now = max(0.0, (close - stop_loss) / close * 100.0) if close > 0 else 0.0
    stop_width_pct = max(0.0, (ideal_mid - stop_loss) / ideal_mid * 100.0) if ideal_mid > 0 else stop_pct_now
    dist_to_ideal_pct = (close - ideal_high) / close * 100.0 if close > 0 else 0.0

    return {
        "price": round(close, nd),
        "eod_close": round(eod_close, nd),
        "atr14": round(atr, nd),
        "atr14_eod": round(atr, nd),
        "atr_pct": round(atr / close * 100.0, 2) if close > 0 else 0.0,
        "board_regime": board_info["board_regime"],
        "sub_board": board_info["sub_board"],
        "limit_pct": board_info["limit_pct"],
        "chase_atr_mult": chase_atr_mult,
        "stop_band_pct": (
            [round(float(stop_min_pct) * 100.0, 1), round(float(stop_max_pct) * 100.0, 1)]
            if (stop_min_pct is not None and stop_max_pct is not None)
            else None
        ),
        "stop_width_pct": round(stop_width_pct, 2),
        "is_intraday_anchored": bool(is_intraday_bar and len(feat_df) >= 2),
        "support_1": round(sup1, nd),
        "support_1_label": sup1_name,
        "support_2": round(sup2, nd),
        "support_2_label": sup2_name,
        "resist_1": round(res1, nd),
        "resist_1_label": res1_name,
        "resist_2": round(res2, nd),
        "resist_2_label": res2_name,
        "ideal_buy_low": round(ideal_low, nd),
        "ideal_buy_high": round(ideal_high, nd),
        "buy_zone_anchor_label": buy_zone_anchor_label,
        "breakout_trigger": round(breakout_trigger, nd),
        "chase_limit": round(chase_limit, nd),
        "chase_redline": round(chase_redline, nd),
        "stop_loss": round(stop_loss, nd),
        "stop_loss_anchor_label": stop_loss_anchor_label,
        "stop_pct_from_now": round(stop_pct_now, 2),
        "chandelier_trail": round(max(0.01, chand), nd) if np.isfinite(chand) else None,
        "chandelier_ratchet": round(max(0.01, chand_ratchet), nd) if np.isfinite(chand_ratchet) else None,
        "supertrend_stop": round(max(0.01, supertrend_val), nd) if np.isfinite(supertrend_val) else None,
        "supertrend_bull": bool(supertrend_bull),
        "donchian_hi20": round(donch_hi20, nd) if np.isfinite(donch_hi20) else None,
        "donchian_hi55": round(donch_hi55, nd) if np.isfinite(donch_hi55) else None,
        "donchian_lo10": round(donch_lo10, nd) if np.isfinite(donch_lo10) else None,
        "z_avwap_low60": avwaps.get("z_avwap_low60"),
        "avwap_sweet_spot": bool(avwaps.get("avwap_sweet_spot", False)),
        "avwap_overheat": bool(avwaps.get("avwap_overheat", False)),
        "adx14": round(adx14, 1) if np.isfinite(adx14) else None,
        "plus_di14": round(plus_di14, 1) if np.isfinite(plus_di14) else None,
        "minus_di14": round(minus_di14, 1) if np.isfinite(minus_di14) else None,
        "target_1": round(t1, nd),
        "target_1_label": t1_label,
        "target_2": round(t2, nd),
        "target_2_label": t2_label,
        "t2_is_structural": t2_is_structural,
        "real_resist1_rr": round(real_resist1_rr, 2),
        "rr_now": round(rr_now, 2),
        "rr_ideal": round(rr_ideal, 2),
        "dist_above_ideal_pct": round(max(0.0, dist_to_ideal_pct), 2),
    }


def validate_trade_plan_invariants(
    action: str,
    trade_plan: dict[str, Any] | None,
    *,
    live_price: float | None = None,
) -> dict[str, Any]:
    """Verify strict price ordering for an executable trade plan without relaxing chase_limit.

    Enforces:
      - stop_loss < planned_entry <= chase_limit (when chase_limit present)
      - planned_entry < target_1 <= target_2
      - live_price <= chase_limit (when live_price supplied for actionable entry)
    """
    tp = trade_plan if isinstance(trade_plan, dict) else {}
    act = str(action or "").strip().upper()

    def _pos(val: Any) -> float | None:
        try:
            f = float(val)
            return f if (np.isfinite(f) and f > 0.0) else None
        except (TypeError, ValueError):
            return None

    ref_px = _pos(tp.get("price"))
    trig_px = _pos(tp.get("breakout_trigger"))
    chase_lim = _pos(tp.get("chase_limit"))
    stop_px = _pos(tp.get("stop_loss"))
    t1_px = _pos(tp.get("target_1"))
    t2_px = _pos(tp.get("target_2"))
    live_px = _pos(live_price)

    if act == "BUY_BREAKOUT":
        entry_px = trig_px if trig_px is not None else ref_px
        entry_basis = "breakout_trigger" if trig_px is not None else "reference_price_fallback"
    else:
        entry_px = ref_px
        entry_basis = "reference_price"

    violations: list[str] = []
    if entry_px is None:
        violations.append("MISSING_PLANNED_ENTRY")
    if stop_px is None:
        violations.append("MISSING_STOP_LOSS")
    if entry_px is not None and stop_px is not None and stop_px >= entry_px - 1e-9:
        violations.append(f"STOP_NOT_BELOW_ENTRY({stop_px}>={entry_px})")
    if act in {"BUY_BREAKOUT", "BUY_NOW"} and entry_px is not None and chase_lim is not None:
        if entry_px > chase_lim + 1e-9:
            violations.append(f"ENTRY_EXCEEDS_CHASE_LIMIT({entry_px}>{chase_lim})")
    if act in {"BUY_BREAKOUT", "BUY_NOW"} and live_px is not None and chase_lim is not None:
        if live_px > chase_lim + 1e-9:
            violations.append(f"LIVE_GAP_EXCEEDS_CHASE_LIMIT({live_px}>{chase_lim})")
    if entry_px is not None and t1_px is not None and t1_px <= entry_px + 1e-9:
        violations.append(f"TARGET1_NOT_ABOVE_ENTRY({t1_px}<={entry_px})")
    if t1_px is not None and t2_px is not None and t2_px < t1_px - 1e-9:
        violations.append(f"TARGET2_BELOW_TARGET1({t2_px}<{t1_px})")
    elif entry_px is not None and t2_px is not None and t2_px <= entry_px + 1e-9:
        violations.append(f"TARGET2_NOT_ABOVE_ENTRY({t2_px}<={entry_px})")

    return {
        "valid": len(violations) == 0,
        "action": act,
        "reference_price": ref_px,
        "planned_entry": entry_px,
        "entry_basis": entry_basis,
        "chase_limit": chase_lim,
        "stop_loss": stop_px,
        "target_1": t1_px,
        "target_2": t2_px,
        "live_price": live_px,
        "violations": violations,
    }


# ---------------------------------------------------------------------------
# 5. Master Stock Fusion Evaluator (Used by both `scan_picks` and `ask_stock`)
# ---------------------------------------------------------------------------


def evaluate_stock_fusion(
    market: str,
    symbol: str,
    name: str,
    asset_class: str,
    cluster: str,
    df_1d: pd.DataFrame,
    bench_df: pd.DataFrame | None,
    rrg: dict[str, Any],
    fund: dict[str, Any],
    regime_info: dict[str, Any],
    df_1h: pd.DataFrame | None = None,
    calibration: dict[str, Any] | None = None,
    leveraged: bool = False,
    event_calendar: dict[str, Any] | None = None,
    is_otc: bool | None = None,
    exchange: str = "",
) -> dict[str, Any]:
    """Full institutional + tactical diagnosis for a single stock/ETF."""
    if df_1d is None or len(df_1d) < 60:
        return {
            "symbol": symbol,
            "name": name,
            "market": market,
            "action": "NO_BUY",
            "action_label": ACTION_LABELS["NO_BUY"],
            "fusion_score": 0.0,
            "error": "INSUFFICIENT_HISTORY(<60 bars)",
        }

    # Align benchmark series on date_str
    bench_series = None
    if bench_df is not None and not bench_df.empty and "date_str" in df_1d.columns and "date_str" in bench_df.columns:
        bmap = bench_df.set_index("date_str")["close"]
        bench_series = df_1d["date_str"].map(bmap)

    feat_df = build_symbol_feature_frame(df_1d, bench_close=bench_series)
    row = feat_df.iloc[-1]
    as_of_date = str(df_1d["date_str"].iloc[-1]) if "date_str" in df_1d.columns else "LATEST"

    ev_date = fund.get("last_earnings_date") or fund.get("last_report_date")
    avwaps = compute_event_avwaps(df_1d, last_event_date=ev_date)
    vol_profile = compute_volume_profile(df_1d, lookback=90)
    smc = compute_smc_and_structure(df_1d)
    stage = classify_market_stage(row, smc)
    fund_eval = score_fundamentals(
        market,
        asset_class,
        fund,
        as_of_date,
        etf_row=row if asset_class == "etf" else None,
        cluster=cluster,
    )
    pead_sue_car = (
        compute_pead_sue_and_car(
            df_1d,
            reported_eps=fund.get("reported_eps"),
            eps_estimate=fund.get("eps_estimate"),
            event_date=ev_date,
            eps_yoy_diff=fund.get("eps_yoy_diff"),
            bench_df=bench_df,
        )
        if asset_class != "etf" and ev_date
        else {"sue_price": None, "sue_source": "UNAVAILABLE", "car_m1_p1_pct": None, "pead_sue_car_pass": False}
    )
    fund_eval["pead_sue_car"] = pead_sue_car
    if pead_sue_car.get("pead_sue_car_pass") and ev_date:
        try:
            d_ev = (pd.Timestamp(as_of_date) - pd.Timestamp(ev_date)).days
        except Exception:
            d_ev = 999
        if 0 <= d_ev <= P3_US_PEAD_WINDOW_DAYS:
            fund_eval["recent_pead"] = True
    ann_vol20 = _f(row, "ann_vol20", np.nan)
    monthly_lev_drag_pct = None
    if leveraged:
        fund_eval["grade"] = "LEV_ETF"
        fund_eval["grade_cn"] = FUND_GRADE_CN["LEV_ETF"]
        if np.isfinite(ann_vol20) and ann_vol20 > 0:
            # Approximate monthly volatility decay for 3x/2x daily-rebalanced leveraged ETF: 0.5 * L*(L-1) * sigma_daily^2 * 21
            daily_var = (ann_vol20 ** 2) / 252.0
            # Estimate underlying daily vol as ~ann_vol20 / 2.5 when exact L isn't stored
            est_drag = 0.5 * 2.0 * daily_var * 21.0 * 100.0
            monthly_lev_drag_pct = round(min(est_drag, 25.0), 1)
            fund_eval["notes"] = [
                f"杠杆ETF/ETN（年化波动{ann_vol20*100:.0f}%，估算月度再平衡损耗约{monthly_lev_drag_pct}%，仅限短线纪律博弈）"
            ]
        else:
            fund_eval["notes"] = ["杠杆ETF/ETN（无单票财报雷，但存在日内再平衡波动损耗与跳空风险）"]
    veto = evaluate_veto_gates(
        market,
        symbol,
        name,
        row,
        asset_class=asset_class,
        is_otc=is_otc,
        exchange=exchange,
    )
    regime = regime_info.get("regime", "SELECTIVE")

    playbooks = evaluate_playbooks(
        market=market,
        symbol=symbol,
        asset_class=asset_class,
        feat_df=feat_df,
        avwaps=avwaps,
        vol_profile=vol_profile,
        smc=smc,
        rrg=rrg,
        fund_eval=fund_eval,
        veto=veto,
        regime=regime,
        stage=stage,
    )

    # Empirical calibration multiplier (downweights any playbook weak in real 8Y history)
    cal_root = calibration or {}
    cal_map = cal_root.get("playbooks", {}).get(market, {})
    cal_audit = cal_root.get("verifier_audit") or {}
    cal_rule_ver = str(cal_root.get("rule_version") or "LEGACY_UNVERSIONED")
    offensive_pbs = [p for p in playbooks if p["id"] != "P6_DEFENSIVE_SHELTER"]
    defensive_pb = next(p for p in playbooks if p["id"] == "P6_DEFENSIVE_SHELTER")

    weighted_scores: list[tuple[str, float]] = []
    triggered_ids: list[str] = []
    for p in offensive_pbs:
        raw_edge = dict(cal_map.get(p["id"], {}) or {})
        raw_mult = float(raw_edge.get("weight_multiplier", 1.0))
        v_status = str(raw_edge.get("verification_status") or cal_audit.get("status") or "UNVERIFIED").upper()
        expected_rv = P3_RULE_VERSION if p["id"] == "P3_PEAD_QUALITY" else PLAYBOOK_RULES_VERSION
        edge_rv = str(raw_edge.get("rule_version") or cal_rule_ver)
        if edge_rv != expected_rv and v_status == "VERIFIED":
            v_status = "UNVERIFIED"
        mean_alpha = raw_edge.get("mean_alpha_20d_pct")
        try:
            alpha_pos = mean_alpha is not None and np.isfinite(float(mean_alpha)) and float(mean_alpha) > 0.0
        except (TypeError, ValueError):
            alpha_pos = False
        trades_cnt = int(raw_edge.get("trades") or 0)
        cal_ts = str(cal_root.get("calibrated_at_utc8") or raw_edge.get("calibrated_at_utc8") or "").strip()
        eligible_for_boost = (
            v_status == "VERIFIED"
            and edge_rv == expected_rv
            and alpha_pos
            and trades_cnt >= 30
            and bool(cal_ts)
        )
        # Never allow unverified, stale-version, or non-positive-alpha playbooks to inflate live scores (> 1.0x)
        mult = raw_mult if (raw_mult <= 1.0 or eligible_for_boost) else 1.0
        adj = p["score"] * mult
        p["calibrated_score"] = round(adj, 1)
        if raw_edge:
            raw_edge.setdefault("rule_version", p.get("rule_version") or cal_rule_ver)
            raw_edge.setdefault("pf_definition", PF_DEFINITION_CN)
            raw_edge["verification_status"] = v_status
            raw_edge["verification_label"] = "已独立审定通过" if v_status == "VERIFIED" else "未验证"
            raw_edge["raw_weight_multiplier"] = raw_mult
            raw_edge["effective_weight_multiplier"] = round(mult, 4)
            raw_edge["boost_eligible"] = eligible_for_boost
        p["historical_edge"] = raw_edge
        weighted_scores.append((p["id"], adj))
        if p["triggered"]:
            triggered_ids.append(p["id"])
    defensive_pb["calibrated_score"] = defensive_pb["score"]
    defensive_pb["historical_edge"] = {}

    weighted_scores.sort(key=lambda x: x[1], reverse=True)
    top_pb_score = weighted_scores[0][1] if weighted_scores else 0.0
    second_pb_score = weighted_scores[1][1] if len(weighted_scores) >= 2 else 0.0

    # Empirical consensus bonus: CN 2+ playbook consensus shows +1.02% 20d alpha,
    # whereas US CONSENSUS_2PLUS showed -0.43% 20d alpha vs SPY in 8Y history (only reward US when P4/P5 confirms).
    consensus_bonus = 0.0
    if str(market).upper() == "CN":
        if len(triggered_ids) >= 3:
            consensus_bonus = 7.0
        elif len(triggered_ids) == 2:
            consensus_bonus = 4.0
    else:
        has_us_edge_pb = any(pid in triggered_ids for pid in ("P4_LIQUIDITY_SWEEP", "P5_RRG_IGNITION"))
        if len(triggered_ids) >= 2 and has_us_edge_pb:
            consensus_bonus = 2.0

    # Base trend & quality floor so even non-triggered stocks in `ask_stock` get an accurate 0-100 read
    close = _f(row, "close")
    bbi = _f(row, "bbi")
    ema50 = _f(row, "ema50")
    resid_ir = _f(row, "resid_ir60", 0.0)
    clenow_r2 = _f(row, "clenow_r2", 0.0)
    cmf20 = _f(row, "cmf20", 0.0)
    base_health = 35.0
    if np.isfinite(bbi) and close > bbi:
        base_health += 8
    if np.isfinite(ema50) and close > ema50:
        base_health += 10
    if resid_ir > 0.5:
        base_health += 7
    base_health = 0.7 * base_health + 0.3 * fund_eval["score"]

    # Quality tie-breaker: US keeps institutional momentum; CN uses empirically positive-IC low vol_heat & RRG!
    vol_heat_now = _f(row, "vol_heat_20_120", 1.0)
    if str(market).upper() == "CN":
        heat_adj = 4.0 if vol_heat_now <= 0.95 else (1.5 if vol_heat_now <= 1.25 else (-4.5 if vol_heat_now >= 1.75 else 0.0))
        if vol_heat_now >= 2.25:
            heat_adj = -8.0
        inst_bonus = (
            heat_adj
            + float(np.clip(cmf20, -0.2, 0.3)) * 8.0
            + (3.5 if rrg.get("quadrant") == "LEADING" else (2.0 if rrg.get("quadrant") == "IMPROVING" else -2.5))
        )
    else:
        inst_bonus = (
            float(np.clip(resid_ir, -1.0, 2.5)) * 2.4
            + float(np.clip(clenow_r2, 0.0, 1.0)) * 5.0
            + float(np.clip(cmf20, -0.2, 0.3)) * 12.0
            + (3.0 if rrg.get("quadrant") == "LEADING" else (1.5 if rrg.get("quadrant") == "IMPROVING" else -1.5))
        )

    if top_pb_score > 0:
        raw_fusion = 0.52 * min(top_pb_score, 95.0) + 0.14 * min(second_pb_score, 90.0) + 0.18 * fund_eval["score"] + consensus_bonus + inst_bonus
        fusion_score = raw_fusion
    else:
        fusion_score = base_health

    # Apply stage, institutional leadership, overhead supply & regime adjustments
    stage_code = stage["code"]
    rs_new_high_60 = _b(row, "rs_new_high_60")
    rs_line_pos60 = _f(row, "rs_line_pos60", np.nan)
    down_res = _f(row, "down_mkt_resilience", np.nan)
    tight_close_5d = _f(row, "tight_close_5d", np.nan)
    dist_high252 = _f(row, "dist_high252", np.nan)
    ov_supply = float(vol_profile.get("overhead_supply_pct") or 0.0)
    vol_ratio20_now = _f(row, "vol_ratio20", 1.0)

    if regime == "DEFENSIVE" and not defensive_pb["triggered"]:
        fusion_score -= 12.0
    elif regime == "RISK_ON":
        fusion_score += 2.5

    if stage_code == "STAGE_2_UPTREND":
        fusion_score += 3.0
        if rs_new_high_60:
            fusion_score += 2.5
        if np.isfinite(down_res) and down_res >= 0.004:
            fusion_score += 2.0
    elif stage_code == "STAGE_3_TOP":
        fusion_score -= 6.0
    elif stage_code == "STAGE_4_DOWNTREND":
        fusion_score -= 10.0

    if ov_supply >= 0.72 and vol_ratio20_now < 1.5:
        fusion_score -= 5.0

    # Penalize bearish swing structure
    structure = smc.get("structure", "RANGE_CONSOLIDATION")
    if structure in {"BEAR_BOS", "BEAR_LH_LL"}:
        fusion_score -= 14.0

    # Apply hard veto penalties
    if veto["blacklist_veto"]:
        fusion_score = 0.0
    elif veto["ice_veto"]:
        fusion_score = min(fusion_score - 25.0, 38.0)

    fusion_score = round(float(np.clip(fusion_score, 0.0, 99.0)), 1)

    # Trade plan prices (static EOD buy zone & structural stop loss!)
    is_intra_eval = bool((regime_info or {}).get("is_intraday_bar", False))
    plan_track = "RIGHT_SIDE_LEADER" if (
        stage_code == "STAGE_2_UPTREND"
        and ov_supply < 0.30
        and np.isfinite(dist_high252)
        and dist_high252 >= -0.20
        and _f(row, "ret_60d", -1.0) > 0.0
    ) else "PULLBACK_DIP"
    plan = compute_trade_plan(
        market,
        feat_df,
        avwaps,
        vol_profile,
        smc,
        symbol=symbol,
        asset_class=asset_class,
        is_intraday_bar=is_intra_eval,
        signal_track=plan_track,
    )

    # Optional 1h multi-timeframe alignment (when available in `ask_stock`)
    mtf_1h = None
    if df_1h is not None and len(df_1h) >= 30:
        c1h = df_1h["close"].astype(float)
        bbi1h = float(compute_bbi(c1h).iloc[-1])
        d1h, e1h, h1h = compute_macd(c1h, 5, 15, 5)
        px1h = float(c1h.iloc[-1])
        above_1h = px1h >= bbi1h
        macd_1h_bull = float(d1h.iloc[-1]) >= float(e1h.iloc[-1])
        mtf_1h = {
            "close": round(px1h, 2),
            "bbi_1h": round(bbi1h, 2),
            "above_bbi_1h": above_1h,
            "macd_1h_bull": macd_1h_bull,
            "aligned": bool(above_1h and macd_1h_bull),
            "weak": bool((not above_1h) and (not macd_1h_bull)),
            "summary": ("1H多头共振(站上1H-BBI且MACD偏多)" if (above_1h and macd_1h_bull) else ("1H短线回踩/偏弱(跌破1H-BBI)" if not above_1h else "1H偏强震荡")),
        }

    # Upcoming Earnings Event Risk (when event_calendar provided)
    ev_cal = event_calendar or {}
    next_ed = ev_cal.get("next_earnings_date")
    days_to_ed = ev_cal.get("days_to_earnings")
    try:
        days_to_ed = int(days_to_ed) if days_to_ed is not None else None
    except (TypeError, ValueError):
        days_to_ed = None
    imminent_earnings = bool(asset_class != "etf" and days_to_ed is not None and 0 <= days_to_ed <= 5)
    event_risk = {
        "imminent_earnings": imminent_earnings,
        "next_earnings_date": next_ed,
        "days_to_earnings": days_to_ed,
    }

    # Determine final Action Verdict (strict regime-adaptive, stage-aware & supply-aware bar)
    bear_trend = (
        structure in {"BEAR_BOS", "BEAR_LH_LL"}
        and np.isfinite(ema50)
        and close < ema50
        and np.isfinite(bbi)
        and close < bbi
    )
    bear_struct_block = structure in {"BEAR_BOS", "BEAR_LH_LL"} and ("P4_LIQUIDITY_SWEEP" not in triggered_ids)
    stage4_block = (stage_code == "STAGE_4_DOWNTREND") and ("P4_LIQUIDITY_SWEEP" not in triggered_ids)
    heavy_overhead_block = (ov_supply >= 0.75) and (vol_ratio20_now < 1.65)
    extended_above_chase = close > plan["chase_limit"]
    near_breakout_pivot = (-0.03 <= _f(row, "dist_pivot20", -0.1) < 0.0) and ("P1_VCP_BREAKOUT" in triggered_ids)

    # Regime-adaptive & fundamental-aware minimum score & consensus bar
    if regime == "DEFENSIVE":
        min_buy_score = 73.0
        min_pb_needed = 2
    elif regime == "SELECTIVE":
        min_buy_score = 68.0
        min_pb_needed = 1
    else:
        min_buy_score = 64.0
        min_pb_needed = 1
    if fund_eval["grade"] == "D":
        min_buy_score += 6.0

    if veto["blacklist_veto"]:
        action = "AVOID_EXIT"
    elif bear_trend or (veto["ice_veto"] and close < bbi):
        action = "AVOID_EXIT"
    elif veto["ice_veto"]:
        action = "NO_BUY"
    elif veto.get("supply_fade_warn"):
        action = "WAIT_PULLBACK" if (fusion_score >= 60.0 or len(triggered_ids) >= 1) else "NO_BUY"
    elif veto["overheat_brake"] or extended_above_chase:
        action = "WAIT_PULLBACK" if (fusion_score >= 60.0 or len(triggered_ids) >= 1) else "HOLD_TRIM"
    elif (
        not bear_struct_block
        and not stage4_block
        and len(triggered_ids) >= min_pb_needed
        and fusion_score >= min_buy_score
    ):
        if heavy_overhead_block:
            action = "WAIT_PULLBACK" if plan["rr_ideal"] >= 1.9 else "NO_BUY"
        elif near_breakout_pivot and float(plan.get("rr_now") or 0.0) >= 1.2:
            action = "BUY_BREAKOUT"
        elif plan["rr_now"] >= 1.85:
            action = "BUY_NOW"
        elif plan["rr_ideal"] >= 2.0:
            action = "WAIT_PULLBACK"
        else:
            action = "NO_BUY"
    elif defensive_pb["triggered"] and regime in {"DEFENSIVE", "SELECTIVE"} and plan["rr_now"] >= 1.4:
        action = "BUY_NOW"
        triggered_ids.append("P6_DEFENSIVE_SHELTER")
        fusion_score = max(fusion_score, defensive_pb["score"])
    elif not bear_struct_block and not stage4_block and fusion_score >= 58.0 and plan["rr_ideal"] >= 2.0 and np.isfinite(ema50) and close > ema50:
        action = "WAIT_PULLBACK"
    else:
        action = "NO_BUY"

    # Breakout plan consistency: when action is BUY_BREAKOUT, planned entry is breakout_trigger
    # (pivot20 * 1.002), so pivot20 itself is the trigger rather than Target 1. Re-anchor T1/T2
    # strictly above breakout_trigger using post-breakout structural resistances (or honest
    # supply-aware ATR extension when breaking a local multi-week high) without inflating 3R.
    if action == "BUY_BREAKOUT":
        bo_trig = float(plan.get("breakout_trigger") or 0.0)
        bo_t1 = float(plan.get("target_1") or 0.0)
        bo_t2 = float(plan.get("target_2") or 0.0)
        bo_stop = float(plan.get("stop_loss") or 0.0)
        bo_atr = max(float(plan.get("atr14") or 0.0), close * 0.008)
        if bo_trig > 0.0 and bo_t1 <= bo_trig + 1e-9:
            nd_bo = 2 if market == "US" or close >= 10 else 3
            min_tick = 10.0 ** (-nd_bo)
            pivot60_bo = _f(row, "pivot60", np.nan)
            post_res_cands: list[tuple[str, float]] = []
            for nm_r, val_r in [
                ("60日前高压力", pivot60_bo),
                ("60日高点AVWAP", avwaps.get("avwap_high60")),
                ("筹码价值区上沿VAH", vol_profile.get("vah")),
                ("上方密集成交HVN", vol_profile.get("resist_hvn")),
                ("SMC波段前高", smc.get("last_swing_high")),
            ]:
                if val_r is not None and np.isfinite(float(val_r)) and float(val_r) >= bo_trig * 1.008:
                    post_res_cands.append((nm_r, float(val_r)))
            post_res_cands.sort(key=lambda x: x[1])

            risk_bo = max(bo_trig - bo_stop, 0.01)
            is_etf_bo = str(asset_class or "equity").lower() == "etf"
            if post_res_cands:
                r1_nm, new_t1 = post_res_cands[0]
                new_t1_lbl = f"突破后阻力·{r1_nm}"
                higher_post = [x for x in post_res_cands if x[1] >= new_t1 + 0.8 * bo_atr]
                if higher_post:
                    r2_nm, new_t2 = higher_post[0]
                    new_t2_lbl = f"突破上层阻力·{r2_nm}"
                    new_t2_struct = True
                else:
                    ext_m = 1.0 if is_etf_bo else 1.2
                    rr_c = 1.75 if is_etf_bo else 2.2
                    new_t2 = max(
                        new_t1,
                        min(new_t1 + ext_m * bo_atr, max(new_t1 * 1.012, bo_trig + rr_c * risk_bo)),
                    )
                    new_t2_lbl = f"突破后延展({r1_nm}上方{ext_m:.1f}xATR)"
                    new_t2_struct = False
            elif is_etf_bo:
                new_t1 = max(bo_trig + min(1.0 * bo_atr, 1.1 * risk_bo), bo_trig + min_tick)
                new_t2 = max(bo_t2, new_t1 + 0.4 * bo_atr)
                new_t2 = min(new_t2, max(new_t1, min(bo_trig + 1.85 * risk_bo, bo_trig + 2.4 * bo_atr)))
                new_t1_lbl = "ETF突破目标T1"
                new_t2_lbl = "ETF突破稳健延展T2"
                new_t2_struct = False
            else:
                new_t1 = max(bo_trig + 1.0 * bo_atr, bo_trig + min_tick)
                cap_t2 = (
                    min(bo_trig + 2.0 * risk_bo, bo_trig + 2.4 * bo_atr)
                    if ov_supply > 0.15
                    else min(bo_trig + 2.5 * risk_bo, bo_trig + 3.2 * bo_atr)
                )
                new_t2 = max(new_t1, min(max(bo_t2, new_t1 + 1.0 * bo_atr), max(new_t1, cap_t2)))
                new_t1_lbl = "突破确认目标T1(1.0xATR)"
                new_t2_lbl = "突破保守延展T2(套牢>15%)" if ov_supply > 0.15 else "突破顺势延展T2"
                new_t2_struct = False

            new_t1_r = round(new_t1, nd_bo)
            if new_t1_r <= round(bo_trig, nd_bo):
                new_t1_r = round(bo_trig + min_tick, nd_bo)
            new_t2_r = max(new_t1_r, round(new_t2, nd_bo))
            plan["target_1"] = new_t1_r
            plan["target_1_label"] = new_t1_lbl
            plan["target_2"] = new_t2_r
            plan["target_2_label"] = new_t2_lbl
            plan["t2_is_structural"] = new_t2_struct
            risk_now_bo = max(close - bo_stop, 0.01)
            ideal_mid_bo = 0.5 * (float(plan.get("ideal_buy_low") or close) + float(plan.get("ideal_buy_high") or close))
            risk_ideal_bo = max(ideal_mid_bo - bo_stop, 0.01)
            plan["rr_now"] = round((new_t2_r - close) / risk_now_bo, 2)
            plan["rr_ideal"] = round((new_t2_r - ideal_mid_bo) / risk_ideal_bo, 2)

        # Breakout chase-limit & post-reanchor invariant guard:
        # For a tight, valid breakout trigger (within 3.0% of close and R:R at trigger >= 1.25),
        # align chase_limit above breakout_trigger (+1.2% execution tolerance) so the breakout plan
        # is never self-contradictory (breakout_trigger > chase_limit). Otherwise downgrade action.
        bo_trig_chk = float(plan.get("breakout_trigger") or 0.0)
        bo_stop_chk = float(plan.get("stop_loss") or 0.0)
        bo_t2_chk = float(plan.get("target_2") or 0.0)
        bo_chase_chk = float(plan.get("chase_limit") or 0.0)
        bo_risk_chk = bo_trig_chk - bo_stop_chk
        bo_rr_at_trig = ((bo_t2_chk - bo_trig_chk) / bo_risk_chk) if (bo_risk_chk > 0.01 and bo_t2_chk > bo_trig_chk) else 0.0
        nd_bo_chk = 2 if market == "US" or close >= 10 else 3
        if (
            bo_trig_chk > bo_chase_chk
            and close > 0
            and (bo_trig_chk / close - 1.0) <= 0.03
            and bo_rr_at_trig >= 1.25
        ):
            plan["chase_limit"] = round(bo_trig_chk * 1.012, nd_bo_chk)
        bo_inv_chk = validate_trade_plan_invariants("BUY_BREAKOUT", plan)
        if not bo_inv_chk.get("valid", False) or bo_rr_at_trig < 1.2:
            action = "WAIT_PULLBACK" if float(plan.get("rr_ideal") or 0.0) >= 1.85 else "NO_BUY"

    # Identify Weakest Link (always honest!)
    weakest_links: list[str] = []
    if veto["blacklist_veto"]:
        weakest_links.extend(veto["blacklist_reasons"])
    if veto["ice_veto"]:
        weakest_links.extend(veto["ice_reasons"])
    if veto.get("supply_fade_warn"):
        weakest_links.extend(veto.get("supply_fade_reasons") or ["放量冲高回落警戒，须待收盘确认承接"])
    if imminent_earnings:
        weakest_links.append(
            f"财报窗口预警：预计 {next_ed} 公布财报（仅剩 {days_to_ed} 天），二元跳空风险高，建议减半仓或等财报落地确认"
        )
    if veto["overheat_brake"]:
        weakest_links.extend(veto["overheat_reasons"])
    if stage_code == "STAGE_4_DOWNTREND":
        weakest_links.append(f"处于{stage['label_cn']}，中长期均线压制明显，反弹易受解套盘反压")
    elif stage_code == "STAGE_3_TOP":
        weakest_links.append(f"处于{stage['label_cn']}，高位放量分歧明显，谨防顶部派发")
    if extended_above_chase:
        weakest_links.append(f"现价({plan['price']})已超追高红线({plan['chase_limit']})，直接追买赔率差")
    if plan["rr_now"] < 1.8 and action in {"BUY_NOW", "BUY_BREAKOUT", "WAIT_PULLBACK"}:
        weakest_links.append(f"现价盈亏比偏紧({plan['rr_now']:.2f}:1)，回踩至{plan['ideal_buy_low']}~{plan['ideal_buy_high']}赔率更优({plan['rr_ideal']:.2f}:1)")
    if ov_supply >= 0.45:
        weakest_links.append(f"上方近90日套牢筹码偏重(约{ov_supply*100:.0f}%成交在现价上方)")
    if str(market).upper() == "CN" and np.isfinite(vol_heat_now) and vol_heat_now >= 1.85:
        weakest_links.append(f"近20日换手热度偏高(较120日均量 {vol_heat_now:.2f}x)，筹码过度博弈易均值回归")
    if mtf_1h and mtf_1h.get("weak") and action in {"BUY_NOW", "BUY_BREAKOUT", "WAIT_PULLBACK"}:
        weakest_links.append("日线结构尚可但1H短周期仍处1H-BBI下方且MACD偏弱，宜挂限价单等1H企稳再分批承接")
    if rrg.get("quadrant") in {"LAGGING", "WEAKENING"}:
        weakest_links.append(f"所属板块处于RRG[{rrg.get('quadrant')}]象限，板块顺风不足")
    if fund_eval["grade"] in {"C", "D"}:
        rf_hint = f"（{fund_eval['red_flags'][0]}）" if fund_eval.get("red_flags") else ""
        weakest_links.append(f"基本面偏弱({fund_eval['grade_cn']}){rf_hint}")
    elif fund_eval.get("red_flags"):
        weakest_links.append(f"财务排雷提示：{fund_eval['red_flags'][0]}")
    if regime == "DEFENSIVE" and "P6_DEFENSIVE_SHELTER" not in triggered_ids:
        weakest_links.append("大盘当前处于逆风防守期，个股系统性回撤风险高")
    if leveraged:
        weakest_links.append("杠杆ETF/ETN存在日内再平衡损耗与高跳空风险，仅限短线纪律博弈、严禁中长线扛单")
    if not weakest_links:
        weakest_links.append(f"若放量有效跌破{plan['stop_loss']}({plan['support_1_label']}下方缓冲)则多头结构失效，须果断止损")

    # Path A / Path B concrete playbooks
    path_a = (
        f"走强剧本(A)：回踩不破 {plan['support_1']}（或放量站稳 {plan['breakout_trigger']}），"
        f"先看 T1={plan['target_1']} 减仓 1/3~1/2 锁利，余仓用吊灯/ATR追踪止损（当前参考 {plan['chandelier_trail']}）博弈 T2={plan['target_2']}。"
    )
    path_b = (
        f"走弱剧本(B)：若收盘跌破结构失效位 {plan['stop_loss']} 或盘中出现高位放量大阴/放量滞涨，"
        f"无条件执行防守离场/放弃挂单，绝不向下摊平；等待下一层支撑 {plan['support_2']} 重新企稳后再评估。"
    )

    # Transparent 5-Axis Score Breakdown + Deterministic Conviction Grade + Regime Sizing Multiplier
    ma200 = _f(row, "ma200", np.nan)
    ema20 = _f(row, "ema20", np.nan)
    trend_sub = 45.0
    if np.isfinite(bbi) and close > bbi:
        trend_sub += 12.0
    if np.isfinite(ema20) and close > ema20:
        trend_sub += 10.0
    if np.isfinite(ema50) and close > ema50:
        trend_sub += 12.0
    if np.isfinite(ma200) and close > ma200:
        trend_sub += 8.0
    if structure in {"BULL_BOS", "BULL_HH_HL", "BULL_CHOCH"}:
        trend_sub += 10.0
    elif structure in {"BEAR_BOS", "BEAR_LH_LL"}:
        trend_sub -= 22.0
    if stage_code == "STAGE_2_UPTREND":
        trend_sub += 5.0
    elif stage_code == "STAGE_4_DOWNTREND":
        trend_sub -= 12.0
    trend_sub += float(np.clip(clenow_r2, 0.0, 1.0)) * 8.0
    trend_sub = round(float(np.clip(trend_sub, 0.0, 100.0)), 1)

    ud50 = _f(row, "ud_vol_ratio50", 1.0)
    clv_now = _f(row, "clv", 0.0)
    flow_sub = 50.0 + float(np.clip(cmf20, -0.25, 0.25)) * 120.0 + float(np.clip(ud50 - 1.0, -0.4, 0.6)) * 25.0 + clv_now * 6.0
    if _b(row, "pocket_pivot"):
        flow_sub += 8.0
    if veto["ice_veto"]:
        flow_sub = min(flow_sub - 35.0, 22.0)
    elif veto["overheat_brake"]:
        flow_sub -= 14.0
    flow_sub = round(float(np.clip(flow_sub, 0.0, 100.0)), 1)

    rs_sub = 50.0 + float(np.clip(resid_ir, -1.5, 2.5)) * 14.0
    rq = rrg.get("quadrant", "NEUTRAL")
    rs_sub += 12.0 if rq == "LEADING" else (6.0 if rq == "IMPROVING" else (-6.0 if rq == "WEAKENING" else (-12.0 if rq == "LAGGING" else 0.0)))
    if rs_new_high_60:
        rs_sub += 7.0
    if np.isfinite(down_res) and down_res >= 0.004:
        rs_sub += 5.0
    rs_sub = round(float(np.clip(rs_sub, 0.0, 100.0)), 1)

    rr_sub = 50.0 + float(np.clip(plan["rr_now"] - 1.5, -1.5, 2.5)) * 16.0 - ov_supply * 28.0
    if extended_above_chase:
        rr_sub -= 22.0
    elif plan["dist_above_ideal_pct"] <= 1.5:
        rr_sub += 10.0
    rr_sub = round(float(np.clip(rr_sub, 0.0, 100.0)), 1)

    score_breakdown = {
        "trend": trend_sub,
        "volume_flow": flow_sub,
        "quality": round(float(fund_eval["score"]), 1),
        "sector_rs": rs_sub,
        "risk_reward": rr_sub,
    }

    if veto["blacklist_veto"] or veto["ice_veto"] or action == "AVOID_EXIT":
        conviction = "VETOED"
        conviction_cn = "风控拦截"
    elif (
        action in {"BUY_NOW", "BUY_BREAKOUT"}
        and fusion_score >= 76.0
        and (len(triggered_ids) >= 2 or plan["rr_now"] >= 2.2)
        and stage_code != "STAGE_4_DOWNTREND"
        and not imminent_earnings
        and not (mtf_1h and mtf_1h.get("weak"))
    ):
        conviction = "HIGH"
        conviction_cn = "高信念"
    elif action in {"BUY_NOW", "BUY_BREAKOUT", "WAIT_PULLBACK"} and fusion_score >= 64.0:
        conviction = "MEDIUM"
        conviction_cn = "中高关注"
    else:
        conviction = "LOW"
        conviction_cn = "观察/偏弱"

    # Regime-adaptive, leverage-aware & earnings-window position sizing multiplier
    if "P6_DEFENSIVE_SHELTER" in triggered_ids:
        regime_sizing_mult = 1.0
    elif regime == "RISK_ON":
        regime_sizing_mult = 1.0
    elif regime == "SELECTIVE":
        regime_sizing_mult = 0.7
    else:
        regime_sizing_mult = 0.4
    if leveraged:
        regime_sizing_mult = round(regime_sizing_mult * 0.5, 2)
    if imminent_earnings:
        regime_sizing_mult = round(max(0.2, regime_sizing_mult * 0.5), 2)

    # Empirical edge hint from calibrated historical playbook stats
    best_cal_edge = None
    for p in playbooks:
        if p["triggered"] and p.get("historical_edge"):
            he = p["historical_edge"]
            if best_cal_edge is None or float(he.get("profit_factor_20d", 0)) > float(best_cal_edge.get("profit_factor_20d", 0)):
                v_status = str(he.get("verification_status") or "UNVERIFIED").upper()
                best_cal_edge = {
                    "playbook": PLAYBOOK_LABELS.get(p["id"], p["id"]),
                    "playbook_id": p["id"],
                    "rule_version": he.get("rule_version") or p.get("rule_version") or cal_rule_ver,
                    "win_rate_20d_pct": he.get("win_rate_20d_pct"),
                    "mean_net_20d_pct": he.get("mean_net_20d_pct"),
                    "mean_alpha_20d_pct": he.get("mean_alpha_20d_pct"),
                    "profit_factor_20d": he.get("profit_factor_20d"),
                    "pf_definition": he.get("pf_definition") or PF_DEFINITION_CN,
                    "trades": he.get("trades"),
                    "benchmark_coverage_pct": he.get("benchmark_coverage_pct"),
                    "verification_status": v_status,
                    "verification_label": "已独立审定通过" if v_status == "VERIFIED" else "未验证",
                    "verifier_ref": cal_audit.get("verdict_ref"),
                }

    # Additional Price Action weak-close warning (long upper wick red/weak close on jump)
    if _f(row, "ret_1d", 0.0) >= 0.02 and clv_now <= -0.25:
        weakest_links.append("当日冲高回落、收盘位于K线下半部(CLV偏弱)，须防短线获利盘抛压")
    if monthly_lev_drag_pct is not None and monthly_lev_drag_pct >= 3.0:
        weakest_links.append(f"20日年化波动{ann_vol20*100:.0f}%，杠杆月度再平衡损耗约{monthly_lev_drag_pct}%，只做短线波段不长持")

    # Wave 3/4 unified quant signals telemetry (for Scout Desk filtering, ranking & UI)
    adx14_v = _f(row, "adx14", np.nan)
    pdi_v = _f(row, "plus_di14", np.nan)
    mdi_v = _f(row, "minus_di14", np.nan)
    gpa_info = (fund_eval.get("metrics") or {}).get("gpa_quality") or {}
    pead_info = fund_eval.get("pead_sue_car") or {}
    quant_signals = {
        "donchian_break20": bool(_b(row, "donchian_break20")),
        "donchian_break55": bool(_b(row, "donchian_break55")),
        "donchian_exit10": bool(_b(row, "donchian_exit10")),
        "z_avwap_low60": plan.get("z_avwap_low60"),
        "avwap_sweet_spot": bool(plan.get("avwap_sweet_spot", False)),
        "avwap_overheat": bool(plan.get("avwap_overheat", False)),
        "adx14": round(adx14_v, 1) if np.isfinite(adx14_v) else None,
        "adx_strong_trend": bool(np.isfinite(adx14_v) and adx14_v >= 22.0 and np.isfinite(pdi_v) and np.isfinite(mdi_v) and pdi_v > mdi_v),
        "squeeze_on": bool(_b(row, "ttm_squeeze") or _b(row, "squeeze_on")),
        "squeeze_recent": int(_f(row, "squeeze_recent", 0.0)),
        "chandelier_ratchet": plan.get("chandelier_ratchet"),
        "supertrend_stop": plan.get("supertrend_stop"),
        "supertrend_bull": bool(plan.get("supertrend_bull", False)),
        "gpa_tier": gpa_info.get("tier"),
        "gpa_metric": gpa_info.get("metric_used"),
        "gpa_value": gpa_info.get("gpa_value"),
        "pead_sue_car_pass": bool(pead_info.get("pead_sue_car_pass", False)),
        "pead_sue_price": pead_info.get("sue_price"),
        "pead_car_pct": pead_info.get("car_m1_p1_pct"),
    }

    return {
        "symbol": symbol,
        "name": name,
        "market": market,
        "asset_class": asset_class,
        "cluster": cluster,
        "leveraged": leveraged,
        "as_of_date": as_of_date,
        "action": action,
        "action_label": ACTION_LABELS[action],
        "fusion_score": fusion_score,
        "conviction": conviction,
        "conviction_cn": conviction_cn,
        "regime_sizing_mult": regime_sizing_mult,
        "score_breakdown": score_breakdown,
        "calibrated_edge": best_cal_edge,
        "stage": stage,
        "event_risk": event_risk,
        "bottom_vol_ignition": bool(_b(row, "bottom_vol_ignition")),
        "triggered_playbooks": triggered_ids,
        "triggered_labels": [PLAYBOOK_LABELS[pid] for pid in triggered_ids],
        "playbooks": playbooks,
        "trade_plan": plan,
        "veto": veto,
        "fundamentals": fund_eval,
        "rrg": rrg,
        "smc": smc,
        "avwaps": avwaps,
        "volume_profile": vol_profile,
        "mtf_1h": mtf_1h,
        "indicators": {
            "close": round(close, 3),
            "ret_1d_pct": round(_f(row, "ret_1d", 0.0) * 100.0, 2),
            "ret_5d_pct": round(_f(row, "ret_5d", 0.0) * 100.0, 2),
            "ret_20d_pct": round(_f(row, "ret_20d", 0.0) * 100.0, 2),
            "bbi": round(bbi, 3) if np.isfinite(bbi) else None,
            "ema5": round(_f(row, "ema5"), 3) if np.isfinite(_f(row, "ema5")) else None,
            "ema10": round(_f(row, "ema10"), 3) if np.isfinite(_f(row, "ema10")) else None,
            "ema20": round(_f(row, "ema20"), 3) if np.isfinite(_f(row, "ema20")) else None,
            "ema50": round(ema50, 3) if np.isfinite(ema50) else None,
            "ma200": round(_f(row, "ma200"), 3) if np.isfinite(_f(row, "ma200")) else None,
            "macd_dif": round(_f(row, "macd_dif", 0.0), 4),
            "macd_dea": round(_f(row, "macd_dea", 0.0), 4),
            "macd_hist": round(_f(row, "macd_hist", 0.0), 4),
            "vr": round(_f(row, "vr", 100.0), 1),
            "vol_ratio20": round(vol_ratio20_now, 2),
            "vol_heat_20_120": round(vol_heat_now, 2) if np.isfinite(vol_heat_now) else None,
            "ud_vol_ratio50": round(_f(row, "ud_vol_ratio50", 1.0), 2),
            "atr_ratio": round(_f(row, "atr_ratio", 1.0), 2),
            "clv": round(clv_now, 2),
            "upper_wick_pct": round(_f(row, "upper_wick", 0.0) * 100.0, 1),
            "pullback_from_high_pct": round(_f(row, "pullback_from_high", 0.0) * 100.0, 2),
            "supply_fade_warn": bool(_b(row, "supply_fade_warn")),
            "ann_vol20_pct": round(ann_vol20 * 100.0, 1) if np.isfinite(ann_vol20) else None,
            "resid_ir60": round(resid_ir, 2) if np.isfinite(resid_ir) else None,
            "rs_excess60_pct": round(_f(row, "rs_excess60", 0.0) * 100.0, 1),
            "rs_line_pos60_pct": round(rs_line_pos60 * 100.0, 1) if np.isfinite(rs_line_pos60) else None,
            "rs_new_high_60": bool(rs_new_high_60),
            "down_mkt_resilience_pct": round(down_res * 100.0, 2) if np.isfinite(down_res) else None,
            "tight_close_5d_pct": round(tight_close_5d * 100.0, 2) if np.isfinite(tight_close_5d) else None,
            "dist_high252_pct": round(dist_high252 * 100.0, 1) if np.isfinite(dist_high252) else None,
            "high_52w": round(_f(row, "high252"), 3) if np.isfinite(_f(row, "high252")) else None,
            "ret_60d_pct": round(_f(row, "ret_60d", 0.0) * 100.0, 2) if np.isfinite(_f(row, "ret_60d")) else None,
            "pos60_pct": round(_f(row, "pos60", 0.5) * 100.0, 1) if np.isfinite(_f(row, "pos60")) else None,
            "above_bbi": bool(np.isfinite(bbi) and close >= bbi),
            "bbi_slope_up": bool(np.isfinite(_f(row, "bbi_slope")) and _f(row, "bbi_slope", 0.0) > 0),
            "vcp_squeeze": bool(_f(row, "bb_pct_120", 0.5) <= 0.30 or _f(row, "squeeze_recent", 0.0) >= 3 or _f(row, "atr_ratio", 1.0) <= 0.85),
            "pocket_pivot": bool(_b(row, "pocket_pivot")),
            "liquidity_sweep_bull": bool(smc.get("liquidity_sweep_bull")),
            "fly_overheat": bool(_b(row, "fly_overheat")),
            "fly_cmf_div": bool(_b(row, "fly_cmf_div")),
            "clenow_slope": round(_f(row, "clenow_slope", 0.0), 3),
            "clenow_r2": round(_f(row, "clenow_r2", 0.0), 2),
            "beta60": round(_f(row, "beta60", 1.0), 2),
            "bb_pct_120": round(_f(row, "bb_pct_120", 0.5) * 100.0, 0),
            "zscore35": round(_f(row, "zscore35", 0.0), 2),
            "cmf20": round(_f(row, "cmf20", 0.0), 3),
            "rsi14": round(_f(row, "rsi14", 50.0), 1),
            "rsi2": round(_f(row, "rsi2", 50.0), 1),
        },
        "weakest_link": weakest_links[0],
        "invalidation_rule": f"日线收盘有效跌破止损位 {'$' if str(market).upper() == 'US' else '¥'}{plan['stop_loss']} ({plan['stop_loss_anchor_label']}) 则无条件止损离场",
        "core_resistance_notes": [w for w in weakest_links if "无条件止损" not in w],
        "all_warnings": weakest_links,
        "path_a": path_a,
        "path_b": path_b,
        "quant_signals": quant_signals,
    }
