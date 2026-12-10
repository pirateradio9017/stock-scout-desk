"""Research Batch 11: Low-Turnover Pure-ETF Cross-Asset Portfolio Allocation (Zero Single-Stock Survivorship Bias).

1. us_etf32_invvol_dual_mom_v11: US 32-ETF Bi-Weekly Inverse-Vol Dual-Momentum Top-4 + IEF/GLD/Cash Safe-Haven + VIX Backwardation Haircut
2. us_etf_smartbeta_allweather_v11: US Core 10-ETF Smart-Beta (SCHD/VIG/USMV/QUAL/MTUM/SPY/QQQ) + Treasury/Gold Risk-Parity Monthly Trend Filter
3. cn_etf18_erp_risk_parity_v11: CN 18-ETF (incl. 511010/511260 Bond ETFs, Gold, Dividend) True China ERP + T-1 Margin Risk-Parity Monthly Allocation
4. cn_etf18_bond_gold_dualmom_v11: CN 18-ETF Bi-Weekly Dual-Momentum Top-3 with 511010.SH Treasury Bond Safe-Haven Fallback
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from desk.models import StrategySpec


SPEC_US_DUALMOM_V11 = StrategySpec(
    strategy_id="us_etf32_invvol_dual_mom_v11",
    name="US Pure 32-ETF Bi-Weekly Inverse-Vol Dual-Momentum Top-4 + Safe-Haven",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "在零个股幸存者偏差的纯32只美股跨资产/Smart-Beta ETF池上，以双周低换手频率持有60/120日风险调整双动量前4名并按20日波动率倒数加权；"
        "当绝对动量转负时自动切换至美债(IEF)/黄金(GLD)或现金，VIX期限结构倒挂(>=1.05)时机械减半权益敞口，大幅压低回撤并稀释双边20 bps交易成本。"
    ),
    invalidation_regime=(
        "股债金多资产高相关性剧烈震荡轮换，导致60/120日动量持续追高杀跌。"
    ),
    trial_count=4,
    params={"top_k": 4, "rebal_days": 10, "max_single_w": 0.35},
    correlation_cluster="US_PORT_DUALMOM",
)


SPEC_US_ALLWEATHER_V11 = StrategySpec(
    strategy_id="us_etf_smartbeta_allweather_v11",
    name="US Core 10-ETF Smart-Beta Quality/Div/LowVol + Bond/Gold Trend Risk-Parity",
    market="US",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "仅用10只核心宽基、红利质量低波Smart-Beta(SCHD/VIG/USMV/QUAL/MTUM)及美债黄金ETF构建月度趋势过滤风险平价组合："
        "仅持有站上SMA150的资产并按60日波动率倒数配权(单资产<=35%)，剔除熊市资产(如2022暴跌美债或股市)，以极低年换手率赚取跨资产风险溢价。"
    ),
    invalidation_regime=(
        "所有资产长期围绕SMA150宽幅横盘导致月度调仓反复切入切出。"
    ),
    trial_count=4,
    params={"sma_win": 150, "rebal_days": 20, "max_single_w": 0.35},
    correlation_cluster="US_PORT_RP",
)


SPEC_CN_ERP_RP_V11 = StrategySpec(
    strategy_id="cn_etf18_erp_risk_parity_v11",
    name="CN Pure 18-ETF True ERP + T-1 Margin Defensive Bond/Gold/Div Risk-Parity",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "A股18只免印花税ETF(含国债511010/511260、黄金518880、红利510880)中，以国债+黄金+红利趋势资产作为核心防线，"
        "仅在严格因果滞后的中国股债性价比ERP便宜(>=50%分位)且T-1两融余额扩张时动态向领涨权益ETF倾斜40%权重，"
        "以月度极低换手适配¥50,000本金与100股整数手约束。"
    ),
    invalidation_regime=(
        "中国国内极端股债金三杀导致防御核心与权益配置同时回撤。"
    ),
    trial_count=4,
    params={"erp_min": 0.50, "eq_alloc": 0.40, "rebal_days": 20, "max_single_w": 0.35},
    correlation_cluster="CN_PORT_ERP_RP",
)


SPEC_CN_BOND_DUALMOM_V11 = StrategySpec(
    strategy_id="cn_etf18_bond_gold_dualmom_v11",
    name="CN Pure 18-ETF Bi-Weekly Dual-Momentum Top-3 + 511010.SH Bond Fallback",
    market="CN",
    timeframe="1d",
    higher_timeframe=None,
    counterparty_thesis=(
        "免印花税A股ETF双周双动量轮动：按60日风险调整动量遴选前3只绝对动量为正且站稳MA60的行业/商品ETF按波动率倒数配权，"
        "凡空缺槽位自动转入国债ETF(511010.SH，站稳MA60时)吃稳健票息而非空仓闲置，解决A股熊长牛短难题。"
    ),
    invalidation_regime=(
        "A股行业快速电风扇切换且国债同步大幅回调。"
    ),
    trial_count=4,
    params={"top_k": 3, "rebal_days": 10, "max_single_w": 0.35},
    correlation_cluster="CN_PORT_DUALMOM",
)


def _us_date_key(ts_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()


def _cn_date_key(ts_series: pd.Series) -> pd.Series:
    return pd.to_datetime(ts_series, utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None).dt.normalize()


def _cap_and_normalize(raw_w: dict[str, float], max_w: float = 0.35, target_sum: float = 1.0) -> dict[str, float]:
    pos = {k: float(v) for k, v in raw_w.items() if float(v) > 0.0 and np.isfinite(v)}
    if not pos or target_sum <= 0.0:
        return {}
    # Iterative water-filling cap
    out = dict(pos)
    for _ in range(8):
        s = sum(out.values())
        if s <= 0:
            return {}
        scale = min(target_sum, len(out) * max_w) / s
        out = {k: v * scale for k, v in out.items()}
        over = [k for k, v in out.items() if v > max_w + 1e-9]
        if not over:
            break
        fixed = {k: max_w for k in over}
        rem_target = max(0.0, target_sum - sum(fixed.values()))
        under = {k: v for k, v in out.items() if k not in fixed}
        if not under or rem_target <= 0:
            out = fixed
            break
        u_sum = sum(under.values())
        out = {**fixed, **{k: v * (rem_target / u_sum) for k, v in under.items()}}
    return {k: round(v, 6) for k, v in out.items() if v > 1e-4}


def verify_causal_weights(weights_full: pd.DataFrame, weights_prefix: pd.DataFrame) -> None:
    """Ensure prefix target weights computed only on truncated data match full-run prefix identically."""
    common_idx = weights_prefix.index
    left = weights_full.reindex(index=common_idx, columns=weights_prefix.columns).fillna(0.0)
    right = weights_prefix.fillna(0.0)
    if not np.allclose(left.values, right.values, atol=1e-6):
        raise ValueError("LOOKAHEAD_BIAS_DETECTED: 组合目标权重截断未来数据后发生变化！")


def build_us_dualmom_weights(
    us_32_frames: dict[str, pd.DataFrame],
    us_macro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Strictly causal target weight table for us_etf32_invvol_dual_mom_v11."""
    series_map = {
        sym: df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        for sym, df in us_32_frames.items()
        if df is not None and not df.empty
    }
    close = pd.DataFrame(series_map).sort_index()
    r1 = close.pct_change(1, fill_method=None)
    roc60 = close.pct_change(60, fill_method=None)
    roc120 = close.pct_change(120, fill_method=None)
    mom = 0.5 * roc60 + 0.5 * roc120
    vol20 = r1.rolling(20, min_periods=15).std() * np.sqrt(252.0)
    sma150 = close.rolling(150, min_periods=100).mean()
    sma100 = close.rolling(100, min_periods=75).mean()
    score = mom / vol20.replace(0.0, np.nan)

    macro = us_macro_df.copy()
    macro["date"] = pd.to_datetime(macro["date"]).dt.normalize()
    macro = macro.sort_values("date").drop_duplicates("date", keep="last").set_index("date")
    vix_ratio_by_date = (
        pd.to_numeric(macro["vix"], errors="coerce").ffill()
        / pd.to_numeric(macro["vix3m"], errors="coerce").ffill().replace(0.0, np.nan)
    )
    ts_dates = _us_date_key(pd.Series(close.index, index=close.index))
    vix_ratio_ts = ts_dates.map(vix_ratio_by_date).ffill().fillna(0.90)

    safe_havens = ["IEF", "GLD"]
    risk_assets = [c for c in close.columns if c not in {"IEF", "TLT"}]

    rows = []
    for ts in close.index:
        sc_row = score.loc[ts]
        v_row = vol20.loc[ts]
        c_row = close.loc[ts]
        s150_row = sma150.loc[ts]
        m_row = mom.loc[ts]

        eligible = [
            sym
            for sym in risk_assets
            if pd.notna(sc_row[sym])
            and pd.notna(v_row[sym])
            and v_row[sym] > 0
            and m_row[sym] > 0
            and c_row[sym] > s150_row[sym]
        ]
        eligible.sort(key=lambda s: float(sc_row[s]), reverse=True)
        chosen = eligible[:4]

        vr = float(vix_ratio_ts.loc[ts])
        risk_cap = 0.50 if vr >= 1.05 else 1.0
        slot_alloc = (len(chosen) / 4.0) * risk_cap

        w_map: dict[str, float] = {}
        if chosen and slot_alloc > 0:
            inv_vols = {s: 1.0 / float(v_row[s]) for s in chosen}
            w_map.update(_cap_and_normalize(inv_vols, max_w=0.35, target_sum=slot_alloc))

        rem = max(0.0, 1.0 - sum(w_map.values()))
        if rem > 0.05:
            safe_ok = [
                sh
                for sh in safe_havens
                if sh in close.columns and pd.notna(c_row[sh]) and pd.notna(sma100.loc[ts, sh]) and c_row[sh] > sma100.loc[ts, sh]
            ]
            if safe_ok:
                safe_inv = {s: 1.0 / max(0.05, float(v_row[s])) for s in safe_ok if pd.notna(v_row[s])}
                safe_w = _cap_and_normalize(safe_inv, max_w=0.35, target_sum=rem)
                for s, v in safe_w.items():
                    w_map[s] = min(0.35, w_map.get(s, 0.0) + v)
        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_us_allweather_weights(us_32_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Strictly causal target weight table for us_etf_smartbeta_allweather_v11 (10 core ETFs)."""
    core = ["SCHD", "VIG", "USMV", "QUAL", "MTUM", "SPY", "QQQ", "IEF", "TLT", "GLD"]
    series_map = {
        sym: us_32_frames[sym].sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        for sym in core
        if sym in us_32_frames and not us_32_frames[sym].empty
    }
    close = pd.DataFrame(series_map).sort_index()
    r1 = close.pct_change(1, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    sma150 = close.rolling(150, min_periods=100).mean()

    rows = []
    for ts in close.index:
        c_row = close.loc[ts]
        v_row = vol60.loc[ts]
        s_row = sma150.loc[ts]
        ok = [
            sym
            for sym in close.columns
            if pd.notna(c_row[sym]) and pd.notna(s_row[sym]) and pd.notna(v_row[sym]) and v_row[sym] > 0 and c_row[sym] > s_row[sym]
        ]
        if not ok:
            rows.append({})
            continue
        # Exposure scales gracefully with breadth of trending assets (avoids 100% concentrating in 1 asset)
        target_sum = min(1.0, len(ok) * 0.30)
        inv_vols = {sym: 1.0 / float(v_row[sym]) for sym in ok}
        rows.append(_cap_and_normalize(inv_vols, max_w=0.35, target_sum=target_sum))

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_cn_erp_rp_weights(
    cn_18_frames: dict[str, pd.DataFrame],
    cn_bond_yield_df: pd.DataFrame,
    cn_margin_df: pd.DataFrame,
    csi300_pe_df: pd.DataFrame,
) -> pd.DataFrame:
    """Strictly causal target weight table for cn_etf18_erp_risk_parity_v11 (with T-1 macro lags)."""
    series_map = {
        sym: df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        for sym, df in cn_18_frames.items()
        if df is not None and not df.empty
    }
    close = pd.DataFrame(series_map).sort_index()
    r1 = close.pct_change(1, fill_method=None)
    roc60 = close.pct_change(60, fill_method=None)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    ma60 = close.rolling(60, min_periods=45).mean()
    score = roc60 / vol60.replace(0.0, np.nan)

    # Strictly lagged China ERP & Margin
    by = cn_bond_yield_df.copy()
    by["date"] = pd.to_datetime(by["date"]).dt.normalize()
    by = by.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    by["cn_10y_lag1"] = pd.to_numeric(by["cn_10y"], errors="coerce").ffill().shift(1)

    pe = csi300_pe_df.copy()
    pe["date"] = pd.to_datetime(pe["date"]).dt.normalize()
    pe["avail_date"] = pe["date"] + pd.Timedelta(days=2)
    pe = pe.sort_values("avail_date").drop_duplicates("avail_date", keep="last")

    macro = pd.merge_asof(
        by[["date", "cn_10y_lag1"]].sort_values("date"),
        pe[["avail_date", "csi300_pe_ttm"]].sort_values("avail_date"),
        left_on="date",
        right_on="avail_date",
        direction="backward",
    ).drop(columns=["avail_date"])
    macro["cn_erp"] = (100.0 / macro["csi300_pe_ttm"].replace(0.0, np.nan)) - macro["cn_10y_lag1"]
    macro["cn_erp_pct"] = macro["cn_erp"].rolling(1250, min_periods=200).apply(
        lambda x: float(np.mean(x <= x[-1])), raw=True
    )

    mg = cn_margin_df.copy()
    mg["date"] = pd.to_datetime(mg["date"]).dt.normalize()
    mg = mg.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    mg["margin_bal_lag1"] = pd.to_numeric(mg["margin_balance"], errors="coerce").ffill().shift(1)
    mg["margin_ma60_lag1"] = mg["margin_bal_lag1"].rolling(60, min_periods=40).mean()
    mg["margin_bull_lag1"] = (mg["margin_bal_lag1"] > mg["margin_ma60_lag1"]).astype(float)

    macro = pd.merge(macro[["date", "cn_erp_pct"]], mg[["date", "margin_bull_lag1"]], on="date", how="inner").set_index("date")
    ts_dates = _cn_date_key(pd.Series(close.index, index=close.index))
    erp_ts = ts_dates.map(macro["cn_erp_pct"]).ffill()
    mg_ts = ts_dates.map(macro["margin_bull_lag1"]).ffill().fillna(0.0)

    def_core = ["511010.SH", "511260.SH", "518880.SH", "510880.SH"]
    eq_syms = [c for c in close.columns if c not in def_core]

    rows = []
    for ts in close.index:
        c_row = close.loc[ts]
        v_row = vol60.loc[ts]
        m_row = ma60.loc[ts]
        r_row = roc60.loc[ts]
        sc_row = score.loc[ts]

        erp_ok = pd.notna(erp_ts.loc[ts]) and float(erp_ts.loc[ts]) >= 0.50
        mg_ok = float(mg_ts.loc[ts]) == 1.0
        eq_target = 0.40 if (erp_ok and mg_ok) else 0.0

        w_map: dict[str, float] = {}
        if eq_target > 0:
            eq_ok = [
                s
                for s in eq_syms
                if pd.notna(sc_row[s]) and pd.notna(v_row[s]) and v_row[s] > 0 and r_row[s] > 0 and c_row[s] > m_row[s]
            ]
            eq_ok.sort(key=lambda s: float(sc_row[s]), reverse=True)
            top_eq = eq_ok[:2]
            if top_eq:
                w_map.update(_cap_and_normalize({s: 1.0 / float(v_row[s]) for s in top_eq}, max_w=0.25, target_sum=eq_target))

        def_target = max(0.0, 0.95 - sum(w_map.values()))
        def_ok = [
            s
            for s in def_core
            if s in close.columns and pd.notna(c_row[s]) and pd.notna(m_row[s]) and pd.notna(v_row[s]) and v_row[s] > 0 and c_row[s] > m_row[s]
        ]
        if def_ok and def_target > 0:
            # Cap bond vol floor at 0.04 so bond doesn't eat 99% weight before 35% cap
            inv_v = {s: 1.0 / max(0.04, float(v_row[s])) for s in def_ok}
            w_map.update(_cap_and_normalize(inv_v, max_w=0.35, target_sum=min(def_target, len(def_ok) * 0.35)))

        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)


def build_cn_bond_dualmom_weights(cn_18_frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Strictly causal target weight table for cn_etf18_bond_gold_dualmom_v11 (511010.SH bond fallback)."""
    series_map = {
        sym: df.sort_values("timestamp").drop_duplicates("timestamp").set_index("timestamp")["close"]
        for sym, df in cn_18_frames.items()
        if df is not None and not df.empty
    }
    close = pd.DataFrame(series_map).sort_index()
    r1 = close.pct_change(1, fill_method=None)
    roc60 = close.pct_change(60, fill_method=None)
    vol20 = r1.rolling(20, min_periods=15).std() * np.sqrt(252.0)
    vol60 = r1.rolling(60, min_periods=40).std() * np.sqrt(252.0)
    ma60 = close.rolling(60, min_periods=45).mean()
    score = roc60 / vol60.replace(0.0, np.nan)

    bond_syms = {"511010.SH", "511260.SH"}
    risk_syms = [c for c in close.columns if c not in bond_syms]

    rows = []
    for ts in close.index:
        c_row = close.loc[ts]
        v20_row = vol20.loc[ts]
        m_row = ma60.loc[ts]
        r_row = roc60.loc[ts]
        sc_row = score.loc[ts]

        ok = [
            s
            for s in risk_syms
            if pd.notna(sc_row[s]) and pd.notna(v20_row[s]) and v20_row[s] > 0 and r_row[s] > 0 and c_row[s] > m_row[s]
        ]
        ok.sort(key=lambda s: float(sc_row[s]), reverse=True)
        chosen = ok[:3]
        slot_alloc = len(chosen) / 3.0

        w_map: dict[str, float] = {}
        if chosen:
            w_map.update(_cap_and_normalize({s: 1.0 / float(v20_row[s]) for s in chosen}, max_w=0.35, target_sum=slot_alloc))

        rem = max(0.0, 0.95 - sum(w_map.values()))
        if rem > 0.10:
            # Park idle slots in trending sovereign bond ETFs (capped at 35% each per risk/limits.md)
            b_ok = [
                b
                for b in ["511010.SH", "511260.SH"]
                if b in close.columns and pd.notna(c_row[b]) and pd.notna(m_row[b]) and c_row[b] > m_row[b]
            ]
            if b_ok:
                b_w = _cap_and_normalize({b: 1.0 for b in b_ok}, max_w=0.35, target_sum=min(rem, len(b_ok) * 0.35))
                w_map.update(b_w)
        rows.append(w_map)

    return pd.DataFrame(rows, index=close.index, columns=close.columns).fillna(0.0)
