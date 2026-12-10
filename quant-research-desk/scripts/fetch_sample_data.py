"""Agent 1 data pipeline expansion: multi-timeframe US & CN cache + delisted registry."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from desk.data_engineer import (  # noqa: E402
    build_clean_dataset,
    fetch_cn_akshare,
    fetch_cn_delisted_registry,
    fetch_us_yfinance,
    save_batch_to_cache,
)
from desk.models import UniverseSymbol  # noqa: E402


def run_probe() -> dict:
    results: dict = {}

    # 1. US Universe (12 liquid stocks/ETFs + 1 deliberate BTC-USD blacklist check)
    us_universe = [
        UniverseSymbol(market="US", symbol="SPY", name="SPDR S&P 500 ETF", asset_class="etf", correlation_cluster="US_BROAD"),
        UniverseSymbol(market="US", symbol="QQQ", name="Invesco QQQ Trust", asset_class="etf", correlation_cluster="US_TECH"),
        UniverseSymbol(market="US", symbol="IWM", name="iShares Russell 2000 ETF", asset_class="etf", correlation_cluster="US_SMALL"),
        UniverseSymbol(market="US", symbol="SMH", name="VanEck Semiconductor ETF", asset_class="etf", correlation_cluster="US_SEMI"),
        UniverseSymbol(market="US", symbol="XLK", name="Technology Select Sector SPDR", asset_class="etf", correlation_cluster="US_TECH"),
        UniverseSymbol(market="US", symbol="XLF", name="Financial Select Sector SPDR", asset_class="etf", correlation_cluster="US_FIN"),
        UniverseSymbol(market="US", symbol="NVDA", name="NVIDIA Corp", asset_class="equity", correlation_cluster="US_SEMI"),
        UniverseSymbol(market="US", symbol="AMD", name="Advanced Micro Devices", asset_class="equity", correlation_cluster="US_SEMI"),
        UniverseSymbol(market="US", symbol="AAPL", name="Apple Inc", asset_class="equity", correlation_cluster="US_TECH"),
        UniverseSymbol(market="US", symbol="MSFT", name="Microsoft Corp", asset_class="equity", correlation_cluster="US_TECH"),
        UniverseSymbol(market="US", symbol="META", name="Meta Platforms", asset_class="equity", correlation_cluster="US_COMM"),
        UniverseSymbol(market="US", symbol="AMZN", name="Amazon.com Inc", asset_class="equity", correlation_cluster="US_CONS"),
        UniverseSymbol(market="US", symbol="BTC-USD", name="Bitcoin Blacklist Test", asset_class="crypto"),
    ]
    for tf, period in (("1d", "2y"), ("1h", "3mo"), ("15m", "1mo")):
        frames = {}
        sources = []
        any_stale = False
        for item in us_universe:
            if item.symbol == "BTC-USD":
                continue
            df, stale, src = fetch_us_yfinance(item.symbol, timeframe=tf, period=period)
            sources.append(src)
            if stale:
                any_stale = True
            else:
                frames[item.symbol] = df
        accepted, meta = build_clean_dataset(
            us_universe,
            frames,
            market="US",
            timeframe=tf,
            source=";".join(sources),
            feed_stale=any_stale,
        )
        meta_path = save_batch_to_cache(accepted, meta)
        results[f"US_{tf}"] = {
            "meta_path": str(meta_path),
            "universe_count": meta.universe_count,
            "excluded_blacklist_count": meta.excluded_blacklist_count,
            "feed_stale": meta.feed_stale,
            "coverage_start": meta.coverage_start,
            "coverage_end": meta.coverage_end,
            "symbols": sorted(accepted.keys()),
            "min_rows": min((len(v) for v in accepted.values()), default=0),
            "max_rows": max((len(v) for v in accepted.values()), default=0),
            "gap_count": len(meta.gap_flags),
        }

    # 2. CN Delisted Registry (official SH + SZ)
    delisted_df, delist_path, delist_note = fetch_cn_delisted_registry()
    results["CN_DELISTED_REGISTRY"] = {
        "note": delist_note,
        "count": len(delisted_df),
        "path": str(delist_path) if delist_path else None,
    }

    # 3. CN Universe (10 liquid ETFs & equities + 1 deliberate *ST blacklist check)
    cn_universe = [
        UniverseSymbol(market="CN", symbol="512480.SH", name="半导体ETF", asset_class="etf", correlation_cluster="CN_SEMI"),
        UniverseSymbol(market="CN", symbol="510300.SH", name="沪深300ETF", asset_class="etf", correlation_cluster="CN_BROAD"),
        UniverseSymbol(market="CN", symbol="159915.SZ", name="创业板ETF", asset_class="etf", correlation_cluster="CN_GROWTH"),
        UniverseSymbol(market="CN", symbol="000001.SZ", name="平安银行", asset_class="equity", correlation_cluster="CN_BANK"),
        UniverseSymbol(market="CN", symbol="600036.SH", name="招商银行", asset_class="equity", correlation_cluster="CN_BANK"),
        UniverseSymbol(market="CN", symbol="688008.SH", name="澜起科技", asset_class="equity", correlation_cluster="CN_SEMI"),
        UniverseSymbol(market="CN", symbol="300750.SZ", name="宁德时代", asset_class="equity", correlation_cluster="CN_BATT"),
        UniverseSymbol(market="CN", symbol="002475.SZ", name="立讯精密", asset_class="equity", correlation_cluster="CN_TECH"),
        UniverseSymbol(market="CN", symbol="601899.SH", name="紫金矿业", asset_class="equity", correlation_cluster="CN_RES"),
        UniverseSymbol(market="CN", symbol="600276.SH", name="恒瑞医药", asset_class="equity", correlation_cluster="CN_PHARMA"),
        UniverseSymbol(market="CN", symbol="000999.SZ", name="*ST黑名单测试", asset_class="equity"),
    ]
    for tf in ("1d", "15m"):
        frames = {}
        sources = []
        any_stale = False
        for item in cn_universe:
            if "ST" in item.name:
                continue
            df, stale, src = fetch_cn_akshare(
                item.symbol, timeframe=tf, start_date="20240101", asset_class=item.asset_class
            )
            sources.append(src)
            if stale:
                any_stale = True
            else:
                frames[item.symbol] = df
        accepted, meta = build_clean_dataset(
            cn_universe,
            frames,
            market="CN",
            timeframe=tf,
            source=";".join(sources),
            feed_stale=any_stale,
        )
        meta_path = save_batch_to_cache(accepted, meta)
        fallback_used = [s for s in sources if "tx_fallback" in s]
        results[f"CN_{tf}"] = {
            "meta_path": str(meta_path),
            "universe_count": meta.universe_count,
            "excluded_blacklist_count": meta.excluded_blacklist_count,
            "feed_stale": meta.feed_stale,
            "fallback_tx_symbols": fallback_used,
            "coverage_start": meta.coverage_start,
            "coverage_end": meta.coverage_end,
            "symbols": sorted(accepted.keys()),
            "min_rows": min((len(v) for v in accepted.values()), default=0),
            "max_rows": max((len(v) for v in accepted.values()), default=0),
            "gap_count": len(meta.gap_flags),
        }

    return results


if __name__ == "__main__":
    summary = run_probe()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
