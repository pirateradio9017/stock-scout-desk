"""Expand 1d historical universe (US 15y x 130 symbols, CN 2014-present + absorbed delisted stocks)."""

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
    fetch_us_yfinance,
    save_batch_to_cache,
)
from desk.models import UniverseSymbol  # noqa: E402


US_LONG_UNIVERSE = [
    # Broad, Sector, Factor, Bond, Commodity & International ETFs (26)
    UniverseSymbol("US", "SPY", "SPDR S&P 500 ETF", "etf", correlation_cluster="US_BROAD"),
    UniverseSymbol("US", "QQQ", "Invesco QQQ Trust", "etf", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "IWM", "iShares Russell 2000 ETF", "etf", correlation_cluster="US_SMALL"),
    UniverseSymbol("US", "DIA", "SPDR Dow Jones ETF", "etf", correlation_cluster="US_BROAD"),
    UniverseSymbol("US", "SMH", "VanEck Semiconductor ETF", "etf", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "SOXX", "iShares Semiconductor ETF", "etf", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "XLK", "Technology Select Sector SPDR", "etf", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "XLF", "Financial Select Sector SPDR", "etf", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "XLE", "Energy Select Sector SPDR", "etf", correlation_cluster="US_ENERGY"),
    UniverseSymbol("US", "XLV", "Health Care Select Sector SPDR", "etf", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "XLI", "Industrial Select Sector SPDR", "etf", correlation_cluster="US_IND"),
    UniverseSymbol("US", "XLY", "Consumer Discretionary SPDR", "etf", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "XLP", "Consumer Staples SPDR", "etf", correlation_cluster="US_STAPLE"),
    UniverseSymbol("US", "XLU", "Utilities Select Sector SPDR", "etf", correlation_cluster="US_UTIL"),
    UniverseSymbol("US", "XLB", "Materials Select Sector SPDR", "etf", correlation_cluster="US_MAT"),
    UniverseSymbol("US", "IYR", "iShares U.S. Real Estate ETF", "etf", correlation_cluster="US_REIT"),
    UniverseSymbol("US", "KRE", "SPDR S&P Regional Banking ETF", "etf", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "XBI", "SPDR S&P Biotech ETF", "etf", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "ITA", "iShares U.S. Aerospace & Defense ETF", "etf", correlation_cluster="US_IND"),
    UniverseSymbol("US", "TLT", "iShares 20+ Year Treasury Bond ETF", "etf", correlation_cluster="US_RATES"),
    UniverseSymbol("US", "IEF", "iShares 7-10 Year Treasury Bond ETF", "etf", correlation_cluster="US_RATES"),
    UniverseSymbol("US", "GLD", "SPDR Gold Shares", "etf", correlation_cluster="US_COMMOD"),
    UniverseSymbol("US", "SLV", "iShares Silver Trust", "etf", correlation_cluster="US_COMMOD"),
    UniverseSymbol("US", "EFA", "iShares MSCI EAFE ETF", "etf", correlation_cluster="US_INTL"),
    UniverseSymbol("US", "EEM", "iShares MSCI Emerging Markets ETF", "etf", correlation_cluster="US_INTL"),
    UniverseSymbol("US", "HYG", "iShares iBoxx High Yield Corp Bond ETF", "etf", correlation_cluster="US_CREDIT"),
    # Semiconductors & Hardware (14)
    UniverseSymbol("US", "NVDA", "NVIDIA Corp", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "AMD", "Advanced Micro Devices", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "AVGO", "Broadcom Inc", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "MU", "Micron Technology", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "QCOM", "Qualcomm Inc", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "TSM", "Taiwan Semiconductor ADR", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "INTC", "Intel Corp", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "TXN", "Texas Instruments", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "AMAT", "Applied Materials", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "LRCX", "Lam Research", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "KLAC", "KLA Corp", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "ASML", "ASML Holding ADR", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "ADI", "Analog Devices", "equity", correlation_cluster="US_SEMI"),
    UniverseSymbol("US", "MRVL", "Marvell Technology", "equity", correlation_cluster="US_SEMI"),
    # Large-Cap Software, Cloud & Tech (11)
    UniverseSymbol("US", "AAPL", "Apple Inc", "equity", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "MSFT", "Microsoft Corp", "equity", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "ORCL", "Oracle Corp", "equity", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "CRM", "Salesforce Inc", "equity", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "ADBE", "Adobe Inc", "equity", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "INTU", "Intuit Inc", "equity", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "NOW", "ServiceNow Inc", "equity", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "CSCO", "Cisco Systems", "equity", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "IBM", "IBM Corp", "equity", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "ACN", "Accenture plc", "equity", correlation_cluster="US_TECH"),
    UniverseSymbol("US", "PANW", "Palo Alto Networks", "equity", correlation_cluster="US_TECH"),
    # Comm, Media & Internet (9)
    UniverseSymbol("US", "GOOGL", "Alphabet Inc", "equity", correlation_cluster="US_COMM"),
    UniverseSymbol("US", "META", "Meta Platforms", "equity", correlation_cluster="US_COMM"),
    UniverseSymbol("US", "NFLX", "Netflix Inc", "equity", correlation_cluster="US_COMM"),
    UniverseSymbol("US", "DIS", "Walt Disney Co", "equity", correlation_cluster="US_COMM"),
    UniverseSymbol("US", "CMCSA", "Comcast Corp", "equity", correlation_cluster="US_COMM"),
    UniverseSymbol("US", "T", "AT&T Inc", "equity", correlation_cluster="US_COMM"),
    UniverseSymbol("US", "VZ", "Verizon Communications", "equity", correlation_cluster="US_COMM"),
    UniverseSymbol("US", "TMUS", "T-Mobile US", "equity", correlation_cluster="US_COMM"),
    UniverseSymbol("US", "BKNG", "Booking Holdings", "equity", correlation_cluster="US_CONS"),
    # Consumer Discretionary & Staples (16)
    UniverseSymbol("US", "AMZN", "Amazon.com Inc", "equity", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "TSLA", "Tesla Inc", "equity", correlation_cluster="US_AUTO"),
    UniverseSymbol("US", "HD", "Home Depot", "equity", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "LOW", "Lowe's Companies", "equity", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "COST", "Costco Wholesale", "equity", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "WMT", "Walmart Inc", "equity", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "TGT", "Target Corp", "equity", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "MCD", "McDonald's Corp", "equity", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "SBUX", "Starbucks Corp", "equity", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "NKE", "Nike Inc", "equity", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "TJX", "TJX Companies", "equity", correlation_cluster="US_CONS"),
    UniverseSymbol("US", "PG", "Procter & Gamble", "equity", correlation_cluster="US_STAPLE"),
    UniverseSymbol("US", "KO", "Coca-Cola Co", "equity", correlation_cluster="US_STAPLE"),
    UniverseSymbol("US", "PEP", "PepsiCo Inc", "equity", correlation_cluster="US_STAPLE"),
    UniverseSymbol("US", "PM", "Philip Morris Intl", "equity", correlation_cluster="US_STAPLE"),
    UniverseSymbol("US", "MO", "Altria Group", "equity", correlation_cluster="US_STAPLE"),
    # Financials (14)
    UniverseSymbol("US", "JPM", "JPMorgan Chase", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "GS", "Goldman Sachs", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "BAC", "Bank of America", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "WFC", "Wells Fargo", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "C", "Citigroup Inc", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "MS", "Morgan Stanley", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "BLK", "BlackRock Inc", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "SCHW", "Charles Schwab", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "V", "Visa Inc", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "MA", "Mastercard Inc", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "AXP", "American Express", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "BRK-B", "Berkshire Hathaway B", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "CB", "Chubb Ltd", "equity", correlation_cluster="US_FIN"),
    UniverseSymbol("US", "MMC", "Marsh & McLennan", "equity", correlation_cluster="US_FIN"),
    # Healthcare (15)
    UniverseSymbol("US", "UNH", "UnitedHealth Group", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "LLY", "Eli Lilly", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "JNJ", "Johnson & Johnson", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "PFE", "Pfizer Inc", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "MRK", "Merck & Co", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "ABBV", "AbbVie Inc", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "TMO", "Thermo Fisher Scientific", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "ABT", "Abbott Laboratories", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "DHR", "Danaher Corp", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "ISRG", "Intuitive Surgical", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "AMGN", "Amgen Inc", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "GILD", "Gilead Sciences", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "REGN", "Regeneron Pharma", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "VRTX", "Vertex Pharma", "equity", correlation_cluster="US_HEALTH"),
    UniverseSymbol("US", "BMY", "Bristol-Myers Squibb", "equity", correlation_cluster="US_HEALTH"),
    # Industrials, Energy, Utilities & Materials (25)
    UniverseSymbol("US", "CAT", "Caterpillar Inc", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "BA", "Boeing Co", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "HON", "Honeywell Intl", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "GE", "GE Aerospace", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "UNP", "Union Pacific", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "UPS", "United Parcel Service", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "FDX", "FedEx Corp", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "LMT", "Lockheed Martin", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "RTX", "RTX Corp", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "NOC", "Northrop Grumman", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "DE", "Deere & Co", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "MMM", "3M Co", "equity", correlation_cluster="US_IND"),
    UniverseSymbol("US", "XOM", "Exxon Mobil", "equity", correlation_cluster="US_ENERGY"),
    UniverseSymbol("US", "CVX", "Chevron Corp", "equity", correlation_cluster="US_ENERGY"),
    UniverseSymbol("US", "COP", "ConocoPhillips", "equity", correlation_cluster="US_ENERGY"),
    UniverseSymbol("US", "SLB", "SLB (Schlumberger)", "equity", correlation_cluster="US_ENERGY"),
    UniverseSymbol("US", "EOG", "EOG Resources", "equity", correlation_cluster="US_ENERGY"),
    UniverseSymbol("US", "OXY", "Occidental Petroleum", "equity", correlation_cluster="US_ENERGY"),
    UniverseSymbol("US", "NEE", "NextEra Energy", "equity", correlation_cluster="US_UTIL"),
    UniverseSymbol("US", "DUK", "Duke Energy", "equity", correlation_cluster="US_UTIL"),
    UniverseSymbol("US", "SO", "Southern Co", "equity", correlation_cluster="US_UTIL"),
    UniverseSymbol("US", "FCX", "Freeport-McMoRan", "equity", correlation_cluster="US_MAT"),
    UniverseSymbol("US", "NEM", "Newmont Corp", "equity", correlation_cluster="US_MAT"),
    UniverseSymbol("US", "LIN", "Linde plc", "equity", correlation_cluster="US_MAT"),
    UniverseSymbol("US", "APD", "Air Products & Chemicals", "equity", correlation_cluster="US_MAT"),
]


CN_LONG_UNIVERSE = [
    # Broad, Sector & Commodity ETFs (16, exempt from stamp duty & ¥2 floor)
    UniverseSymbol("CN", "510300.SH", "沪深300ETF", "etf", correlation_cluster="CN_BROAD"),
    UniverseSymbol("CN", "510050.SH", "上证50ETF", "etf", correlation_cluster="CN_BROAD"),
    UniverseSymbol("CN", "510500.SH", "中证500ETF", "etf", correlation_cluster="CN_MID"),
    UniverseSymbol("CN", "512100.SH", "中证1000ETF", "etf", correlation_cluster="CN_SMALL"),
    UniverseSymbol("CN", "159915.SZ", "创业板ETF", "etf", correlation_cluster="CN_GROWTH"),
    UniverseSymbol("CN", "510880.SH", "红利ETF", "etf", correlation_cluster="CN_DIV"),
    UniverseSymbol("CN", "512480.SH", "半导体ETF", "etf", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "512760.SH", "芯片ETF", "etf", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "515000.SH", "科技ETF", "etf", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "512010.SH", "医药ETF", "etf", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "512800.SH", "银行ETF", "etf", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "512660.SH", "军工ETF", "etf", correlation_cluster="CN_DEFENSE"),
    UniverseSymbol("CN", "515790.SH", "光伏ETF", "etf", correlation_cluster="CN_SOLAR"),
    UniverseSymbol("CN", "512690.SH", "酒ETF", "etf", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "512880.SH", "证券ETF", "etf", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "518880.SH", "黄金ETF", "etf", correlation_cluster="CN_GOLD"),
    # Active Liquid A-Share Equities (44)
    UniverseSymbol("CN", "000001.SZ", "平安银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "600036.SH", "招商银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "601398.SH", "工商银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "601288.SH", "农业银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "601988.SH", "中国银行", "equity", correlation_cluster="CN_BANK"),
    UniverseSymbol("CN", "601318.SH", "中国平安", "equity", correlation_cluster="CN_INS"),
    UniverseSymbol("CN", "601601.SH", "中国太保", "equity", correlation_cluster="CN_INS"),
    UniverseSymbol("CN", "601628.SH", "中国人寿", "equity", correlation_cluster="CN_INS"),
    UniverseSymbol("CN", "600030.SH", "中信证券", "equity", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "300059.SZ", "东方财富", "equity", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "688008.SH", "澜起科技", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "603986.SH", "兆易创新", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "002371.SZ", "北方华创", "equity", correlation_cluster="CN_SEMI"),
    UniverseSymbol("CN", "002475.SZ", "立讯精密", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "601138.SH", "工业富联", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002415.SZ", "海康威视", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "000725.SZ", "京东方A", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "002230.SZ", "科大讯飞", "equity", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "300124.SZ", "汇川技术", "equity", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "300750.SZ", "宁德时代", "equity", correlation_cluster="CN_BATT"),
    UniverseSymbol("CN", "002594.SZ", "比亚迪", "equity", correlation_cluster="CN_AUTO"),
    UniverseSymbol("CN", "600104.SH", "上汽集团", "equity", correlation_cluster="CN_AUTO"),
    UniverseSymbol("CN", "601899.SH", "紫金矿业", "equity", correlation_cluster="CN_RES"),
    UniverseSymbol("CN", "600900.SH", "长江电力", "equity", correlation_cluster="CN_UTIL"),
    UniverseSymbol("CN", "601088.SH", "中国神华", "equity", correlation_cluster="CN_ENERGY"),
    UniverseSymbol("CN", "601857.SH", "中国石油", "equity", correlation_cluster="CN_ENERGY"),
    UniverseSymbol("CN", "600028.SH", "中国石化", "equity", correlation_cluster="CN_ENERGY"),
    UniverseSymbol("CN", "600276.SH", "恒瑞医药", "equity", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "300760.SZ", "迈瑞医疗", "equity", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "000858.SZ", "五粮液", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "000333.SZ", "美的集团", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "600690.SH", "海尔智家", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "000651.SZ", "格力电器", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "600887.SH", "伊利股份", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "601888.SH", "中国中免", "equity", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "601012.SH", "隆基绿能", "equity", correlation_cluster="CN_SOLAR"),
    UniverseSymbol("CN", "300274.SZ", "阳光电源", "equity", correlation_cluster="CN_SOLAR"),
    UniverseSymbol("CN", "600438.SH", "通威股份", "equity", correlation_cluster="CN_SOLAR"),
    UniverseSymbol("CN", "600031.SH", "三一重工", "equity", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "601668.SH", "中国建筑", "equity", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "600048.SH", "保利发展", "equity", correlation_cluster="CN_REAL"),
    UniverseSymbol("CN", "000002.SZ", "万科A", "equity", correlation_cluster="CN_REAL"),
    UniverseSymbol("CN", "600309.SH", "万华化学", "equity", correlation_cluster="CN_MAT"),
    UniverseSymbol("CN", "600406.SH", "国电南瑞", "equity", correlation_cluster="CN_UTIL"),
    # Absorbed / Merged Non-ST Delisted Stocks from cn_delisted_registry.csv (post-2014 survivorship mitigation)
    UniverseSymbol("CN", "600005.SH", "武钢股份", "equity", is_delisted=True, delisted_date="2017-02-14", correlation_cluster="CN_MAT"),
    UniverseSymbol("CN", "600068.SH", "葛洲坝", "equity", is_delisted=True, delisted_date="2021-09-13", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "600270.SH", "外运发展", "equity", is_delisted=True, delisted_date="2018-12-28", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "600317.SH", "营口港", "equity", is_delisted=True, delisted_date="2021-01-29", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "600723.SH", "首商股份", "equity", is_delisted=True, delisted_date="2021-10-22", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "600832.SH", "东方明珠", "equity", is_delisted=True, delisted_date="2015-05-20", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "600837.SH", "海通证券", "equity", is_delisted=True, delisted_date="2025-03-04", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "601299.SH", "中国北车", "equity", is_delisted=True, delisted_date="2015-05-20", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "601989.SH", "中国重工", "equity", is_delisted=True, delisted_date="2025-09-05", correlation_cluster="CN_DEFENSE"),
    UniverseSymbol("CN", "000024.SZ", "招商地产", "equity", is_delisted=True, delisted_date="2015-12-30", correlation_cluster="CN_REAL"),
    UniverseSymbol("CN", "000418.SZ", "小天鹅A", "equity", is_delisted=True, delisted_date="2019-06-21", correlation_cluster="CN_CONS"),
    UniverseSymbol("CN", "000562.SZ", "宏源证券", "equity", is_delisted=True, delisted_date="2015-01-26", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "000748.SZ", "长城信息", "equity", is_delisted=True, delisted_date="2017-01-18", correlation_cluster="CN_TECH"),
    UniverseSymbol("CN", "000916.SZ", "华北高速", "equity", is_delisted=True, delisted_date="2017-12-25", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "002013.SZ", "中航机电", "equity", is_delisted=True, delisted_date="2023-03-17", correlation_cluster="CN_DEFENSE"),
    UniverseSymbol("CN", "300186.SZ", "大华农", "equity", is_delisted=True, delisted_date="2015-11-02", correlation_cluster="CN_PHARMA"),
    UniverseSymbol("CN", "600705.SH", "中航产融", "equity", is_delisted=True, delisted_date="2025-05-27", correlation_cluster="CN_FIN"),
    UniverseSymbol("CN", "601028.SH", "玉龙股份", "equity", is_delisted=True, delisted_date="2025-05-27", correlation_cluster="CN_RES"),
    UniverseSymbol("CN", "601198.SH", "东兴证券", "equity", is_delisted=True, delisted_date="2026-10-19", correlation_cluster="CN_BROKER"),
    UniverseSymbol("CN", "603056.SH", "德邦股份", "equity", is_delisted=True, delisted_date="2026-03-31", correlation_cluster="CN_IND"),
    UniverseSymbol("CN", "000666.SZ", "经纬纺机", "equity", is_delisted=True, delisted_date="2023-10-26", correlation_cluster="CN_IND"),
]


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-us-1d", action="store_true", help="Skip fetching US 1d 15y")
    parser.add_argument("--skip-cn-1d", action="store_true", help="Skip fetching CN 1d 2014-present")
    parser.add_argument("--fetch-us-1h", action="store_true", help="Fetch US 1h 2y bars")
    args = parser.parse_args()

    summary: dict = {}

    # Fetch US 15y daily (130 symbols)
    if not args.skip_us_1d:
        us_frames = {}
        us_sources = []
        us_failed = {}
        for item in US_LONG_UNIVERSE:
            df, stale, src = fetch_us_yfinance(item.symbol, timeframe="1d", period="15y")
            us_sources.append(src)
            if stale:
                us_failed[item.symbol] = src
            else:
                us_frames[item.symbol] = df
        us_acc, us_meta = build_clean_dataset(
            US_LONG_UNIVERSE,
            us_frames,
            market="US",
            timeframe="1d",
            source=";".join(us_sources),
            feed_stale=(len(us_frames) == 0),
        )
        us_meta_path = save_batch_to_cache(us_acc, us_meta)
        summary["US_1d_15y"] = {
            "requested_count": len(US_LONG_UNIVERSE),
            "universe_count": us_meta.universe_count,
            "delisted_included": us_meta.delisted_included,
            "excluded_count": us_meta.excluded_blacklist_count,
            "excluded_reasons": us_meta.excluded_reasons,
            "failed_fetches": us_failed,
            "feed_stale": us_meta.feed_stale,
            "coverage_start": us_meta.coverage_start,
            "coverage_end": us_meta.coverage_end,
            "min_rows": min((len(v) for v in us_acc.values()), default=0),
            "max_rows": max((len(v) for v in us_acc.values()), default=0),
            "meta_path": str(us_meta_path),
        }

    # Optional US 2y 1h multi-timeframe expansion
    if args.fetch_us_1h:
        us_1h_frames = {}
        us_1h_sources = []
        us_1h_stale = False
        for item in US_LONG_UNIVERSE:
            df, stale, src = fetch_us_yfinance(item.symbol, timeframe="1h", period="2y")
            us_1h_sources.append(src)
            if stale:
                us_1h_stale = True
            else:
                us_1h_frames[item.symbol] = df
        us1h_acc, us1h_meta = build_clean_dataset(
            US_LONG_UNIVERSE,
            us_1h_frames,
            market="US",
            timeframe="1h",
            source=";".join(us_1h_sources),
            feed_stale=us_1h_stale,
        )
        us1h_meta_path = save_batch_to_cache(us1h_acc, us1h_meta)
        summary["US_1h_2y"] = {
            "universe_count": us1h_meta.universe_count,
            "excluded_count": us1h_meta.excluded_blacklist_count,
            "feed_stale": us1h_meta.feed_stale,
            "coverage_start": us1h_meta.coverage_start,
            "coverage_end": us1h_meta.coverage_end,
            "min_rows": min((len(v) for v in us1h_acc.values()), default=0),
            "meta_path": str(us1h_meta_path),
        }

    # Fetch CN 2014-present daily (active + delisted)
    if not args.skip_cn_1d:
        cn_frames = {}
        cn_sources = []
        cn_failed = {}
        for item in CN_LONG_UNIVERSE:
            df, stale, src = fetch_cn_akshare(
                item.symbol, timeframe="1d", start_date="20140101", asset_class=item.asset_class
            )
            cn_sources.append(src)
            if stale:
                cn_failed[item.symbol] = src
            else:
                cn_frames[item.symbol] = df
        cn_acc, cn_meta = build_clean_dataset(
            CN_LONG_UNIVERSE,
            cn_frames,
            market="CN",
            timeframe="1d",
            source=";".join(cn_sources),
            feed_stale=(len(cn_frames) == 0),
        )
        cn_meta_path = save_batch_to_cache(cn_acc, cn_meta)
        summary["CN_1d_2014"] = {
            "requested_count": len(CN_LONG_UNIVERSE),
            "universe_count": cn_meta.universe_count,
            "delisted_included": cn_meta.delisted_included,
            "excluded_count": cn_meta.excluded_blacklist_count,
            "excluded_reasons": cn_meta.excluded_reasons,
            "failed_fetches": cn_failed,
            "feed_stale": cn_meta.feed_stale,
            "fallback_tx_count": sum(1 for s in cn_sources if "tx_fallback" in s),
            "coverage_start": cn_meta.coverage_start,
            "coverage_end": cn_meta.coverage_end,
            "min_rows": min((len(v) for v in cn_acc.values()), default=0),
            "max_rows": max((len(v) for v in cn_acc.values()), default=0),
            "meta_path": str(cn_meta_path),
        }

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
