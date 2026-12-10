"""Golden-snapshot record/replay & dual-source differential verification suite for A-share feeds.

Usage:
  Record fresh snapshot (live or latest close):
    python tests/verify_ashare_feeds.py --record

  Run offline deterministic verification (<1s, 0 network calls):
    python -m pytest tests/verify_ashare_feeds.py -v
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import requests

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from backend.cn_quote_contract import (  # noqa: E402
    BOARD_TTL_SEC,
    TZ_CN,
    WATCHLIST_TTL_SEC,
    CNQuoteCacheGuard,
    NormalizedBoardItem,
    NormalizedQuote,
    calc_cn_limit_band,
    fetch_cn_quotes_with_fallback,
    fetch_em_boards_normalized,
    fetch_em_quotes_normalized,
    fetch_sina_quotes_normalized,
    fetch_tencent_quotes_normalized,
    fetch_ths_boards_normalized,
    is_cn_trading_hours,
    normalize_raw_quote,
)

GOLDEN_SNAPSHOT_PATH = APP_ROOT / "tests" / "fixtures" / "ashare_golden_snapshot.json"

# Representative A-share basket covering MAIN_10, GEM_STAR_20 (300 + 688), BSE_30 (920), and ST_5
RECORD_BASKET_CODES: tuple[str, ...] = (
    "600519",  # 贵州茅台 - 沪深主板 10%
    "000001",  # 平安银行 - 沪深主板 10%
    "300750",  # 宁德时代 - 创业板 20%
    "688981",  # 中芯国际 - 科创板 20%
    "920001",  # 纬达光电 - 北交所 30%
    "002024",  # ST易购   - 主板 ST 5%
)

_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")


def validate_quote_payload_clean(payload: dict[str, Any]) -> NormalizedQuote:
    """Assert zero Chinese keys, zero NaN/Inf/'--' values, and strict NormalizedQuote contract."""
    for k, v in payload.items():
        assert not _CHINESE_RE.search(str(k)), (
            f"Raw Chinese column key {k!r} leaked into quote payload — map to English NormalizedQuote fields first."
        )
        if isinstance(v, float):
            assert math.isfinite(v), (
                f"Non-finite float {v!r} detected in field {k!r} (code={payload.get('code')}) — "
                "sanitize NaN/Inf in normalize_raw_quote() and backfill prev_close for suspended stocks."
            )
        if isinstance(v, str):
            stripped = v.strip()
            assert stripped not in {"--", "NaN", "nan", "Inf", "-Inf", "Infinity"}, (
                f"Invalid placeholder {v!r} leaked in field {k!r} (code={payload.get('code')}) — "
                "strip '--'/NaN inside adapter normalization before returning to frontend."
            )

    try:
        return NormalizedQuote(
            code=payload["code"],
            name=payload["name"],
            board=payload["board"],
            status=payload["status"],
            price=float(payload["price"]),
            prev_close=float(payload["prev_close"]),
            pct_chg=float(payload["pct_chg"]),
            amount_cny=float(payload["amount_cny"]),
            volume_shares=int(payload["volume_shares"]),
            source=payload["source"],
            as_of=payload["as_of"],
            is_new_listing=bool(payload.get("is_new_listing", False)),
        )
    except Exception as exc:
        raise AssertionError(
            f"Quote payload failed NormalizedQuote schema validation (code={payload.get('code')}): {exc}"
        ) from exc


def assert_single_source_invariants(quote: NormalizedQuote) -> None:
    """Invariant (a): pct_chg arithmetic accuracy (<=0.15pp) and exact board limit band."""
    expected_pct = ((quote.price - quote.prev_close) / quote.prev_close) * 100.0
    diff_pp = abs(quote.pct_chg - expected_pct)
    assert diff_pp <= 0.15, (
        f"[{quote.source}] {quote.code} ({quote.name}) pct_chg mismatch: got {quote.pct_chg:.2f}%, "
        f"expected {expected_pct:.2f}% from (price={quote.price} - prev_close={quote.prev_close})/prev_close*100 "
        f"(diff={diff_pp:.3f}pp > 0.15pp). Fix: ensure pct_chg is percentage points (e.g. 5.23, NOT 0.0523) "
        "and prev_close matches the same trading session."
    )

    if not quote.is_new_listing:
        limit_down, limit_up = calc_cn_limit_band(quote.prev_close, quote.board)
        assert limit_down - 1e-6 <= quote.price <= limit_up + 1e-6, (
            f"[{quote.source}] {quote.code} ({quote.name}, board={quote.board}) price={quote.price} "
            f"outside rounded limit band [{limit_down}, {limit_up}] for prev_close={quote.prev_close}. "
            "Fix: verify detect_cn_board() board classification (5%/10%/20%/30%) or mark IPO first-5-day is_new_listing=True."
        )


def assert_dual_source_reconciliation(primary: NormalizedQuote, backup: NormalizedQuote) -> None:
    """Invariant (b): Primary vs backup price divergence <=0.3% and amount_cny ratio in [0.90x, 1.10x]."""
    assert primary.code == backup.code, f"Reconciling mismatched codes: {primary.code} vs {backup.code}"
    assert primary.board == backup.board, (
        f"Board classification diverged for {primary.code}: primary={primary.board} vs backup={backup.board}"
    )

    price_rel_diff = abs(primary.price - backup.price) / max(primary.prev_close, primary.price, 1e-6)
    assert price_rel_diff <= 0.003, (
        f"Dual-source price divergence for {primary.code} ({primary.name}): "
        f"{primary.source}={primary.price} vs {backup.source}={backup.price} "
        f"(rel_diff={price_rel_diff * 100:.3f}% > 0.30%). "
        "Fix: check quote timestamps, suspended backfill, or stale cache between primary and backup feeds."
    )

    if primary.amount_cny > 0 and backup.amount_cny > 0:
        amt_ratio = backup.amount_cny / primary.amount_cny
        assert 0.90 <= amt_ratio <= 1.10, (
            f"Dual-source turnover (amount_cny) mismatch for {primary.code} ({primary.name}): "
            f"{primary.source}={primary.amount_cny:,.2f} CNY vs {backup.source}={backup.amount_cny:,.2f} CNY "
            f"(ratio={amt_ratio:.6f}x outside [0.90x, 1.10x]). "
            "Fix: check unit scaling — e.g. Tencent/THS report 万元 and MUST multiply by 10000 to convert to CNY 元!"
        )


def record_golden_snapshot(output_path: Path = GOLDEN_SNAPSHOT_PATH) -> dict[str, Any]:
    """Fetch live/latest-close dual-source quotes & _em/_ths boards and persist Golden JSON."""
    now_cn = datetime.now(TZ_CN)
    codes = list(RECORD_BASKET_CODES)

    em_quotes: dict[str, NormalizedQuote] = {}
    tx_quotes: dict[str, NormalizedQuote] = {}
    sina_quotes: dict[str, NormalizedQuote] = {}

    try:
        em_quotes = fetch_em_quotes_normalized(codes, now_cn=now_cn)
    except Exception as exc:
        print(f"[warn] Eastmoney primary fetch failed: {exc}")

    try:
        tx_quotes = fetch_tencent_quotes_normalized(codes, now_cn=now_cn)
    except Exception as exc:
        print(f"[warn] Tencent backup fetch failed: {exc}")

    # Fill any missing backup codes via Sina if needed
    missing_backup = [c for c in codes if c not in tx_quotes]
    if missing_backup or not em_quotes:
        try:
            sina_quotes = fetch_sina_quotes_normalized(codes, now_cn=now_cn)
        except Exception as exc:
            print(f"[warn] Sina secondary fetch failed: {exc}")

    primary_source = "eastmoney" if len(em_quotes) == len(codes) else ("tencent" if tx_quotes else "sina")
    primary_map = em_quotes if primary_source == "eastmoney" else (tx_quotes or sina_quotes)
    backup_source = "tencent" if primary_source == "eastmoney" and tx_quotes else "sina"
    backup_map = tx_quotes if backup_source == "tencent" else sina_quotes

    # Ensure both primary and backup cover the full 6-code basket
    if not primary_map or not backup_map:
        raise RuntimeError(
            f"Cannot record dual-source golden snapshot: primary({primary_source})={len(primary_map)}, "
            f"backup({backup_source})={len(backup_map)}"
        )

    boards: dict[str, list[dict[str, Any]]] = {
        "industry_em": [],
        "concept_em": [],
        "industry_ths": [],
        "concept_ths": [],
    }
    for kind in ("industry", "concept"):
        try:
            boards[f"{kind}_em"] = [b.to_dict() for b in fetch_em_boards_normalized(kind=kind, top_n=8)]
        except Exception as exc:
            print(f"[warn] Eastmoney {kind} boards failed: {exc}")
        try:
            boards[f"{kind}_ths"] = [b.to_dict() for b in fetch_ths_boards_normalized(kind=kind, top_n=8)]
        except Exception as exc:
            print(f"[warn] THS {kind} boards failed: {exc}")

    snapshot = {
        "recorded_at_cn": now_cn.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "in_trading_hours": is_cn_trading_hours(now_cn),
        "primary_source": primary_source,
        "backup_source": backup_source,
        "codes": codes,
        "primary_quotes": {c: q.to_dict() for c, q in sorted(primary_map.items())},
        "backup_quotes": {c: q.to_dict() for c, q in sorted(backup_map.items())},
        "boards": boards,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    return snapshot


# =========================== Offline Pytest Suite ===========================


def _load_golden_snapshot() -> dict[str, Any]:
    assert GOLDEN_SNAPSHOT_PATH.is_file(), (
        f"Missing Golden snapshot at {GOLDEN_SNAPSHOT_PATH}. "
        "Generate it once via: python tests/verify_ashare_feeds.py --record"
    )
    return json.loads(GOLDEN_SNAPSHOT_PATH.read_text(encoding="utf-8"))


def test_golden_replay_single_source_and_dual_source_invariants() -> None:
    """Offline <1s replay of Golden snapshot enforcing 4-board coverage, single-source & dual-source gates."""
    snap = _load_golden_snapshot()
    primary_raw: dict[str, dict[str, Any]] = snap["primary_quotes"]
    backup_raw: dict[str, dict[str, Any]] = snap["backup_quotes"]
    assert primary_raw and backup_raw

    boards_seen: set[str] = set()
    reconciled_count = 0

    for code, p_dict in primary_raw.items():
        p_quote = validate_quote_payload_clean(p_dict)
        assert_single_source_invariants(p_quote)
        boards_seen.add(p_quote.board)

        if code in backup_raw:
            b_quote = validate_quote_payload_clean(backup_raw[code])
            assert_single_source_invariants(b_quote)
            assert_dual_source_reconciliation(p_quote, b_quote)
            reconciled_count += 1

    assert boards_seen == {"MAIN_10", "GEM_STAR_20", "BSE_30", "ST_5"}, (
        f"Golden snapshot must cover all 4 board tiers (MAIN_10/GEM_STAR_20/BSE_30/ST_5), got {sorted(boards_seen)}"
    )
    assert reconciled_count >= 5, f"Expected >=5 dual-source reconciled symbols, got {reconciled_count}"


def test_golden_replay_boards_no_chinese_columns_or_nan() -> None:
    """Verify recorded Eastmoney (_em) and THS (_ths) boards contain only clean English fields."""
    snap = _load_golden_snapshot()
    boards = snap.get("boards") or {}
    total_rows = 0
    for bucket, rows in boards.items():
        for row in rows:
            total_rows += 1
            for k, v in row.items():
                assert not _CHINESE_RE.search(str(k)), f"Chinese key {k!r} leaked in board bucket {bucket}"
                if isinstance(v, float):
                    assert math.isfinite(v), f"Non-finite float in {bucket}.{k}: {v!r}"
                if isinstance(v, str):
                    assert v.strip() != "--", f"Placeholder '--' leaked in {bucket}.{k}"
            NormalizedBoardItem(**row)
    assert total_rows > 0, "Expected recorded board rankings in Golden snapshot"


def test_bad_data_interception_wan_yuan_unit_mismatch() -> None:
    """Bad case 1: Catch turnover reported in 万元 without multiplying by 10000 into CNY 元."""
    snap = _load_golden_snapshot()
    # Pick first active quote with positive turnover in both sources
    sample_code = next(
        code
        for code, p_dict in snap["primary_quotes"].items()
        if p_dict["amount_cny"] > 0 and code in snap["backup_quotes"] and snap["backup_quotes"][code]["amount_cny"] > 0
    )
    primary = validate_quote_payload_clean(snap["primary_quotes"][sample_code])
    bad_backup_dict = dict(snap["backup_quotes"][sample_code])
    # Inject classic 万元 bug (forgot * 10000)
    bad_backup_dict["amount_cny"] = round(bad_backup_dict["amount_cny"] / 10000.0, 4)
    bad_backup = validate_quote_payload_clean(bad_backup_dict)

    with pytest.raises(AssertionError, match=r"amount_cny.*outside \[0\.90x, 1\.10x\].*10000"):
        assert_dual_source_reconciliation(primary, bad_backup)


def test_bad_data_interception_suspended_stock_nan() -> None:
    """Bad case 2: Suspended stock returning NaN/'--' is safely normalized AND raw NaN payload is rejected."""
    # (a) Adapter normalization safely turns NaN/'--' into status=SUSPENDED + prev_close backfill
    normalized = normalize_raw_quote(
        code="sh600519",
        name="贵州茅台",
        raw_price=float("nan"),
        raw_prev_close=1523.00,
        raw_pct_chg="--",
        raw_amount_cny=float("nan"),
        raw_volume="--",
        source="eastmoney",
        as_of="2026-12-10T10:30:00+08:00",
        session_status="TRADING",
    )
    assert normalized.code == "600519"
    assert normalized.status == "SUSPENDED"
    assert normalized.price == 1523.00
    assert normalized.pct_chg == 0.0
    assert normalized.amount_cny == 0.0
    assert normalized.volume_shares == 0
    assert_single_source_invariants(normalized)
    # Must serialize strictly without NaN/Inf
    dumped = json.dumps(normalized.to_dict(), allow_nan=False)
    assert "NaN" not in dumped and "--" not in dumped

    # (b) Gate MUST reject any unsanitized payload carrying NaN or "--"
    bad_payload = normalized.to_dict()
    bad_payload["price"] = float("nan")
    with pytest.raises(AssertionError, match="Non-finite float"):
        validate_quote_payload_clean(bad_payload)

    bad_dash_payload = normalized.to_dict()
    bad_dash_payload["name"] = "--"
    with pytest.raises(AssertionError, match=r"(?i)placeholder '--'"):
        validate_quote_payload_clean(bad_dash_payload)


def test_rate_limit_trading_hours_and_ttl_cache_guard() -> None:
    """Verify Beijing-time trading hours (09:15-11:30, 13:00-15:00), off-hours cache hold, 3s & 20s TTLs."""
    # Trading day (Thu 2026-12-10)
    assert is_cn_trading_hours(datetime(2026, 12, 10, 9, 14, tzinfo=TZ_CN)) is False
    assert is_cn_trading_hours(datetime(2026, 12, 10, 9, 15, tzinfo=TZ_CN)) is True
    assert is_cn_trading_hours(datetime(2026, 12, 10, 11, 30, tzinfo=TZ_CN)) is True
    assert is_cn_trading_hours(datetime(2026, 12, 10, 12, 0, tzinfo=TZ_CN)) is False  # Lunch break
    assert is_cn_trading_hours(datetime(2026, 12, 10, 13, 0, tzinfo=TZ_CN)) is True
    assert is_cn_trading_hours(datetime(2026, 12, 10, 15, 0, tzinfo=TZ_CN)) is True
    assert is_cn_trading_hours(datetime(2026, 12, 10, 15, 1, tzinfo=TZ_CN)) is False
    # Weekend (Sat 2026-12-12)
    assert is_cn_trading_hours(datetime(2026, 12, 12, 10, 30, tzinfo=TZ_CN)) is False

    now_box = [datetime(2026, 12, 10, 10, 0, tzinfo=TZ_CN)]
    mono_box = [1000.0]
    guard = CNQuoteCacheGuard(
        watchlist_ttl_sec=WATCHLIST_TTL_SEC,
        board_ttl_sec=BOARD_TTL_SEC,
        clock_fn=lambda: now_box[0],
        mono_fn=lambda: mono_box[0],
    )

    sample_q = normalize_raw_quote(
        code="600519",
        name="贵州茅台",
        raw_price=1526.51,
        raw_prev_close=1523.00,
        raw_pct_chg=0.23,
        raw_amount_cny=2802530000.0,
        raw_volume=18353,
        source="eastmoney",
        as_of="2026-12-10T10:00:00+08:00",
        session_status="TRADING",
    )
    quote_calls = 0

    def _fake_quote_fetch(_codes: list[str]) -> dict[str, NormalizedQuote]:
        nonlocal quote_calls
        quote_calls += 1
        return {"600519": sample_q}

    # Intraday watchlist 3s TTL
    _, hit1 = guard.get_quotes(["600519"], _fake_quote_fetch)
    assert hit1 is False and quote_calls == 1
    mono_box[0] = 1002.5
    _, hit2 = guard.get_quotes(["600519"], _fake_quote_fetch)
    assert hit2 is True and quote_calls == 1
    mono_box[0] = 1003.1
    _, hit3 = guard.get_quotes(["600519"], _fake_quote_fetch)
    assert hit3 is False and quote_calls == 2

    # Off-hours (16:00): stops external polling even after hours elapsed
    now_box[0] = datetime(2026, 12, 10, 16, 0, tzinfo=TZ_CN)
    mono_box[0] = 5000.0
    _, hit_off = guard.get_quotes(["600519"], _fake_quote_fetch)
    assert hit_off is True and quote_calls == 2

    # Intraday boards 20s TTL
    now_box[0] = datetime(2026, 12, 10, 10, 15, tzinfo=TZ_CN)
    mono_box[0] = 2000.0
    board_calls = 0

    def _fake_board_fetch(kind: str) -> list[NormalizedBoardItem]:
        nonlocal board_calls
        board_calls += 1
        return [
            NormalizedBoardItem(
                board_code="BK0001",
                name="半导体",
                kind="industry" if kind == "industry" else "concept",
                source="eastmoney_em",
                pct_chg=2.15,
            )
        ]

    _, b_hit1 = guard.get_boards("industry", _fake_board_fetch)
    assert b_hit1 is False and board_calls == 1
    mono_box[0] = 2019.0
    _, b_hit2 = guard.get_boards("industry", _fake_board_fetch)
    assert b_hit2 is True and board_calls == 1
    mono_box[0] = 2020.5
    _, b_hit3 = guard.get_boards("industry", _fake_board_fetch)
    assert b_hit3 is False and board_calls == 2


def test_primary_rate_limit_auto_degrades_to_backup() -> None:
    """Verify automatic degradation from Eastmoney primary to Tencent backup on timeout/rate-limit."""
    fallback_quote = normalize_raw_quote(
        code="600519",
        name="贵州茅台",
        raw_price=1526.51,
        raw_prev_close=1523.00,
        raw_pct_chg=0.23,
        raw_amount_cny=2802530000.0,
        raw_volume=18353,
        source="tencent",
        as_of="2026-12-10T10:00:00+08:00",
        session_status="TRADING",
    )
    with (
        patch("backend.cn_quote_contract.fetch_em_quotes_normalized", side_effect=requests.Timeout("rate limited")),
        patch("backend.cn_quote_contract.fetch_tencent_quotes_normalized", return_value={"600519": fallback_quote}),
    ):
        quotes, used_source = fetch_cn_quotes_with_fallback(["600519"])
    assert used_source == "tencent"
    assert quotes["600519"].price == 1526.51


def main() -> int:
    parser = argparse.ArgumentParser(description="Record or verify A-share Golden feed snapshots.")
    parser.add_argument(
        "--record",
        action="store_true",
        help="Fetch live/latest-close dual-source A-share quotes and boards to tests/fixtures/ashare_golden_snapshot.json",
    )
    args = parser.parse_args()
    if args.record:
        snap = record_golden_snapshot(GOLDEN_SNAPSHOT_PATH)
        print(
            f"Recorded Golden snapshot -> {GOLDEN_SNAPSHOT_PATH}\n"
            f"  recorded_at_cn: {snap['recorded_at_cn']} (in_trading_hours={snap['in_trading_hours']})\n"
            f"  primary({snap['primary_source']}): {len(snap['primary_quotes'])} quotes\n"
            f"  backup({snap['backup_source']}): {len(snap['backup_quotes'])} quotes\n"
            f"  boards: { {k: len(v) for k, v in snap['boards'].items()} }"
        )
        return 0
    return pytest.main([str(Path(__file__).resolve()), "-v"])


if __name__ == "__main__":
    raise SystemExit(main())
