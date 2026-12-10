"""Package stock-scout-desk + essential quant-research-desk runtime & data into a lean VPS tar.gz bundle."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
_BUNDLED_QUANT = APP_ROOT / "quant-research-desk"
QUANT_ROOT = _BUNDLED_QUANT if (_BUNDLED_QUANT / "advisor").is_dir() else (APP_ROOT.parent / "quant-research-desk")
OUT_PATH = APP_ROOT / "dist" / "stock-scout-desk-vps.tar.gz"

SKIP_DIR_NAMES = {".venv", "__pycache__", ".pytest_cache", ".git", "dist"}
LF_SUFFIXES = {".sh", ".service", ".py", ".js", ".json", ".toml", ".txt", ".html", ".example"}


def _add_file(tf: tarfile.TarFile, src: Path, arcname: str) -> int:
    data = src.read_bytes()
    if src.suffix.lower() in LF_SUFFIXES and b"\r\n" in data:
        data = data.replace(b"\r\n", b"\n")
    info = tarfile.TarInfo(name=arcname.replace("\\", "/"))
    info.size = len(data)
    info.mtime = int(src.stat().st_mtime)
    info.mode = 0o755 if src.suffix.lower() == ".sh" else 0o644
    tf.addfile(info, io.BytesIO(data))
    return len(data)


HOT_OUT_PATH = APP_ROOT / "dist" / "stock-scout-desk-hot.tar.gz"


def _add_tree(
    tf: tarfile.TarFile,
    src_dir: Path,
    arc_prefix: str,
    skip_files: set[str] | None = None,
) -> tuple[int, int]:
    files = 0
    total_bytes = 0
    if not src_dir.exists():
        return 0, 0
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        if any(part in SKIP_DIR_NAMES for part in p.parts):
            continue
        if skip_files and p.name in skip_files:
            continue
        rel = p.relative_to(src_dir)
        arc = f"{arc_prefix}/{rel.as_posix()}" if arc_prefix else rel.as_posix()
        total_bytes += _add_file(tf, p, arc)
        files += 1
    return files, total_bytes


def build_bundle(out_path: Path = OUT_PATH, *, hot_only: bool = False) -> dict[str, object]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    raw_bytes = 0

    with tarfile.open(out_path, "w:gz", compresslevel=6) as tf:
        # 1. stock-scout-desk code & config
        for rel_dir in ("backend", "frontend", "scripts", "deploy", "tests"):
            c, b = _add_tree(tf, APP_ROOT / rel_dir, rel_dir)
            file_count += c
            raw_bytes += b
        for rel_file in ("requirements.txt", "README.md"):
            fp = APP_ROOT / rel_file
            if fp.is_file():
                raw_bytes += _add_file(tf, fp, rel_file)
                file_count += 1
        # Include seed caches ONLY on full install; NEVER overwrite live VPS caches, snapshots or schedule configs during --hot upgrades!
        base_data_files: list[str] = []
        if not hot_only:
            base_data_files = [
                "data/schedule_config.json",
                "data/daily_picks/latest_US.json",
                "data/daily_picks/latest_CN.json",
                "data/cn_cluster_pe_cache.json",
                "data/cn_national_team_history.json",
                "data/cn_nt_periodic_cache.json",
                "data/news_zh_cache.json",
                "data/valuation_cache.json",
            ]
        for rel_file in base_data_files:
            fp = APP_ROOT / rel_file
            if fp.is_file():
                raw_bytes += _add_file(tf, fp, rel_file)
                file_count += 1
        if not hot_only:
            picks_dir = APP_ROOT / "data" / "daily_picks"
            for mkt_prefix in ("US_", "CN_"):
                dated_files = sorted(
                    p for p in picks_dir.glob(f"{mkt_prefix}????-??-??.json") if p.is_file()
                )
                if dated_files:
                    newest = dated_files[-1]
                    raw_bytes += _add_file(tf, newest, f"data/daily_picks/{newest.name}")
                    file_count += 1

        # 2. Essential quant-research-desk modules (preserve remote watchlist.json on hot upgrade)
        skip_adv = {"watchlist.json", "signal_journal.jsonl"} if hot_only else None
        for rel_dir in ("advisor", "desk", "scripts", "strategies", "risk"):
            c, b = _add_tree(
                tf,
                QUANT_ROOT / rel_dir,
                f"quant-research-desk/{rel_dir}",
                skip_files=skip_adv if rel_dir == "advisor" else None,
            )
            file_count += c
            raw_bytes += b

        data_dirs = (
            ("data/metadata", "data/universe")
            if hot_only
            else (
                "data/raw/us/1d",
                "data/raw/us/1h",
                "data/raw/cn/1d",
                "data/factors/fundamentals",
                "data/factors/batch10",
                "data/factors/us_wide_expansion",
                "data/factors/us_extra_expansion",
                "data/factors/cn_wide_160",
                "data/factors/cn_tech_expansion",
                "data/factors/cn_wide_expansion",
                "data/factors/cn_extra_expansion",
                "data/watchlist_cache",
                "data/metadata",
                "data/universe",
            )
        )
        for rel_data_dir in data_dirs:
            c, b = _add_tree(tf, QUANT_ROOT / rel_data_dir, f"quant-research-desk/{rel_data_dir}")
            file_count += c
            raw_bytes += b

        if not hot_only:
            # Top-level factor CSV/JSON files (macro & yield curves)
            factors_root = QUANT_ROOT / "data" / "factors"
            if factors_root.is_dir():
                for fp in sorted(factors_root.iterdir()):
                    if fp.is_file():
                        raw_bytes += _add_file(tf, fp, f"quant-research-desk/data/factors/{fp.name}")
                        file_count += 1

    compressed = out_path.stat().st_size
    return {
        "ok": True,
        "hot_only": hot_only,
        "bundle_path": str(out_path),
        "files": file_count,
        "raw_mb": round(raw_bytes / (1024 * 1024), 2),
        "compressed_mb": round(compressed / (1024 * 1024), 2),
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="Build VPS deployment bundle for Stock Scout Desk")
    parser.add_argument("--hot", action="store_true", help="Build fast code + snapshots hot-update bundle")
    args = parser.parse_args()
    target = HOT_OUT_PATH if args.hot else OUT_PATH
    print(json.dumps(build_bundle(target, hot_only=args.hot), ensure_ascii=False, indent=2))
