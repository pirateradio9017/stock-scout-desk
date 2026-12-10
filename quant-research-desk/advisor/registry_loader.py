"""Unified Strategy Module Registry Loader & Feature-Flag Validator (Section 3.5 Contract).

Provides deterministic metadata validation, hard risk-compliance assertions, and safe
one-click rollback switches (`off` / `shadow` / `active`) via JSON config or environment
override (`QL_STRATEGY_MODE_<STRATEGY_ID>`).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

REGISTRY_PATH = Path(__file__).resolve().parent / "strategy_registry.json"

ALLOWED_MODES = frozenset({"off", "shadow", "active"})
ALLOWED_PRIORITIES = frozenset({"P0", "P1", "P2", "P3"})
ALLOWED_TARGETS = frozenset({"stock-scout-desk", "stock-trading-desk", "both"})


class StrategyRegistryError(ValueError):
    """Raised when a strategy registry entry violates safety or schema contracts."""


def load_registry(path: Path | None = None) -> dict[str, Any]:
    """Load and validate the strategy registry JSON file."""
    target = path or REGISTRY_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    validate_registry(raw)
    return raw


def validate_registry(data: dict[str, Any]) -> None:
    """Enforce Section 3.5 schema and zero-tolerance risk-gate invariants."""
    if not isinstance(data, dict):
        raise StrategyRegistryError("Registry payload must be a JSON object")
    allowed_roles = set(data.get("allowed_roles_enum") or [])
    if not allowed_roles:
        raise StrategyRegistryError("Registry missing non-empty allowed_roles_enum")

    strategies = data.get("strategies")
    if not isinstance(strategies, list) or not strategies:
        raise StrategyRegistryError("Registry missing non-empty strategies list")

    seen_ids: set[str] = set()
    for idx, entry in enumerate(strategies):
        if not isinstance(entry, dict):
            raise StrategyRegistryError(f"Entry #{idx} is not an object")
        sid = str(entry.get("strategy_id") or "").strip()
        if not sid:
            raise StrategyRegistryError(f"Entry #{idx} missing strategy_id")
        if sid in seen_ids:
            raise StrategyRegistryError(f"Duplicate strategy_id: {sid}")
        seen_ids.add(sid)

        if entry.get("priority") not in ALLOWED_PRIORITIES:
            raise StrategyRegistryError(f"{sid}: invalid priority {entry.get('priority')!r}")
        if entry.get("desk_target") not in ALLOWED_TARGETS:
            raise StrategyRegistryError(f"{sid}: invalid desk_target {entry.get('desk_target')!r}")
        if entry.get("module_role") not in allowed_roles:
            raise StrategyRegistryError(f"{sid}: invalid module_role {entry.get('module_role')!r}")
        if entry.get("mode") not in ALLOWED_MODES:
            raise StrategyRegistryError(f"{sid}: invalid mode {entry.get('mode')!r}")

        try:
            causal_lag = int(entry.get("causal_lag_bars", 0))
        except (TypeError, ValueError) as exc:
            raise StrategyRegistryError(f"{sid}: invalid causal_lag_bars") from exc
        if isinstance(entry.get("causal_lag_bars"), bool) or causal_lag < 1:
            raise StrategyRegistryError(f"{sid}: causal_lag_bars must be >= 1")

        def _req_finite(mapping: dict[str, Any], key: str, default: float) -> float:
            raw = mapping.get(key, default)
            if isinstance(raw, bool):
                raise StrategyRegistryError(f"{sid}: invalid {key}")
            try:
                val = float(raw)
            except (TypeError, ValueError) as exc:
                raise StrategyRegistryError(f"{sid}: invalid {key}") from exc
            if val != val or val in (float("inf"), float("-inf")):
                raise StrategyRegistryError(f"{sid}: non-finite {key}")
            return val

        friction = entry.get("friction_model") or {}
        if _req_finite(friction, "us_roundtrip_bps", 0.0) < 20.0:
            raise StrategyRegistryError(f"{sid}: us_roundtrip_bps must be >= 20")
        if _req_finite(friction, "cn_roundtrip_bps", 0.0) < 20.0:
            raise StrategyRegistryError(f"{sid}: cn_roundtrip_bps must be >= 20")
        if _req_finite(friction, "cn_min_commission_cny", 0.0) < 5.0:
            raise StrategyRegistryError(f"{sid}: cn_min_commission_cny must be >= 5")
        if friction.get("cn_t_plus_1") is not True:
            raise StrategyRegistryError(f"{sid}: cn_t_plus_1 must be True")

        comp = entry.get("risk_gate_compliance") or {}
        if comp.get("research_only_no_execution") is not True:
            raise StrategyRegistryError(f"{sid}: research_only_no_execution must be True")
        if comp.get("crypto_excluded") is not True:
            raise StrategyRegistryError(f"{sid}: crypto_excluded must be True")
        max_lev = _req_finite(comp, "max_leverage", 99.0)
        if max_lev <= 0.0 or max_lev > 1.0:
            raise StrategyRegistryError(f"{sid}: max_leverage must be in (0, 1.0]")
        if comp.get("unbounded_short_risk") is not False:
            raise StrategyRegistryError(f"{sid}: unbounded_short_risk must be False")


def get_strategy_entry(strategy_id: str, path: Path | None = None) -> dict[str, Any] | None:
    """Return validated metadata dict for a given strategy_id, or None if absent."""
    reg = load_registry(path)
    for entry in reg["strategies"]:
        if entry["strategy_id"] == strategy_id:
            return dict(entry)
    return None


def get_strategy_mode(strategy_id: str, *, default: str = "off", path: Path | None = None) -> str:
    """Resolve active execution mode (`off` | `shadow` | `active`) with env override support."""
    env_key = f"QL_STRATEGY_MODE_{strategy_id.upper()}"
    env_val = os.environ.get(env_key, "").strip().lower()
    if env_val in ALLOWED_MODES:
        return env_val
    entry = get_strategy_entry(strategy_id, path=path)
    if entry is None:
        return default
    return str(entry.get("mode") or default)


def is_strategy_active(strategy_id: str, *, path: Path | None = None) -> bool:
    """Return True strictly when strategy mode is `active` (shadow/off return False)."""
    return get_strategy_mode(strategy_id, path=path) == "active"


def get_forbidden_tags(path: Path | None = None) -> frozenset[str]:
    """Return permanently banned strategy tags codified from Section 3.4."""
    reg = load_registry(path)
    return frozenset(str(t).strip().lower() for t in (reg.get("forbidden_strategy_tags") or []))
