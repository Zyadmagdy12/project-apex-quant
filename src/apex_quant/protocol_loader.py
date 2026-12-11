"""Strict, read-only loader for ``protocol.lock.json``.

The loader fails closed: missing or extra required keys, wrong JSON types,
duplicate keys, non-finite numbers, altered locked values, and internally
inconsistent derived counts all raise :class:`ProtocolLockError`.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

PROTOCOL_FILENAME = "protocol.lock.json"
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROTOCOL_PATH = REPO_ROOT / PROTOCOL_FILENAME

REQUIRED_TOP_LEVEL_KEYS: tuple[str, ...] = (
    "schema_version",
    "project",
    "status",
    "calendar",
    "clock_and_label",
    "loss_and_metrics",
    "cash_and_macro",
    "accounting_and_costs",
    "missing_data_policy",
    "models",
    "conformal_defensive",
    "bootstrap",
    "promotion_gates",
    "isolation_and_audit",
)

# (dotted path, expected python type). ``float`` accepts only real floats;
# ``int`` rejects bool. Strings are checked for exact value separately.
_TYPED_FIELDS: tuple[tuple[str, type | tuple[type, ...]], ...] = (
    ("schema_version", str),
    ("status", str),
    ("calendar.exchange", str),
    ("calendar.warmup_start", str),
    ("calendar.warmup_end", str),
    ("calendar.sample_start", str),
    ("calendar.sample_end", str),
    ("calendar.expected_warmup_sessions", int),
    ("calendar.expected_primary_trades", int),
    ("calendar.expected_primary_daily_returns", int),
    ("calendar.expected_defensive_trades", int),
    ("calendar.primary_phase_k", int),
    ("calendar.exceptional_closures", list),
    ("clock_and_label.hold_sessions", int),
    ("loss_and_metrics.epsilon_variance", float),
    ("loss_and_metrics.primary_vol_target", float),
    ("loss_and_metrics.sensitivity_vol_target", float),
    ("loss_and_metrics.leverage_cap", float),
    ("cash_and_macro.pit_lag_sessions", int),
    ("accounting_and_costs.baseline_one_way_cost_bps", float),
    ("models.primary_benchmark.min_mature_labels", int),
    ("models.primary_benchmark.fallback_and_tie_break_lambda", float),
    ("conformal_defensive.window_size", int),
    ("conformal_defensive.order_statistic_rank", int),
    ("conformal_defensive.start_trade_k0", int),
    ("conformal_defensive.one_sided_alpha", float),
    ("bootstrap.replicates", int),
    ("bootstrap.seed", int),
    ("bootstrap.primary_block_length", int),
    ("bootstrap.truncate_to_periods", int),
    ("isolation_and_audit.heldout_vault_dir", str),
    ("isolation_and_audit.dev_read_vault_behavior", str),
)

# Values that the frozen protocol fixes exactly. Any change is a hard error.
_LOCKED_VALUES: dict[str, Any] = {
    "calendar.exchange": "XNYS",
    "calendar.warmup_start": "2015-01-02",
    "calendar.warmup_end": "2017-12-29",
    "calendar.sample_start": "2015-01-02",
    "calendar.sample_end": "2026-11-30",
    "calendar.expected_warmup_sessions": 755,
    "calendar.expected_primary_trades": 447,
    "calendar.expected_primary_daily_returns": 2235,
    "calendar.expected_defensive_trades": 342,
    "calendar.primary_phase_k": 0,
    "calendar.exceptional_closures": ["2018-12-05", "2025-01-09"],
    "clock_and_label.hold_sessions": 5,
    "loss_and_metrics.epsilon_variance": 1e-10,
    "loss_and_metrics.primary_vol_target": 0.08,
    "loss_and_metrics.sensitivity_vol_target": 0.1,
    "loss_and_metrics.leverage_cap": 1.0,
    "cash_and_macro.pit_lag_sessions": 2,
    "accounting_and_costs.baseline_one_way_cost_bps": 5.0,
    "models.primary_benchmark.min_mature_labels": 104,
    "models.primary_benchmark.fallback_and_tie_break_lambda": 0.94,
    "conformal_defensive.window_size": 104,
    "conformal_defensive.order_statistic_rank": 95,
    "conformal_defensive.start_trade_k0": 106,
    "conformal_defensive.one_sided_alpha": 0.1,
    "bootstrap.replicates": 10000,
    "bootstrap.seed": 42,
    "bootstrap.primary_block_length": 6,
    "bootstrap.truncate_to_periods": 447,
    "isolation_and_audit.heldout_vault_dir": "vault_heldout",
    "isolation_and_audit.dev_read_vault_behavior": "HARD_ERROR",
}

# Exact milestone table for primary phase k=0 (freeze / MOC entry / maturity).
_LOCKED_MILESTONES: dict[str, dict[str, Any]] = {
    "trade_1": {"freeze": "2018-01-02", "entry_moc": "2018-01-03", "exit_maturity": "2018-01-10"},
    "trade_104": {"freeze": "2020-01-21", "entry_moc": "2020-01-22", "exit_maturity": "2020-01-29"},
    "trade_105": {
        "freeze": "2020-01-28",
        "entry_moc": "2020-01-29",
        "exit_maturity": "2020-02-05",
        "mature_scores_at_freeze": 103,
    },
    "trade_106_first_defensive": {
        "freeze": "2020-02-04",
        "entry_moc": "2020-02-05",
        "exit_maturity": "2020-02-12",
        "mature_scores_at_freeze": 104,
    },
    "trade_447_last_complete": {"freeze": "2026-11-16", "entry_moc": "2026-11-17", "exit_maturity": "2026-11-24"},
}


class ProtocolLockError(ValueError):
    """Raised when protocol.lock.json is missing, malformed, or altered."""


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thaw(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thaw(v) for v in value]
    return value


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ProtocolLockError(f"duplicate key in protocol lock: {key!r}")
        out[key] = value
    return out


def _reject_non_finite(token: str) -> None:
    raise ProtocolLockError(f"non-finite JSON number not allowed: {token}")


def _lookup(data: Mapping[str, Any], dotted: str) -> Any:
    node: Any = data
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise ProtocolLockError(f"missing required field: {dotted}")
        node = node[part]
    return node


def _check_type(dotted: str, value: Any, expected: type | tuple[type, ...]) -> None:
    types = expected if isinstance(expected, tuple) else (expected,)
    if isinstance(value, bool) or not isinstance(value, types):
        names = "/".join(t.__name__ for t in types)
        raise ProtocolLockError(f"{dotted}: expected {names}, got {type(value).__name__}")
    if isinstance(value, float) and not math.isfinite(value):
        raise ProtocolLockError(f"{dotted}: non-finite float")


def _validate(data: Mapping[str, Any]) -> None:
    for key in REQUIRED_TOP_LEVEL_KEYS:
        if key not in data:
            raise ProtocolLockError(f"missing required top-level key: {key}")
    extra = set(data) - set(REQUIRED_TOP_LEVEL_KEYS)
    if extra:
        raise ProtocolLockError(f"unexpected top-level keys: {sorted(extra)}")

    for dotted, expected in _TYPED_FIELDS:
        _check_type(dotted, _lookup(data, dotted), expected)

    for dotted, locked in _LOCKED_VALUES.items():
        actual = _lookup(data, dotted)
        if actual != locked or type(actual) is not type(locked):
            raise ProtocolLockError(f"{dotted}: locked value altered (expected {locked!r}, got {actual!r})")

    milestones = _lookup(data, "calendar.milestones_k0")
    if milestones != _LOCKED_MILESTONES:
        raise ProtocolLockError("calendar.milestones_k0 differs from the locked milestone table")

    # Derived consistency checks.
    hold = _lookup(data, "clock_and_label.hold_sessions")
    trades = _lookup(data, "calendar.expected_primary_trades")
    returns = _lookup(data, "calendar.expected_primary_daily_returns")
    if returns != trades * hold:
        raise ProtocolLockError("expected_primary_daily_returns != expected_primary_trades * hold_sessions")

    start_k0 = _lookup(data, "conformal_defensive.start_trade_k0")
    defensive = _lookup(data, "calendar.expected_defensive_trades")
    if defensive != trades - start_k0 + 1:
        raise ProtocolLockError("expected_defensive_trades != primary_trades - start_trade_k0 + 1")

    window = _lookup(data, "conformal_defensive.window_size")
    alpha = _lookup(data, "conformal_defensive.one_sided_alpha")
    rank = _lookup(data, "conformal_defensive.order_statistic_rank")
    if rank != math.ceil((window + 1) * (1.0 - alpha)):
        raise ProtocolLockError("order_statistic_rank inconsistent with window_size and one_sided_alpha")


@dataclass(frozen=True)
class ProtocolLock:
    """Immutable view of a validated protocol lock."""

    path: Path
    sha256: str
    data: Mapping[str, Any]

    def get(self, dotted: str) -> Any:
        return _lookup(self.data, dotted)

    def to_dict(self) -> dict[str, Any]:
        """Return a mutable deep copy (for serialization only)."""
        return _thaw(self.data)


def load_protocol_lock(
    path: str | Path = DEFAULT_PROTOCOL_PATH,
    *,
    expected_sha256: str | None = None,
) -> ProtocolLock:
    """Load and validate the protocol lock, optionally pinning its SHA-256."""
    p = Path(path)
    if not p.is_file():
        raise ProtocolLockError(f"protocol lock not found: {p}")
    raw = p.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ProtocolLockError(f"protocol lock sha256 mismatch: {digest} != {expected_sha256}")
    try:
        parsed = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_non_finite,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProtocolLockError(f"protocol lock is not valid UTF-8 JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ProtocolLockError("protocol lock root must be a JSON object")
    _validate(parsed)
    return ProtocolLock(path=p, sha256=digest, data=_freeze(parsed))
