"""Blind confirmatory evaluator: paired moving block bootstrap, 2x2 cap audit, and 3 promotion gates.

All numerical constants, seeds, block lengths, thresholds, and cost grids are loaded
strictly from ``protocol.lock.json`` via :func:`apex_quant.protocol_loader.load_protocol_lock`.
"""

from __future__ import annotations

import io
import json
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .manifest import content_sha256, sha256_bytes, sha256_file
from .models import audit_qlike_inputs, compute_qlike, compute_qlike_per_obs
from .protocol_loader import ProtocolLock, load_protocol_lock

TRADING_DAYS_PER_YEAR = 252.0
BOOTSTRAP_SCHEMA_VERSION = "1.0.0"
VERDICT_SCHEMA_VERSION = "1.0.0"
FIVE_PHASE_OVERLAP_DISCLOSURE = "STABILITY_CHECK_ONLY_CROSS_PHASE_OVERLAP_NOT_5_INDEPENDENT_REPLICATIONS"
HINDSIGHT_ATTAINABILITY_TAG = "HINDSIGHT_NON_CONFIRMATORY"
NON_CONFIRMATORY_CAP_TAG = "NON_CONFIRMATORY_NEITHER_CAPPED_SUBSET"
NON_CONFIRMATORY_NAV1_TAG = "NON_CONFIRMATORY_FIXED_NOTIONAL_NAV_1"
NON_CONFIRMATORY_REDUCED_BOOTSTRAP_TAG = "NON_CONFIRMATORY_REDUCED_BOOTSTRAP_DIAGNOSTIC_ONLY"
ATTAINABILITY_PROXY_BASIS = "unscaled_sleeve_volatility_proxy_without_cash_feasibility"
EXECUTION_IDEALIZATION_DISCLOSURE = (
    "Primary ledger assumes idealized exact target-weight MOC execution on post-cost NAV; "
    "see non-confirmatory prior-close fixed-share sensitivity for execution-gap drift and funding-breach logging."
)
SIZING_RULE_SEPARATION_DISCLOSURE = (
    "Point-forecast sizing a_t = min(1.0, tau / sqrt((252/5) * h_t)) targets tau / sqrt(E_t[V^2]) "
    "rather than the theoretical minimum-RMSE rule tau * E_t[V] / E_t[V^2], keeping forecast accuracy "
    "and sizing-rule effects separable."
)
PROMOTE_ML_HEADLINE = "ML earned promotion over QLIKE-tuned EWMA under all three prespecified criteria."
SHIP_EWMA_HEADLINE = "ML did not earn promotion under the prespecified criteria."
_AFTER_TRADING_COSTS_RE = re.compile(r"\bafter\s+trading\s+costs\b", re.IGNORECASE)
_FIXED_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_BOOT_CHUNK_SIZE = 500


class HeadlineDisciplineError(ValueError):
    """Raised when headline or prose violates pre-registered verdict wording discipline."""


@dataclass(frozen=True)
class EvaluatorConfig:
    """Protocol-locked confirmatory evaluation parameters from ``protocol.lock.json``."""

    replicates: int
    seed: int
    primary_block_length: int
    sensitivity_block_lengths: tuple[int, ...]
    truncate_to_periods: int
    period_payload_daily_returns: int
    ci_method: str
    save_draw_indices_to_disk: bool
    epsilon_variance: float
    primary_vol_target: float
    sensitivity_vol_target: float
    leverage_cap: float
    hold_sessions: int
    baseline_one_way_cost_bps: float
    cost_sensitivity_grid_bps: tuple[float, ...]
    default_ship: str
    primary_ml_challenger: str
    primary_phase_k: int
    all_phases: tuple[int, ...]
    anonymous_ids: tuple[str, str]
    gate_1_qlike_upper_max: float
    gate_2_rmse_upper_max: float
    gate_3_sharpe_lcb_min: float
    gate_3_incremental_turnover_max: float
    protocol_lock_sha256: str


def _parse_trailing_threshold(spec: str, token: str) -> float:
    m = re.search(rf"{re.escape(token)}\s*([-+]?\d+(?:\.\d+)?)", spec)
    if not m:
        raise ValueError(f"Could not parse threshold after {token!r} in protocol spec {spec!r}")
    return float(m.group(1))


def load_evaluator_config(lock: ProtocolLock | None = None) -> EvaluatorConfig:
    """Load all confirmatory evaluation constants strictly from ``protocol.lock.json``."""
    resolved = lock if lock is not None else load_protocol_lock()
    anon = tuple(str(x) for x in resolved.get("isolation_and_audit.phase6_anonymous_ids"))
    if len(anon) != 2:
        raise ValueError(f"Expected 2 phase6_anonymous_ids, got {anon!r}")

    gate_1_spec = str(resolved.get("promotion_gates.gate_1_forecast"))
    gate_2_spec = str(resolved.get("promotion_gates.gate_2_tracking"))
    gate_3_sharpe_spec = str(resolved.get("promotion_gates.gate_3_sharpe_lcb"))
    gate_3_turn_spec = str(resolved.get("promotion_gates.gate_3_turnover"))

    return EvaluatorConfig(
        replicates=int(resolved.get("bootstrap.replicates")),
        seed=int(resolved.get("bootstrap.seed")),
        primary_block_length=int(resolved.get("bootstrap.primary_block_length")),
        sensitivity_block_lengths=tuple(int(x) for x in resolved.get("bootstrap.sensitivity_block_lengths")),
        truncate_to_periods=int(resolved.get("bootstrap.truncate_to_periods")),
        period_payload_daily_returns=int(resolved.get("bootstrap.period_payload_daily_returns")),
        ci_method=str(resolved.get("bootstrap.ci_method")),
        save_draw_indices_to_disk=bool(resolved.get("bootstrap.save_draw_indices_to_disk")),
        epsilon_variance=float(resolved.get("loss_and_metrics.epsilon_variance")),
        primary_vol_target=float(resolved.get("loss_and_metrics.primary_vol_target")),
        sensitivity_vol_target=float(resolved.get("loss_and_metrics.sensitivity_vol_target")),
        leverage_cap=float(resolved.get("loss_and_metrics.leverage_cap")),
        hold_sessions=int(resolved.get("clock_and_label.hold_sessions")),
        baseline_one_way_cost_bps=float(resolved.get("accounting_and_costs.baseline_one_way_cost_bps")),
        cost_sensitivity_grid_bps=tuple(
            float(x) for x in resolved.get("accounting_and_costs.cost_sensitivity_grid_bps")
        ),
        default_ship=str(resolved.get("promotion_gates.default_ship")),
        primary_ml_challenger=str(resolved.get("models.primary_ml_challenger.name")),
        primary_phase_k=int(resolved.get("calendar.primary_phase_k")),
        all_phases=tuple(int(x) for x in resolved.get("calendar.all_phases")),
        anonymous_ids=(anon[0], anon[1]),
        gate_1_qlike_upper_max=_parse_trailing_threshold(gate_1_spec, "<"),
        gate_2_rmse_upper_max=_parse_trailing_threshold(gate_2_spec, "<"),
        gate_3_sharpe_lcb_min=_parse_trailing_threshold(gate_3_sharpe_spec, ">="),
        gate_3_incremental_turnover_max=_parse_trailing_threshold(gate_3_turn_spec, "<="),
        protocol_lock_sha256=resolved.sha256,
    )


_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}")


def _is_valid_sha256_hex(val: Any) -> bool:
    return isinstance(val, str) and _SHA256_HEX_RE.fullmatch(val) is not None


def _require_int_field(mapping: Mapping[str, Any], key: str, label: str = "Bootstrap config") -> int:
    if key not in mapping:
        raise ValueError(f"{label} missing required field {key!r}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"{label} field {key!r} must be an integer, got {val!r}")
    return int(val)


def _require_finite_float_field(mapping: Mapping[str, Any], key: str, label: str = "Bootstrap config") -> float:
    if key not in mapping:
        raise ValueError(f"{label} missing required field {key!r}")
    val = mapping[key]
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise ValueError(f"{label} field {key!r} must be numeric, got {val!r}")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{label} field {key!r} must be finite, got {val!r}")
    return fval


def _assert_confirmatory_bootstrap_config(b_cfg: Mapping[str, Any], cfg: EvaluatorConfig) -> None:
    """Fail closed unless ``bootstrap_result['config']`` matches every locked confirmatory setting."""
    if not isinstance(b_cfg, Mapping):
        raise ValueError("bootstrap_result['config'] must be a mapping")
    if b_cfg.get("method") != "paired_moving_block_bootstrap_non_wrapping":
        raise ValueError(
            f"Confirmatory bootstrap method mismatch: expected 'paired_moving_block_bootstrap_non_wrapping', "
            f"got {b_cfg.get('method')!r}"
        )
    replicates = _require_int_field(b_cfg, "replicates")
    if replicates != cfg.replicates:
        raise ValueError(f"Confirmatory gates require replicates={cfg.replicates}, got {replicates}")
    seed = _require_int_field(b_cfg, "seed")
    if seed != cfg.seed:
        raise ValueError(f"Confirmatory gates require seed={cfg.seed}, got {seed}")
    primary_L = _require_int_field(b_cfg, "primary_block_length")
    if primary_L != cfg.primary_block_length:
        raise ValueError(
            f"Confirmatory gates require primary_block_length={cfg.primary_block_length}, got {primary_L}"
        )
    trunc = _require_int_field(b_cfg, "truncate_to_periods")
    if trunc != cfg.truncate_to_periods:
        raise ValueError(f"Confirmatory gates require truncate_to_periods={cfg.truncate_to_periods}, got {trunc}")
    n_periods = _require_int_field(b_cfg, "n_periods")
    if n_periods != cfg.truncate_to_periods:
        raise ValueError(f"Confirmatory gates require n_periods={cfg.truncate_to_periods}, got {n_periods}")
    payload_days = _require_int_field(b_cfg, "period_payload_daily_returns")
    if payload_days != cfg.period_payload_daily_returns:
        raise ValueError(
            f"Confirmatory gates require period_payload_daily_returns={cfg.period_payload_daily_returns}, "
            f"got {payload_days}"
        )
    if b_cfg.get("ci_method") != cfg.ci_method:
        raise ValueError(f"Confirmatory gates require ci_method={cfg.ci_method!r}, got {b_cfg.get('ci_method')!r}")
    raw_sens = b_cfg.get("sensitivity_block_lengths")
    if not isinstance(raw_sens, (list, tuple)) or any(isinstance(x, bool) or not isinstance(x, (int, np.integer)) for x in raw_sens):
        raise ValueError(f"Confirmatory gates require integer sensitivity_block_lengths, got {raw_sens!r}")
    sens_tuple = tuple(int(x) for x in raw_sens)
    if sens_tuple != tuple(cfg.sensitivity_block_lengths):
        raise ValueError(
            f"Confirmatory gates require sensitivity_block_lengths={tuple(cfg.sensitivity_block_lengths)}, "
            f"got {sens_tuple}"
        )
    vol_target = _require_finite_float_field(b_cfg, "vol_target")
    if not math.isclose(vol_target, cfg.primary_vol_target, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Confirmatory gates require vol_target={cfg.primary_vol_target}, got {vol_target}")
    eps = _require_finite_float_field(b_cfg, "epsilon_variance")
    if not math.isclose(eps, cfg.epsilon_variance, rel_tol=0.0, abs_tol=1e-18):
        raise ValueError(f"Confirmatory gates require epsilon_variance={cfg.epsilon_variance}, got {eps}")


def _verify_confirmatory_bootstrap_artifacts(bootstrap_result: Mapping[str, Any], cfg: EvaluatorConfig) -> None:
    """Verify persisted bootstrap archives on disk and cross-check primary + sensitivity summaries."""
    primary_boot = bootstrap_result.get("primary")
    if not isinstance(primary_boot, Mapping):
        raise ValueError("bootstrap_result['primary'] must be a mapping")

    sensitivities = bootstrap_result.get("sensitivities")
    if not isinstance(sensitivities, Mapping):
        raise ValueError("bootstrap_result['sensitivities'] must be a mapping")

    locked_sens_keys = [str(L) for L in cfg.sensitivity_block_lengths]
    for L_key in locked_sens_keys:
        if L_key not in sensitivities or not isinstance(sensitivities[L_key], Mapping):
            raise ValueError(
                f"bootstrap_result['sensitivities'] missing or malformed entry for locked block length L={L_key}"
            )

    locked_block_lengths = (cfg.primary_block_length, *cfg.sensitivity_block_lengths)
    verified_indices_sha_by_L: dict[int, str] = {}

    if cfg.save_draw_indices_to_disk:
        saved_files = bootstrap_result.get("saved_indices_files")
        if not isinstance(saved_files, Mapping) or not saved_files:
            raise ValueError(
                "Confirmatory gates require persisted bootstrap draw indices (saved_indices_files missing/empty)"
            )
        for L in locked_block_lengths:
            L_key = str(L)
            entry = saved_files.get(L_key)
            if not isinstance(entry, Mapping):
                raise ValueError(f"saved_indices_files missing or malformed entry for locked L={L}")

            raw_path = entry.get("path")
            if isinstance(raw_path, Path):
                path_str = str(raw_path)
            elif isinstance(raw_path, str):
                path_str = raw_path
            else:
                path_str = ""
            if not path_str.strip():
                raise ValueError(f"saved_indices_files[{L_key!r}] missing non-empty 'path'")

            expected_file_sha = entry.get("file_sha256")
            if not _is_valid_sha256_hex(expected_file_sha):
                raise ValueError(f"saved_indices_files[{L_key!r}] has invalid 'file_sha256': {expected_file_sha!r}")

            expected_indices_sha = entry.get("indices_sha256")
            if not _is_valid_sha256_hex(expected_indices_sha):
                raise ValueError(
                    f"saved_indices_files[{L_key!r}] has invalid 'indices_sha256': {expected_indices_sha!r}"
                )

            try:
                loaded_starts, meta, actual_file_sha = load_bootstrap_draw_indices(raw_path)
            except (OSError, zipfile.BadZipFile, KeyError, json.JSONDecodeError, ValueError, TypeError) as exc:
                raise ValueError(f"Confirmatory bootstrap archive verification failed for L={L}: {exc}") from exc

            if actual_file_sha != expected_file_sha:
                raise ValueError(
                    f"Confirmatory bootstrap archive file_sha256 mismatch for L={L}: "
                    f"{actual_file_sha} != {expected_file_sha}"
                )
            if meta.get("indices_sha256") != expected_indices_sha:
                raise ValueError(
                    f"Confirmatory bootstrap archive indices_sha256 mismatch for L={L}: "
                    f"{meta.get('indices_sha256')!r} != {expected_indices_sha!r}"
                )

            if meta.get("schema_version") != BOOTSTRAP_SCHEMA_VERSION:
                raise ValueError(
                    f"Confirmatory bootstrap archive schema_version mismatch for L={L}: "
                    f"{meta.get('schema_version')!r} != {BOOTSTRAP_SCHEMA_VERSION!r}"
                )
            if meta.get("method") != "paired_moving_block_bootstrap_non_wrapping":
                raise ValueError(
                    f"Confirmatory bootstrap archive method mismatch for L={L}: {meta.get('method')!r}"
                )

            expected_n_blocks = math.ceil(cfg.truncate_to_periods / L)
            meta_label = f"Bootstrap archive metadata (L={L})"
            if _require_int_field(meta, "B", label=meta_label) != cfg.replicates:
                raise ValueError(f"{meta_label} B != {cfg.replicates}")
            if _require_int_field(meta, "seed", label=meta_label) != cfg.seed:
                raise ValueError(f"{meta_label} seed != {cfg.seed}")
            if _require_int_field(meta, "N", label=meta_label) != cfg.truncate_to_periods:
                raise ValueError(f"{meta_label} N != {cfg.truncate_to_periods}")
            if _require_int_field(meta, "L", label=meta_label) != L:
                raise ValueError(f"{meta_label} L != {L}")
            if _require_int_field(meta, "truncate_to_periods", label=meta_label) != cfg.truncate_to_periods:
                raise ValueError(f"{meta_label} truncate_to_periods != {cfg.truncate_to_periods}")
            if _require_int_field(meta, "n_blocks", label=meta_label) != expected_n_blocks:
                raise ValueError(f"{meta_label} n_blocks != {expected_n_blocks}")

            expected_shape = (cfg.replicates, expected_n_blocks)
            if loaded_starts.shape != expected_shape:
                raise ValueError(
                    f"Confirmatory bootstrap archive shape mismatch for L={L}: "
                    f"{loaded_starts.shape} != {expected_shape}"
                )
            max_start = cfg.truncate_to_periods - L
            if loaded_starts.size == 0 or int(loaded_starts.min()) < 0 or int(loaded_starts.max()) > max_start:
                raise ValueError(
                    f"Confirmatory bootstrap archive start indices out of non-wrapping bounds [0, {max_start}] for L={L}"
                )
            verified_indices_sha_by_L[L] = str(meta["indices_sha256"])

    summaries_to_check: list[tuple[int, str, Mapping[str, Any]]] = [
        (cfg.primary_block_length, "primary", primary_boot),
        *[(L, f"sensitivities['{L}']", sensitivities[str(L)]) for L in cfg.sensitivity_block_lengths],
    ]
    for L, label, summary in summaries_to_check:
        expected_n_blocks = math.ceil(cfg.truncate_to_periods / L)
        if _require_int_field(summary, "block_length", label=label) != L:
            raise ValueError(f"{label} block_length != {L}")
        if _require_int_field(summary, "n_blocks", label=label) != expected_n_blocks:
            raise ValueError(f"{label} n_blocks != {expected_n_blocks}")
        if _require_int_field(summary, "replicates", label=label) != cfg.replicates:
            raise ValueError(f"{label} replicates != {cfg.replicates}")
        if _require_int_field(summary, "seed", label=label) != cfg.seed:
            raise ValueError(f"{label} seed != {cfg.seed}")
        if _require_int_field(summary, "n_periods", label=label) != cfg.truncate_to_periods:
            raise ValueError(f"{label} n_periods != {cfg.truncate_to_periods}")
        if _require_int_field(summary, "truncate_to_periods", label=label) != cfg.truncate_to_periods:
            raise ValueError(f"{label} truncate_to_periods != {cfg.truncate_to_periods}")

        summary_sha = summary.get("indices_sha256")
        if not _is_valid_sha256_hex(summary_sha):
            raise ValueError(f"{label} has invalid 'indices_sha256': {summary_sha!r}")
        if cfg.save_draw_indices_to_disk and summary_sha != verified_indices_sha_by_L[L]:
            raise ValueError(
                f"{label} indices_sha256 ({summary_sha}) does not match verified on-disk archive "
                f"({verified_indices_sha_by_L[L]}) for L={L}"
            )

        for metric_key in ("qlike_diff", "rmse_diff", "sharpe_diff"):
            metric_map = summary.get(metric_key)
            if not isinstance(metric_map, Mapping) or not metric_map:
                raise ValueError(f"{label} missing or empty metric mapping {metric_key!r}")
            for sub_key in metric_map:
                _require_finite_float_field(metric_map, str(sub_key), label=f"{label}.{metric_key}")


# ------------------------------------------- array & metric primitives

def _as_1d_finite(arr: Any, name: str, *, expected_len: int | None = None) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
    if out.ndim != 1 or out.size == 0:
        raise ValueError(f"{name} must be a non-empty 1D array, got shape {out.shape}")
    if expected_len is not None and out.size != expected_len:
        raise ValueError(f"{name} length {out.size} != expected {expected_len}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or non-finite values")
    return out


def _as_2d_period_matrix(arr: Any, name: str, *, expected_n: int | None = None, hold_sessions: int = 5) -> np.ndarray:
    out = np.asarray(arr, dtype=float)
    if out.ndim != 2 or out.shape[0] == 0 or out.shape[1] != hold_sessions:
        raise ValueError(f"{name} must have shape (N, {hold_sessions}), got {out.shape}")
    if expected_n is not None and out.shape[0] != expected_n:
        raise ValueError(f"{name} row count {out.shape[0]} != expected {expected_n}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains NaN or non-finite values")
    return out


def _as_1d_bool(arr: Any, name: str, *, expected_len: int) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.ndim != 1 or raw.size != expected_len:
        raise ValueError(f"{name} must be 1D of length {expected_len}, got shape {raw.shape}")
    if raw.dtype != np.bool_ and not np.all(np.isin(raw, (0, 1, True, False))):
        raise ValueError(f"{name} must contain boolean values")
    return raw.astype(bool)


def reshape_daily_ledger_by_period(
    daily_ledger: pd.DataFrame,
    column: str,
    *,
    hold_sessions: int = 5,
) -> np.ndarray:
    """Extract a ``(N_trades, hold_sessions)`` matrix from a simulated daily ledger."""
    for req in ("trade_num", "hold_day", column):
        if req not in daily_ledger.columns:
            raise ValueError(f"daily_ledger missing required column {req!r}")
    n_rows = len(daily_ledger)
    if n_rows == 0 or n_rows % hold_sessions != 0:
        raise ValueError(f"daily_ledger row count {n_rows} is not a positive multiple of {hold_sessions}")

    if "session_date" in daily_ledger.columns:
        raw_dates_col = daily_ledger["session_date"]
        if raw_dates_col.isna().any():
            raise ValueError("daily_ledger session_date contains missing values")
        raw_dates = [pd.Timestamp(str(v)).strftime("%Y-%m-%d") for v in raw_dates_col]
        if len(set(raw_dates)) != len(raw_dates):
            raise ValueError("daily_ledger session_date values must be strictly unique")
        if any(raw_dates[i] >= raw_dates[i + 1] for i in range(len(raw_dates) - 1)):
            raise ValueError("daily_ledger session_date values must be strictly increasing chronologically")

    ordered = daily_ledger.sort_values(["trade_num", "hold_day"], kind="mergesort")
    if "session_date" in ordered.columns:
        ord_dates = [pd.Timestamp(str(v)).strftime("%Y-%m-%d") for v in ordered["session_date"]]
        if any(ord_dates[i] >= ord_dates[i + 1] for i in range(len(ord_dates) - 1)):
            raise ValueError("daily_ledger (trade_num, hold_day) ordering is inconsistent with chronological session_date")

    n_trades = n_rows // hold_sessions
    trade_nums = ordered["trade_num"].to_numpy()
    if trade_nums.dtype == np.bool_ or not np.issubdtype(trade_nums.dtype, np.integer):
        raise ValueError("daily_ledger trade_num column must contain integer values")
    tn_mat = trade_nums.reshape(n_trades, hold_sessions)
    if not np.all(tn_mat == tn_mat[:, :1]) or len(np.unique(tn_mat[:, 0])) != n_trades:
        raise ValueError(f"Each distinct trade_num must appear exactly {hold_sessions} times consecutively")

    expected_days = np.tile(np.arange(1, hold_sessions + 1, dtype=int), n_trades)
    if not np.array_equal(ordered["hold_day"].to_numpy(dtype=int), expected_days):
        raise ValueError(f"daily_ledger hold_day sequence does not tile 1..{hold_sessions} per trade")
    vals = ordered[column].to_numpy(dtype=float).reshape(n_trades, hold_sessions)
    if not np.all(np.isfinite(vals)):
        raise ValueError(f"daily_ledger column {column!r} contains NaN or non-finite values")
    return vals


def compute_per_trade_realized_vol(
    gross_daily_returns: Any,
    *,
    hold_sessions: int = 5,
) -> np.ndarray:
    """Compute per-trade annualized gross realized volatility ``sqrt((252 / 5) * sum r_{i,d}^2)``."""
    mat = _as_2d_period_matrix(gross_daily_returns, "gross_daily_returns", hold_sessions=hold_sessions)
    scale = TRADING_DAYS_PER_YEAR / float(hold_sessions)
    return np.sqrt(scale * np.sum(mat * mat, axis=1))


def compute_annualized_excess_sharpe(
    daily_returns: Any,
    daily_cash_growth: Any,
) -> float:
    """Compute annualized excess Sharpe from daily returns minus daily DTB3 cash accrual."""
    r = np.asarray(daily_returns, dtype=float).ravel()
    g = np.asarray(daily_cash_growth, dtype=float).ravel()
    if r.size != g.size or r.size < 2:
        raise ValueError(f"daily_returns ({r.size}) and daily_cash_growth ({g.size}) must match with len >= 2")
    if not (np.all(np.isfinite(r)) and np.all(np.isfinite(g))):
        raise ValueError("daily_returns and daily_cash_growth must be finite")
    excess = r - g
    mean_ex = float(np.mean(excess))
    std_ex = float(np.std(excess, ddof=1))
    if std_ex == 0.0:
        if abs(mean_ex) <= 1e-15:
            return 0.0
        raise ValueError("Cannot compute Sharpe with zero volatility and non-zero mean excess return")
    return float((mean_ex / std_ex) * math.sqrt(TRADING_DAYS_PER_YEAR))


def _batch_annualized_sharpe(excess_2d: np.ndarray) -> np.ndarray:
    """Vectorized annualized Sharpe along axis=1 for shape ``(batch, M)`` daily excess returns."""
    means = np.mean(excess_2d, axis=1)
    stds = np.std(excess_2d, axis=1, ddof=1)
    scale = math.sqrt(TRADING_DAYS_PER_YEAR)
    out = np.zeros_like(means, dtype=float)
    pos = stds > 0.0
    out[pos] = (means[pos] / stds[pos]) * scale
    zero_bad = (~pos) & (np.abs(means) > 1e-15)
    if np.any(zero_bad):
        raise ValueError("Encountered bootstrap replicate with zero excess-return volatility and non-zero mean")
    return out


# ------------------------------------------- paired moving block bootstrap & persistence

def sample_block_start_indices(
    n_periods: int,
    block_length: int,
    *,
    replicates: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """Sample non-wrapping block start indices uniformly in ``[0, n_periods - block_length]``."""
    if block_length < 1 or block_length > n_periods:
        raise ValueError(f"block_length ({block_length}) must satisfy 1 <= L <= n_periods ({n_periods})")
    if replicates < 1:
        raise ValueError(f"replicates must be >= 1, got {replicates}")
    n_blocks = math.ceil(n_periods / block_length)
    rng = np.random.default_rng(int(seed))
    return rng.integers(0, n_periods - block_length + 1, size=(replicates, n_blocks), dtype=np.int32)


def _validate_start_indices(
    start_indices: np.ndarray,
    *,
    n_periods: int,
    block_length: int,
    truncate_to_periods: int,
    replicates: int | None = None,
) -> np.ndarray:
    arr = np.asarray(start_indices)
    if arr.ndim != 2 or not np.issubdtype(arr.dtype, np.integer):
        raise ValueError(f"start_indices must be a 2D integer array, got shape={arr.shape}, dtype={arr.dtype}")
    arr_i32 = np.ascontiguousarray(arr, dtype=np.int32)
    expected_blocks = math.ceil(truncate_to_periods / block_length)
    if arr_i32.shape[1] != expected_blocks:
        raise ValueError(f"start_indices has {arr_i32.shape[1]} blocks != expected {expected_blocks}")
    if replicates is not None and arr_i32.shape[0] != replicates:
        raise ValueError(f"start_indices has {arr_i32.shape[0]} replicates != expected {replicates}")
    max_start = n_periods - block_length
    if arr_i32.size == 0 or int(arr_i32.min()) < 0 or int(arr_i32.max()) > max_start:
        raise ValueError(f"start_indices out of non-wrapping bounds [0, {max_start}]")
    return arr_i32


def expand_block_start_indices(
    start_indices: np.ndarray,
    block_length: int,
    truncate_to_periods: int,
) -> np.ndarray:
    """Expand ``(B, n_blocks)`` block starts into ``(B, truncate_to_periods)`` period indices."""
    offsets = np.arange(block_length, dtype=np.int32)[None, None, :]
    expanded = (start_indices[:, :, None] + offsets).reshape(start_indices.shape[0], -1)
    return expanded[:, :truncate_to_periods]


def _indices_content_sha256(start_indices: np.ndarray) -> str:
    arr = np.ascontiguousarray(start_indices, dtype="<i4")
    return sha256_bytes(arr.tobytes())


def save_bootstrap_draw_indices(
    start_indices: np.ndarray,
    output_path: str | Path,
    *,
    seed: int,
    n_periods: int,
    block_length: int,
    truncate_to_periods: int | None = None,
    schema_version: str = BOOTSTRAP_SCHEMA_VERSION,
) -> dict[str, Any]:
    """Deterministically persist ``(B, n_blocks)`` draw indices + metadata to compressed ``.npz``."""
    trunc = n_periods if truncate_to_periods is None else int(truncate_to_periods)
    arr = _validate_start_indices(
        start_indices,
        n_periods=n_periods,
        block_length=block_length,
        truncate_to_periods=trunc,
    )
    indices_digest = _indices_content_sha256(arr)
    metadata: dict[str, Any] = {
        "schema_version": str(schema_version),
        "method": "paired_moving_block_bootstrap_non_wrapping",
        "seed": int(seed),
        "B": int(arr.shape[0]),
        "N": int(n_periods),
        "L": int(block_length),
        "truncate_to_periods": int(trunc),
        "n_blocks": int(arr.shape[1]),
        "dtype": "int32",
        "indices_sha256": indices_digest,
    }

    npy_buf = io.BytesIO()
    np.lib.format.write_array(npy_buf, np.ascontiguousarray(arr, dtype="<i4"), allow_pickle=False)
    meta_bytes = json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for arcname, payload in (("draw_indices.npy", npy_buf.getvalue()), ("metadata.json", meta_bytes)):
            zi = zipfile.ZipInfo(filename=arcname, date_time=_FIXED_ZIP_DATE)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, payload)

    return {
        "path": str(out),
        "file_sha256": sha256_file(out),
        "indices_sha256": indices_digest,
        "metadata": metadata,
    }


def load_bootstrap_draw_indices(path: str | Path) -> tuple[np.ndarray, dict[str, Any], str]:
    """Load and verify persisted ``(B, n_blocks)`` bootstrap draw indices and metadata."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Bootstrap draw indices file not found: {p}")
    file_digest = sha256_file(p)
    with zipfile.ZipFile(p, mode="r") as zf:
        names = set(zf.namelist())
        if not {"draw_indices.npy", "metadata.json"}.issubset(names):
            raise ValueError(f"Invalid bootstrap archive {p}: missing draw_indices.npy or metadata.json")
        meta = json.loads(zf.read("metadata.json").decode("ascii"))
        raw_npy = io.BytesIO(zf.read("draw_indices.npy"))
        arr = np.lib.format.read_array(raw_npy, allow_pickle=False)

    required_meta = {"schema_version", "seed", "B", "N", "L", "truncate_to_periods", "n_blocks", "indices_sha256"}
    missing = required_meta - set(meta)
    if missing:
        raise ValueError(f"Bootstrap metadata missing keys: {sorted(missing)}")

    validated = _validate_start_indices(
        arr,
        n_periods=int(meta["N"]),
        block_length=int(meta["L"]),
        truncate_to_periods=int(meta["truncate_to_periods"]),
        replicates=int(meta["B"]),
    )
    actual_digest = _indices_content_sha256(validated)
    if actual_digest != meta["indices_sha256"]:
        raise ValueError(f"Bootstrap draw indices digest mismatch: {actual_digest} != {meta['indices_sha256']}")
    return validated, meta, file_digest


def _summarize_boot_diffs(point_diff: float, boot_diffs: np.ndarray) -> dict[str, float]:
    p025, p05, p50, p95, p975 = np.percentile(boot_diffs, [2.5, 5.0, 50.0, 95.0, 97.5])
    return {
        "point": float(point_diff),
        "boot_mean": float(np.mean(boot_diffs)),
        "boot_std": float(np.std(boot_diffs, ddof=1)) if boot_diffs.size > 1 else 0.0,
        "ci95_lower": float(p025),
        "ci95_upper": float(p975),
        "p05": float(p05),
        "p50": float(p50),
        "p95": float(p95),
    }


def _evaluate_single_block_length(
    *,
    q_chal: np.ndarray,
    q_ref: np.ndarray,
    e_sq_chal: np.ndarray,
    e_sq_ref: np.ndarray,
    ex_chal: np.ndarray,
    ex_ref: np.ndarray,
    point_qlike_diff: float,
    point_rmse_diff: float,
    point_sharpe_diff: float,
    block_length: int,
    replicates: int,
    seed: int,
    truncate_to_periods: int,
    start_indices_override: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    n_periods = q_chal.size
    if truncate_to_periods < 1 or truncate_to_periods > n_periods:
        raise ValueError(f"truncate_to_periods ({truncate_to_periods}) must lie in [1, {n_periods}]")
    if start_indices_override is not None:
        starts = _validate_start_indices(
            start_indices_override,
            n_periods=n_periods,
            block_length=block_length,
            truncate_to_periods=truncate_to_periods,
            replicates=replicates,
        )
    else:
        starts = sample_block_start_indices(
            n_periods=n_periods,
            block_length=block_length,
            replicates=replicates,
            seed=seed,
        )
        # If truncate_to_periods < n_periods, trim redundant trailing blocks to exact ceil(trunc / L).
        needed_blocks = math.ceil(truncate_to_periods / block_length)
        starts = np.ascontiguousarray(starts[:, :needed_blocks], dtype=np.int32)

    hold_sessions = ex_chal.shape[1]
    qlike_diffs = np.empty(replicates, dtype=float)
    rmse_diffs = np.empty(replicates, dtype=float)
    sharpe_diffs = np.empty(replicates, dtype=float)

    for start_b in range(0, replicates, _BOOT_CHUNK_SIZE):
        end_b = min(start_b + _BOOT_CHUNK_SIZE, replicates)
        idx = expand_block_start_indices(starts[start_b:end_b], block_length, truncate_to_periods)

        # Identical paired period indices `idx` applied to both CHAL and REF.
        qlike_diffs[start_b:end_b] = np.mean(q_chal[idx], axis=1) - np.mean(q_ref[idx], axis=1)
        rmse_diffs[start_b:end_b] = np.sqrt(np.mean(e_sq_chal[idx], axis=1)) - np.sqrt(
            np.mean(e_sq_ref[idx], axis=1)
        )

        # Each period carries its exact 5 daily net excess returns; zero synthetic boundary trades/costs.
        ex_c_chunk = ex_chal[idx].reshape(end_b - start_b, truncate_to_periods * hold_sessions)
        ex_r_chunk = ex_ref[idx].reshape(end_b - start_b, truncate_to_periods * hold_sessions)
        sharpe_diffs[start_b:end_b] = _batch_annualized_sharpe(ex_c_chunk) - _batch_annualized_sharpe(ex_r_chunk)

    summary = {
        "block_length": int(block_length),
        "n_blocks": int(starts.shape[1]),
        "replicates": int(replicates),
        "seed": int(seed),
        "n_periods": int(n_periods),
        "truncate_to_periods": int(truncate_to_periods),
        "indices_sha256": _indices_content_sha256(starts),
        "qlike_diff": _summarize_boot_diffs(point_qlike_diff, qlike_diffs),
        "rmse_diff": _summarize_boot_diffs(point_rmse_diff, rmse_diffs),
        "sharpe_diff": _summarize_boot_diffs(point_sharpe_diff, sharpe_diffs),
    }
    return summary, starts


def run_paired_block_bootstrap(
    y_true: Any,
    h_chal: Any,
    h_ref: Any,
    gross_daily_returns_chal: Any,
    gross_daily_returns_ref: Any,
    net_daily_returns_chal: Any,
    net_daily_returns_ref: Any,
    cash_daily_growth: Any,
    *,
    vol_target: float | None = None,
    replicates: int | None = None,
    seed: int | None = None,
    block_length: int | None = None,
    sensitivity_block_lengths: Sequence[int] | None = None,
    truncate_to_periods: int | None = None,
    precomputed_start_indices: Mapping[int, np.ndarray] | np.ndarray | None = None,
    save_indices_dir: str | Path | None = None,
    lock: ProtocolLock | None = None,
) -> dict[str, Any]:
    """Run paired non-wrapping moving block bootstrap for primary ``L=6`` and sensitivities ``L in {4, 12}``.

    Inside every replicate ``b in 0..B-1``, recomputes paired QLIKE diff (via ``models.compute_qlike``),
    paired Tracking RMSE diff (from gross daily portfolio returns), and paired annualized net excess
    Sharpe diff (from concatenated 5-session daily net excess returns ``r_net - g_cash``).
    """
    cfg = load_evaluator_config(lock)
    tau = cfg.primary_vol_target if vol_target is None else float(vol_target)
    n_rep = cfg.replicates if replicates is None else int(replicates)
    rng_seed = cfg.seed if seed is None else int(seed)
    primary_L = cfg.primary_block_length if block_length is None else int(block_length)
    sens_Ls = (
        tuple(cfg.sensitivity_block_lengths)
        if sensitivity_block_lengths is None
        else tuple(int(x) for x in sensitivity_block_lengths)
    )
    hold = cfg.period_payload_daily_returns

    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"vol_target must be finite and positive, got {tau!r}")

    y = _as_1d_finite(y_true, "y_true")
    n_periods = y.size
    hc = _as_1d_finite(h_chal, "h_chal", expected_len=n_periods)
    hr = _as_1d_finite(h_ref, "h_ref", expected_len=n_periods)
    if np.any(hc <= 0.0) or np.any(hr <= 0.0):
        raise ValueError("Variance forecasts h_chal and h_ref must be strictly positive")

    gross_c = _as_2d_period_matrix(gross_daily_returns_chal, "gross_daily_returns_chal", expected_n=n_periods, hold_sessions=hold)
    gross_r = _as_2d_period_matrix(gross_daily_returns_ref, "gross_daily_returns_ref", expected_n=n_periods, hold_sessions=hold)
    net_c = _as_2d_period_matrix(net_daily_returns_chal, "net_daily_returns_chal", expected_n=n_periods, hold_sessions=hold)
    net_r = _as_2d_period_matrix(net_daily_returns_ref, "net_daily_returns_ref", expected_n=n_periods, hold_sessions=hold)
    cash_g = _as_2d_period_matrix(cash_daily_growth, "cash_daily_growth", expected_n=n_periods, hold_sessions=hold)

    trunc = n_periods if truncate_to_periods is None else int(truncate_to_periods)
    if trunc < 1 or trunc > n_periods:
        raise ValueError(f"truncate_to_periods ({trunc}) must lie in [1, {n_periods}]")

    # Point estimates and strict QLIKE validation (hard-fails on y < 0; preserves raw y == 0).
    eps = cfg.epsilon_variance
    qlike_c_pt = compute_qlike(y, hc, eps=eps, lock=lock)
    qlike_r_pt = compute_qlike(y, hr, eps=eps, lock=lock)
    q_chal = compute_qlike_per_obs(y, hc, eps=eps, lock=lock)
    q_ref = compute_qlike_per_obs(y, hr, eps=eps, lock=lock)

    vol_c = compute_per_trade_realized_vol(gross_c, hold_sessions=hold)
    vol_r = compute_per_trade_realized_vol(gross_r, hold_sessions=hold)
    e_sq_chal = (vol_c - tau) ** 2
    e_sq_ref = (vol_r - tau) ** 2
    rmse_c_pt = float(np.sqrt(np.mean(e_sq_chal)))
    rmse_r_pt = float(np.sqrt(np.mean(e_sq_ref)))

    ex_chal = net_c - cash_g
    ex_ref = net_r - cash_g
    sharpe_c_pt = compute_annualized_excess_sharpe(net_c, cash_g)
    sharpe_r_pt = compute_annualized_excess_sharpe(net_r, cash_g)

    point_qlike_diff = qlike_c_pt - qlike_r_pt
    point_rmse_diff = rmse_c_pt - rmse_r_pt
    point_sharpe_diff = sharpe_c_pt - sharpe_r_pt

    # Normalize optional precomputed start indices.
    override_map: dict[int, np.ndarray] = {}
    if isinstance(precomputed_start_indices, np.ndarray):
        override_map[primary_L] = precomputed_start_indices
    elif isinstance(precomputed_start_indices, Mapping):
        override_map = {int(k): np.asarray(v) for k, v in precomputed_start_indices.items()}

    all_block_lengths = [primary_L] + [L for L in sens_Ls if L != primary_L]
    results_by_L: dict[int, dict[str, Any]] = {}
    starts_by_L: dict[int, np.ndarray] = {}
    saved_files: dict[str, dict[str, Any]] = {}

    for L in all_block_lengths:
        res_L, starts_L = _evaluate_single_block_length(
            q_chal=q_chal,
            q_ref=q_ref,
            e_sq_chal=e_sq_chal,
            e_sq_ref=e_sq_ref,
            ex_chal=ex_chal,
            ex_ref=ex_ref,
            point_qlike_diff=point_qlike_diff,
            point_rmse_diff=point_rmse_diff,
            point_sharpe_diff=point_sharpe_diff,
            block_length=L,
            replicates=n_rep,
            seed=rng_seed,
            truncate_to_periods=trunc,
            start_indices_override=override_map.get(L),
        )
        if save_indices_dir is not None:
            saved = save_bootstrap_draw_indices(
                starts_L,
                Path(save_indices_dir) / f"bootstrap_draw_indices_L{L}.npz",
                seed=rng_seed,
                n_periods=n_periods,
                block_length=L,
                truncate_to_periods=trunc,
            )
            res_L["saved_indices"] = saved
            saved_files[str(L)] = saved
        results_by_L[L] = res_L
        starts_by_L[L] = starts_L

    return {
        "config": {
            "method": "paired_moving_block_bootstrap_non_wrapping",
            "replicates": n_rep,
            "seed": rng_seed,
            "primary_block_length": primary_L,
            "sensitivity_block_lengths": list(sens_Ls),
            "n_periods": n_periods,
            "truncate_to_periods": trunc,
            "period_payload_daily_returns": hold,
            "vol_target": tau,
            "ci_method": cfg.ci_method,
            "epsilon_variance": eps,
        },
        "point_estimates": {
            "qlike_chal": float(qlike_c_pt),
            "qlike_ref": float(qlike_r_pt),
            "qlike_diff": float(point_qlike_diff),
            "rmse_chal": float(rmse_c_pt),
            "rmse_ref": float(rmse_r_pt),
            "rmse_diff": float(point_rmse_diff),
            "sharpe_chal": float(sharpe_c_pt),
            "sharpe_ref": float(sharpe_r_pt),
            "sharpe_diff": float(point_sharpe_diff),
            "qlike_audit_chal": audit_qlike_inputs(y, hc, eps=eps, lock=lock),
            "qlike_audit_ref": audit_qlike_inputs(y, hr, eps=eps, lock=lock),
        },
        "primary": results_by_L[primary_L],
        "sensitivities": {str(L): results_by_L[L] for L in sens_Ls},
        "start_indices_by_block_length": starts_by_L,
        "saved_indices_files": saved_files,
    }


# ------------------------------------------- Gate 2 tracking RMSE & 2x2 cap audit

def _tracking_stats(vol: np.ndarray, tau: float) -> dict[str, Any]:
    err = vol - tau
    n = int(err.size)
    shortfall_mask = vol < tau
    overshoot_mask = vol > tau
    exact_mask = vol == tau
    sf_cnt = int(np.sum(shortfall_mask))
    os_cnt = int(np.sum(overshoot_mask))
    ex_cnt = int(np.sum(exact_mask))
    assert sf_cnt + os_cnt + ex_cnt == n

    mean_sf = float(np.mean(tau - vol[shortfall_mask])) if sf_cnt > 0 else 0.0
    mean_os = float(np.mean(vol[overshoot_mask] - tau)) if os_cnt > 0 else 0.0
    uncond_sf = float(np.mean(np.maximum(0.0, tau - vol)))
    uncond_os = float(np.mean(np.maximum(0.0, vol - tau)))
    return {
        "rmse": float(np.sqrt(np.mean(err * err))),
        "signed_bias": float(np.mean(err)),
        "mean_realized_vol": float(np.mean(vol)),
        "shortfall_count": sf_cnt,
        "shortfall_rate": float(sf_cnt / n),
        "overshoot_count": os_cnt,
        "overshoot_rate": float(os_cnt / n),
        "exact_hit_count": ex_cnt,
        "mean_shortfall": mean_sf,
        "mean_overshoot": mean_os,
        "unconditional_mean_shortfall": uncond_sf,
        "unconditional_mean_overshoot": uncond_os,
    }


def _subset_rmse_summary(mask: np.ndarray, err_chal: np.ndarray, err_ref: np.ndarray, total_n: int) -> dict[str, Any]:
    cnt = int(np.sum(mask))
    if cnt == 0:
        return {
            "count": 0,
            "rate": 0.0,
            "rmse_chal": None,
            "rmse_ref": None,
            "rmse_diff": None,
            "signed_bias_chal": None,
            "signed_bias_ref": None,
        }
    ec = err_chal[mask]
    er = err_ref[mask]
    rc = float(np.sqrt(np.mean(ec * ec)))
    rr = float(np.sqrt(np.mean(er * er)))
    return {
        "count": cnt,
        "rate": float(cnt / total_n),
        "rmse_chal": rc,
        "rmse_ref": rr,
        "rmse_diff": float(rc - rr),
        "signed_bias_chal": float(np.mean(ec)),
        "signed_bias_ref": float(np.mean(er)),
    }


def compute_tracking_rmse_and_cap_audit(
    gross_daily_returns_chal: Any,
    gross_daily_returns_ref: Any,
    cap_flag_chal: Any,
    cap_flag_ref: Any,
    unscaled_sleeve_y_true: Any,
    *,
    vol_target: float | None = None,
    lock: ProtocolLock | None = None,
) -> dict[str, Any]:
    """Compute Gate 2 gross Tracking RMSE, signed bias, 2x2 cap audit, and hindsight attainability split."""
    cfg = load_evaluator_config(lock)
    tau = cfg.primary_vol_target if vol_target is None else float(vol_target)
    hold = cfg.period_payload_daily_returns
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"vol_target must be finite and positive, got {tau!r}")

    gross_c = _as_2d_period_matrix(gross_daily_returns_chal, "gross_daily_returns_chal", hold_sessions=hold)
    n = gross_c.shape[0]
    gross_r = _as_2d_period_matrix(gross_daily_returns_ref, "gross_daily_returns_ref", expected_n=n, hold_sessions=hold)
    cap_c = _as_1d_bool(cap_flag_chal, "cap_flag_chal", expected_len=n)
    cap_r = _as_1d_bool(cap_flag_ref, "cap_flag_ref", expected_len=n)
    y_sleeve = _as_1d_finite(unscaled_sleeve_y_true, "unscaled_sleeve_y_true", expected_len=n)
    if np.any(y_sleeve < 0.0):
        raise ValueError("unscaled_sleeve_y_true contains negative variance values")

    vol_c = compute_per_trade_realized_vol(gross_c, hold_sessions=hold)
    vol_r = compute_per_trade_realized_vol(gross_r, hold_sessions=hold)
    err_c = vol_c - tau
    err_r = vol_r - tau

    stats_c = _tracking_stats(vol_c, tau)
    stats_r = _tracking_stats(vol_r, tau)

    # 2x2 common-date cap partition.
    both_mask = cap_c & cap_r
    ewma_only_mask = (~cap_c) & cap_r
    ml_only_mask = cap_c & (~cap_r)
    neither_mask = (~cap_c) & (~cap_r)

    cells = {
        "both_capped": _subset_rmse_summary(both_mask, err_c, err_r, n),
        "ewma_only_capped": _subset_rmse_summary(ewma_only_mask, err_c, err_r, n),
        "ml_only_capped": _subset_rmse_summary(ml_only_mask, err_c, err_r, n),
        "neither_capped": _subset_rmse_summary(neither_mask, err_c, err_r, n),
    }
    cell_sum = sum(c["count"] for c in cells.values())
    if cell_sum != n:
        raise RuntimeError(f"2x2 cap audit cell counts sum ({cell_sum}) != N ({n})")

    # Ex-post attainability split (strictly hindsight, non-confirmatory).
    sleeve_vol = np.sqrt((TRADING_DAYS_PER_YEAR / float(hold)) * y_sleeve)
    unatt_mask = sleeve_vol < tau
    att_mask = sleeve_vol >= tau
    assert int(np.sum(unatt_mask)) + int(np.sum(att_mask)) == n

    return {
        "vol_target": tau,
        "n_periods": n,
        "sizing_rule_separation_disclosure": SIZING_RULE_SEPARATION_DISCLOSURE,
        "chal": stats_c,
        "ref": stats_r,
        "rmse_diff": float(stats_c["rmse"] - stats_r["rmse"]),
        "cap_audit_2x2": {
            "total_count": n,
            "cells": cells,
        },
        "neither_capped_diagnostic": {
            "confirmatory": False,
            "diagnostic_tag": NON_CONFIRMATORY_CAP_TAG,
            **cells["neither_capped"],
        },
        "ex_post_attainability_split": {
            "confirmatory": False,
            "diagnostic_tag": HINDSIGHT_ATTAINABILITY_TAG,
            "basis": ATTAINABILITY_PROXY_BASIS,
            "total_count": n,
            "unattainable_below_target": _subset_rmse_summary(unatt_mask, err_c, err_r, n),
            "attainable_at_or_above_target": _subset_rmse_summary(att_mask, err_c, err_r, n),
        },
    }


# ------------------------------------------- Gate 3 economics, turnover & NAV=1 sanity

def _single_model_economics(
    daily_ledger: pd.DataFrame,
    trade_log: pd.DataFrame | None,
    label: str,
) -> tuple[dict[str, Any], dict[str, float]]:
    required_daily = {"net_return", "gross_return", "cash_growth", "nav", "turnover_dollars", "cost_dollars"}
    missing = required_daily - set(daily_ledger.columns)
    if missing:
        raise ValueError(f"{label} daily_ledger missing required columns: {sorted(missing)}")
    n_days = len(daily_ledger)
    if n_days < 2:
        raise ValueError(f"{label} daily_ledger must have >= 2 daily sessions, got {n_days}")

    net_r = _as_1d_finite(daily_ledger["net_return"], f"{label}.net_return")
    gross_r = _as_1d_finite(daily_ledger["gross_return"], f"{label}.gross_return", expected_len=n_days)
    cash_g = _as_1d_finite(daily_ledger["cash_growth"], f"{label}.cash_growth", expected_len=n_days)
    nav = _as_1d_finite(daily_ledger["nav"], f"{label}.nav", expected_len=n_days)
    turn_d = _as_1d_finite(daily_ledger["turnover_dollars"], f"{label}.turnover_dollars", expected_len=n_days)
    cost_d = _as_1d_finite(daily_ledger["cost_dollars"], f"{label}.cost_dollars", expected_len=n_days)
    if np.any(nav <= 0.0):
        raise ValueError(f"{label} daily_ledger contains non-positive NAV")
    if np.any(turn_d < 0.0) or np.any(cost_d < 0.0):
        raise ValueError(f"{label} daily_ledger contains negative turnover or cost dollars")

    net_sharpe = compute_annualized_excess_sharpe(net_r, cash_g)
    gross_sharpe = compute_annualized_excess_sharpe(gross_r, cash_g)
    ann_net_ret = float(np.mean(net_r) * TRADING_DAYS_PER_YEAR)
    ann_net_vol = float(np.std(net_r, ddof=1) * math.sqrt(TRADING_DAYS_PER_YEAR))

    cum_wealth = np.concatenate(([1.0], np.cumprod(1.0 + net_r)))
    running_max = np.maximum.accumulate(cum_wealth)
    max_dd = float(np.min(cum_wealth / running_max - 1.0))

    total_traded = float(np.sum(turn_d))
    total_cost = float(np.sum(cost_d))
    mean_daily_nav = float(np.mean(nav))
    ann_factor = TRADING_DAYS_PER_YEAR / float(n_days)
    ann_turnover_ratio = float((total_traded * ann_factor) / mean_daily_nav)

    # Fixed-notional NAV=1 turnover/cost sanity: scale each rebalance by 1 / N_pre.
    if trade_log is not None:
        for req_t in ("turnover_dollars", "cost_dollars", "N_pre"):
            if req_t not in trade_log.columns:
                raise ValueError(f"{label} trade_log missing required column {req_t!r}")
        t_turn = _as_1d_finite(trade_log["turnover_dollars"], f"{label}.trade_log.turnover_dollars")
        t_cost = _as_1d_finite(trade_log["cost_dollars"], f"{label}.trade_log.cost_dollars", expected_len=t_turn.size)
        t_npre = _as_1d_finite(trade_log["N_pre"], f"{label}.trade_log.N_pre", expected_len=t_turn.size)
        if np.any(t_npre <= 0.0):
            raise ValueError(f"{label} trade_log contains non-positive N_pre")
        turn_nav1_total = float(np.sum(t_turn / t_npre))
        cost_nav1_total = float(np.sum(t_cost / t_npre))
    else:
        # On rebalance days (hold_day == 1), net_return = nav_s / N_pre - 1 => N_pre = nav_s / (1 + net_return).
        rebal_mask = (
            daily_ledger["rebalance_occurred"].to_numpy(dtype=bool)
            if "rebalance_occurred" in daily_ledger.columns
            else (turn_d > 0.0)
        )
        if np.any(rebal_mask):
            denom = 1.0 + net_r[rebal_mask]
            if np.any(denom <= 0.0):
                raise ValueError(f"{label} encountered <= -100% net return on rebalance session")
            n_pre_est = nav[rebal_mask] / denom
            turn_nav1_total = float(np.sum(turn_d[rebal_mask] / n_pre_est))
            cost_nav1_total = float(np.sum(cost_d[rebal_mask] / n_pre_est))
        else:
            turn_nav1_total = 0.0
            cost_nav1_total = 0.0

    econ = {
        "n_daily_sessions": n_days,
        "ann_net_excess_sharpe": net_sharpe,
        "ann_gross_excess_sharpe": gross_sharpe,
        "ann_net_return": ann_net_ret,
        "ann_net_vol": ann_net_vol,
        "max_drawdown": max_dd,
        "total_traded_dollars": total_traded,
        "total_cost_dollars": total_cost,
        "mean_daily_nav": mean_daily_nav,
        "ann_turnover_ratio": ann_turnover_ratio,
    }
    nav1 = {
        "total_turnover_nav1": turn_nav1_total,
        "ann_turnover_nav1": float(turn_nav1_total * ann_factor),
        "total_cost_nav1": cost_nav1_total,
        "ann_cost_nav1": float(cost_nav1_total * ann_factor),
    }
    return econ, nav1


def compute_economics_and_turnover(
    daily_ledger_chal: pd.DataFrame,
    daily_ledger_ref: pd.DataFrame,
    *,
    trade_log_chal: pd.DataFrame | None = None,
    trade_log_ref: pd.DataFrame | None = None,
    cost_bps: float | None = None,
    lock: ProtocolLock | None = None,
) -> dict[str, Any]:
    """Compute Gate 3 net excess Sharpe, annualized ETF turnover ratio, and NAV=1 sanity diagnostic."""
    cfg = load_evaluator_config(lock)
    bps = cfg.baseline_one_way_cost_bps if cost_bps is None else float(cost_bps)
    if not math.isfinite(bps) or bps < 0.0:
        raise ValueError(f"cost_bps must be finite and non-negative, got {bps!r}")

    if len(daily_ledger_chal) != len(daily_ledger_ref):
        raise ValueError(
            f"Paired ledgers must have equal length: chal={len(daily_ledger_chal)} vs ref={len(daily_ledger_ref)}"
        )
    if "session_date" in daily_ledger_chal.columns and "session_date" in daily_ledger_ref.columns:
        if list(daily_ledger_chal["session_date"].astype(str)) != list(daily_ledger_ref["session_date"].astype(str)):
            raise ValueError("Paired ledgers do not share identical session_date sequence")

    cash_c = daily_ledger_chal["cash_growth"].to_numpy(dtype=float)
    cash_r = daily_ledger_ref["cash_growth"].to_numpy(dtype=float)
    if not np.allclose(cash_c, cash_r, rtol=1e-12, atol=1e-15):
        raise ValueError("Paired ledgers must share identical DTB3 daily cash_growth series")

    econ_c, nav1_c = _single_model_economics(daily_ledger_chal, trade_log_chal, "chal")
    econ_r, nav1_r = _single_model_economics(daily_ledger_ref, trade_log_ref, "ref")

    inc_turn = float(econ_c["ann_turnover_ratio"] - econ_r["ann_turnover_ratio"])
    return {
        "cost_bps": bps,
        "n_daily_sessions": econ_c["n_daily_sessions"],
        "chal": econ_c,
        "ref": econ_r,
        "net_sharpe_diff": float(econ_c["ann_net_excess_sharpe"] - econ_r["ann_net_excess_sharpe"]),
        "gross_sharpe_diff": float(econ_c["ann_gross_excess_sharpe"] - econ_r["ann_gross_excess_sharpe"]),
        "incremental_turnover_ratio": inc_turn,
        "turnover_gate_limit": cfg.gate_3_incremental_turnover_max,
        "turnover_gate_pass": bool(inc_turn <= cfg.gate_3_incremental_turnover_max),
        "fixed_notional_nav1_sanity": {
            "confirmatory": False,
            "diagnostic_tag": NON_CONFIRMATORY_NAV1_TAG,
            "chal": nav1_c,
            "ref": nav1_r,
            "incremental_ann_turnover_nav1": float(nav1_c["ann_turnover_nav1"] - nav1_r["ann_turnover_nav1"]),
            "incremental_ann_cost_nav1": float(nav1_c["ann_cost_nav1"] - nav1_r["ann_cost_nav1"]),
        },
    }


# ------------------------------------------- 3-gate verdict, headline discipline, & waterfall

def validate_after_trading_costs_phrasing(text: str, costs_erased_gross_advantage: bool) -> None:
    """Prohibit ``'after trading costs'`` phrasing unless costs actually erased a gross ML advantage."""
    if _AFTER_TRADING_COSTS_RE.search(text) and not bool(costs_erased_gross_advantage):
        raise HeadlineDisciplineError(
            "Prohibited 'after trading costs' phrasing: gross-to-net comparison did NOT show that "
            "trading costs erased a gross ML advantage (costs_erased_gross_advantage=False)."
        )


def validate_verdict_headline(headline: str, verdict: Mapping[str, Any]) -> None:
    """Verify ``headline`` matches the locked prespecified string for ``verdict['decision']``."""
    expected = PROMOTE_ML_HEADLINE if verdict.get("decision") == "PROMOTE_ML" else SHIP_EWMA_HEADLINE
    if headline != expected:
        raise HeadlineDisciplineError(f"Headline mismatch: expected {expected!r}, got {headline!r}")
    validate_after_trading_costs_phrasing(headline, bool(verdict.get("costs_erased_gross_advantage", False)))


def sign_gate_verdict(verdict_body: Mapping[str, Any]) -> dict[str, Any]:
    """Attach deterministic ``verdict_sha256`` via ``manifest.content_sha256``."""
    body = {k: v for k, v in verdict_body.items() if k != "verdict_sha256"}
    signed = dict(body)
    signed["verdict_sha256"] = content_sha256(body)
    return signed


def verify_gate_verdict(verdict: Mapping[str, Any], *, require_confirmatory: bool = False) -> bool:
    """Verify ``verdict_sha256`` matches canonical content digest; raise ``ValueError`` on tamper."""
    stored = verdict.get("verdict_sha256")
    if not isinstance(stored, str) or not _is_valid_sha256_hex(stored):
        raise ValueError("Missing or malformed verdict_sha256")
    body = {k: v for k, v in verdict.items() if k != "verdict_sha256"}
    computed = content_sha256(body)
    if computed != stored:
        raise ValueError(f"verdict_sha256 mismatch: computed {computed} != stored {stored}")
    if require_confirmatory and verdict.get("confirmatory") is not True:
        raise ValueError(f"Gate verdict is not confirmatory: confirmatory={verdict.get('confirmatory')!r}")
    return True


def evaluate_promotion_gates(
    bootstrap_result: Mapping[str, Any],
    economics_5bps: Mapping[str, Any],
    *,
    economics_0bps: Mapping[str, Any] | None = None,
    phase_k: int | None = None,
    vol_target: float | None = None,
    cost_bps: float | None = None,
    strict_confirmatory: bool = True,
    lock: ProtocolLock | None = None,
) -> dict[str, Any]:
    """Evaluate all 3 pre-registered promotion gates simultaneously and emit signed ``gate_verdict``."""
    cfg = load_evaluator_config(lock)
    resolved_phase = cfg.primary_phase_k if phase_k is None else int(phase_k)
    resolved_tau = cfg.primary_vol_target if vol_target is None else float(vol_target)
    resolved_bps = cfg.baseline_one_way_cost_bps if cost_bps is None else float(cost_bps)

    if resolved_phase != cfg.primary_phase_k:
        raise ValueError(f"Confirmatory gates must run on primary phase k={cfg.primary_phase_k}, got {resolved_phase}")
    if not math.isclose(resolved_tau, cfg.primary_vol_target, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Confirmatory gates require vol_target={cfg.primary_vol_target}, got {resolved_tau}")
    if not math.isclose(resolved_bps, cfg.baseline_one_way_cost_bps, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"Confirmatory gates require cost_bps={cfg.baseline_one_way_cost_bps}, got {resolved_bps}")

    b_cfg = bootstrap_result["config"]
    primary_boot = bootstrap_result["primary"]
    expected_daily_sessions = cfg.truncate_to_periods * cfg.period_payload_daily_returns

    if strict_confirmatory:
        _assert_confirmatory_bootstrap_config(b_cfg, cfg)
        _verify_confirmatory_bootstrap_artifacts(bootstrap_result, cfg)

        econ5_bps = _require_finite_float_field(economics_5bps, "cost_bps", label="economics_5bps")
        if not math.isclose(econ5_bps, resolved_bps, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"Confirmatory gates require economics_5bps.cost_bps={resolved_bps}, got {econ5_bps}")
        econ5_days = _require_int_field(economics_5bps, "n_daily_sessions")
        if econ5_days != expected_daily_sessions:
            raise ValueError(
                f"Confirmatory gates require economics_5bps.n_daily_sessions={expected_daily_sessions}, got {econ5_days}"
            )
        if economics_0bps is not None:
            econ0_bps = _require_finite_float_field(economics_0bps, "cost_bps", label="economics_0bps")
            if not math.isclose(econ0_bps, 0.0, rel_tol=0.0, abs_tol=1e-12):
                raise ValueError(f"Confirmatory gates require economics_0bps.cost_bps=0.0, got {econ0_bps}")
            econ0_days = _require_int_field(economics_0bps, "n_daily_sessions")
            if econ0_days != expected_daily_sessions:
                raise ValueError(
                    f"Confirmatory gates require economics_0bps.n_daily_sessions={expected_daily_sessions}, got {econ0_days}"
                )
    else:
        if int(b_cfg["truncate_to_periods"]) != cfg.truncate_to_periods:
            raise ValueError(
                f"Promotion gates require truncate_to_periods={cfg.truncate_to_periods}, got {b_cfg['truncate_to_periods']}"
            )
        if int(b_cfg["primary_block_length"]) != cfg.primary_block_length:
            raise ValueError(
                f"Promotion gates require primary_block_length={cfg.primary_block_length}, got {b_cfg['primary_block_length']}"
            )

    qlike_point = _require_finite_float_field(primary_boot["qlike_diff"], "point", label="primary.qlike_diff")
    qlike_ci95_lower = _require_finite_float_field(primary_boot["qlike_diff"], "ci95_lower", label="primary.qlike_diff")
    qlike_ci95_upper = _require_finite_float_field(primary_boot["qlike_diff"], "ci95_upper", label="primary.qlike_diff")
    rmse_point = _require_finite_float_field(primary_boot["rmse_diff"], "point", label="primary.rmse_diff")
    rmse_ci95_lower = _require_finite_float_field(primary_boot["rmse_diff"], "ci95_lower", label="primary.rmse_diff")
    rmse_ci95_upper = _require_finite_float_field(primary_boot["rmse_diff"], "ci95_upper", label="primary.rmse_diff")
    sharpe_p05 = _require_finite_float_field(primary_boot["sharpe_diff"], "p05", label="primary.sharpe_diff")
    inc_turnover = _require_finite_float_field(economics_5bps, "incremental_turnover_ratio", label="economics_5bps")
    sharpe_diff_5bps = _require_finite_float_field(economics_5bps, "net_sharpe_diff", label="economics_5bps")
    sharpe_diff_0bps = (
        _require_finite_float_field(economics_0bps, "net_sharpe_diff", label="economics_0bps")
        if economics_0bps is not None
        else _require_finite_float_field(economics_5bps, "gross_sharpe_diff", label="economics_5bps")
    )
    costs_erased_gross_advantage = bool((sharpe_diff_0bps > 0.0) and (sharpe_diff_5bps <= 0.0))

    gate_1_pass = bool(qlike_ci95_upper < cfg.gate_1_qlike_upper_max)
    gate_2_pass = bool(rmse_ci95_upper < cfg.gate_2_rmse_upper_max)
    gate_3_sharpe_pass = bool(sharpe_p05 >= cfg.gate_3_sharpe_lcb_min)
    gate_3_turnover_pass = bool(inc_turnover <= cfg.gate_3_incremental_turnover_max)
    gate_3_pass = bool(gate_3_sharpe_pass and gate_3_turnover_pass)

    promote_ml = bool(gate_1_pass and gate_2_pass and gate_3_pass)
    decision = "PROMOTE_ML" if promote_ml else "SHIP_EWMA"
    shipped_model = cfg.primary_ml_challenger if promote_ml else cfg.default_ship
    headline = PROMOTE_ML_HEADLINE if promote_ml else SHIP_EWMA_HEADLINE

    body: dict[str, Any] = {
        "schema_version": VERDICT_SCHEMA_VERSION,
        "protocol_lock_sha256": cfg.protocol_lock_sha256,
        "confirmatory": bool(strict_confirmatory),
    }
    if not strict_confirmatory:
        body["diagnostic_tag"] = NON_CONFIRMATORY_REDUCED_BOOTSTRAP_TAG
    body.update(
        {
            "confirmatory_scope": {
                "phase_k": resolved_phase,
                "vol_target": resolved_tau,
                "cost_bps": resolved_bps,
                "n_periods": int(b_cfg["truncate_to_periods"]),
                "bootstrap_replicates": int(b_cfg["replicates"]),
                "bootstrap_seed": int(b_cfg["seed"]),
                "primary_block_length": int(b_cfg["primary_block_length"]),
                "bootstrap_indices_sha256": str(primary_boot["indices_sha256"]),
            },
            "models": {
                "reference": cfg.default_ship,
                "challenger": cfg.primary_ml_challenger,
                "default_ship": cfg.default_ship,
            },
            "gates": {
                "gate_1_forecast_accuracy": {
                    "rule": "ci95_upper(QLIKE_ML - QLIKE_EWMA) < 0.0",
                    "threshold": cfg.gate_1_qlike_upper_max,
                    "point_diff": qlike_point,
                    "ci95_lower": qlike_ci95_lower,
                    "ci95_upper": qlike_ci95_upper,
                    "passed": gate_1_pass,
                },
                "gate_2_risk_target_tracking": {
                    "rule": "ci95_upper(RMSE_ML - RMSE_EWMA) < 0.0",
                    "threshold": cfg.gate_2_rmse_upper_max,
                    "point_diff": rmse_point,
                    "ci95_lower": rmse_ci95_lower,
                    "ci95_upper": rmse_ci95_upper,
                    "passed": gate_2_pass,
                },
                "gate_3_implementation_economics": {
                    "sharpe_lcb_rule": "percentile_5(Sharpe_ML - Sharpe_EWMA) >= -0.10 at 5 bps",
                    "sharpe_lcb_threshold": cfg.gate_3_sharpe_lcb_min,
                    "sharpe_point_diff_5bps": sharpe_diff_5bps,
                    "sharpe_diff_p05": sharpe_p05,
                    "sharpe_lcb_passed": gate_3_sharpe_pass,
                    "turnover_rule": "incremental_annualized_etf_turnover_ratio <= 1.0",
                    "turnover_threshold": cfg.gate_3_incremental_turnover_max,
                    "incremental_turnover_ratio": inc_turnover,
                    "turnover_passed": gate_3_turnover_pass,
                    "passed": gate_3_pass,
                },
            },
            "costs_erased_gross_advantage": costs_erased_gross_advantage,
            "gross_to_net_check": {
                "sharpe_diff_0bps": sharpe_diff_0bps,
                "sharpe_diff_5bps": sharpe_diff_5bps,
            },
            "decision": decision,
            "shipped_model": shipped_model,
            "headline": headline,
        }
    )
    signed = sign_gate_verdict(body)
    validate_verdict_headline(signed["headline"], signed)
    return signed


def summarize_five_phase_sensitivity(
    phase_effects: Mapping[int, Mapping[str, float]],
    *,
    lock: ProtocolLock | None = None,
) -> dict[str, Any]:
    """Summarize paired effects across all 5 phases ``k in {0, 1, 2, 3, 4}`` with overlap disclosure."""
    cfg = load_evaluator_config(lock)
    expected_phases = set(cfg.all_phases)
    provided_phases = {int(k) for k in phase_effects.keys()}
    if provided_phases != expected_phases:
        raise ValueError(f"Five-phase sensitivity requires exact phases {sorted(expected_phases)}, got {sorted(provided_phases)}")

    normalized = {int(k): dict(v) for k, v in phase_effects.items()}
    metric_keys = sorted(set().union(*(m.keys() for m in normalized.values())))
    if not metric_keys:
        raise ValueError("phase_effects entries must contain at least one metric")

    metrics_summary: dict[str, Any] = {}
    for metric in metric_keys:
        vals = {k: float(normalized[k][metric]) for k in cfg.all_phases}
        for k, v in vals.items():
            if not math.isfinite(v):
                raise ValueError(f"Non-finite value for phase k={k}, metric {metric!r}")
        arr = np.array([vals[k] for k in cfg.all_phases], dtype=float)
        n_neg = int(np.sum(arr < 0.0))
        n_pos = int(np.sum(arr > 0.0))
        n_zero = int(np.sum(arr == 0.0))
        k0_sign = 1 if vals[0] > 0.0 else (-1 if vals[0] < 0.0 else 0)
        reversals_vs_k0 = sum(
            1
            for k in cfg.all_phases
            if k != 0 and (1 if vals[k] > 0.0 else (-1 if vals[k] < 0.0 else 0)) != k0_sign
        )
        strict_opposite_vs_k0 = sum(
            1
            for k in cfg.all_phases
            if k != 0 and k0_sign != 0 and (1 if vals[k] > 0.0 else (-1 if vals[k] < 0.0 else 0)) == -k0_sign
        )
        metrics_summary[metric] = {
            "by_phase": {str(k): vals[k] for k in cfg.all_phases},
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "range": float(np.max(arr) - np.min(arr)),
            "n_negative": n_neg,
            "n_positive": n_pos,
            "n_zero": n_zero,
            "sign_reversal": bool(n_neg > 0 and n_pos > 0),
            "sign_reversals_vs_k0": int(reversals_vs_k0),
            "strict_opposite_sign_vs_k0": int(strict_opposite_vs_k0),
        }

    return {
        "confirmatory": False,
        "disclosure": FIVE_PHASE_OVERLAP_DISCLOSURE,
        "phases": list(cfg.all_phases),
        "metrics": metrics_summary,
    }


def build_reporting_waterfall(
    bootstrap_result: Mapping[str, Any],
    tracking_audit: Mapping[str, Any],
    economics_by_cost_bps: Mapping[float, Mapping[str, Any]],
    *,
    vol_target_sensitivity: Mapping[str, Any] | None = None,
    five_phase_sensitivity: Mapping[str, Any] | None = None,
    fixed_share_sensitivity: Mapping[str, Any] | None = None,
    lock: ProtocolLock | None = None,
) -> dict[str, Any]:
    """Assemble the strictly ordered reporting waterfall: ``sleeve_qlike -> gross_tracking_rmse -> net_economics``."""
    cfg = load_evaluator_config(lock)
    grid_map = {float(bps): dict(v) for bps, v in economics_by_cost_bps.items()}
    missing_bps = [bps for bps in cfg.cost_sensitivity_grid_bps if bps not in grid_map]
    if missing_bps:
        raise ValueError(f"economics_by_cost_bps missing locked grid points: {missing_bps}")

    ordered_grid = {f"{bps:.1f}bps": grid_map[bps] for bps in cfg.cost_sensitivity_grid_bps}
    econ_0 = grid_map[0.0]
    econ_5 = grid_map[cfg.baseline_one_way_cost_bps]
    costs_erased = bool((float(econ_0["net_sharpe_diff"]) > 0.0) and (float(econ_5["net_sharpe_diff"]) <= 0.0))

    pt = bootstrap_result["point_estimates"]
    primary_boot = bootstrap_result["primary"]
    sens_boot = bootstrap_result["sensitivities"]

    waterfall: dict[str, Any] = {
        "sleeve_qlike": {
            "qlike_chal": pt["qlike_chal"],
            "qlike_ref": pt["qlike_ref"],
            "qlike_diff": pt["qlike_diff"],
            "qlike_audit_chal": pt["qlike_audit_chal"],
            "qlike_audit_ref": pt["qlike_audit_ref"],
            "bootstrap_primary": primary_boot["qlike_diff"],
            "bootstrap_sensitivities": {k: v["qlike_diff"] for k, v in sens_boot.items()},
        },
        "gross_tracking_rmse": {
            "vol_target": tracking_audit["vol_target"],
            "n_periods": tracking_audit["n_periods"],
            "sizing_rule_separation_disclosure": tracking_audit["sizing_rule_separation_disclosure"],
            "chal": tracking_audit["chal"],
            "ref": tracking_audit["ref"],
            "rmse_diff": tracking_audit["rmse_diff"],
            "bootstrap_primary": primary_boot["rmse_diff"],
            "bootstrap_sensitivities": {k: v["rmse_diff"] for k, v in sens_boot.items()},
            "cap_audit_2x2": tracking_audit["cap_audit_2x2"],
            "neither_capped_diagnostic": tracking_audit["neither_capped_diagnostic"],
            "ex_post_attainability_split": tracking_audit["ex_post_attainability_split"],
        },
        "net_economics": {
            "execution_idealization_disclosure": EXECUTION_IDEALIZATION_DISCLOSURE,
            "baseline_cost_bps": cfg.baseline_one_way_cost_bps,
            "cost_sensitivity_grid_bps": list(cfg.cost_sensitivity_grid_bps),
            "baseline_5bps": econ_5,
            "cost_grid": ordered_grid,
            "bootstrap_primary_sharpe_diff_5bps": primary_boot["sharpe_diff"],
            "bootstrap_sensitivities_sharpe_diff_5bps": {k: v["sharpe_diff"] for k, v in sens_boot.items()},
            "costs_erased_gross_advantage": costs_erased,
        },
    }
    if vol_target_sensitivity is not None:
        waterfall["vol_target_sensitivity"] = dict(vol_target_sensitivity)
    if five_phase_sensitivity is not None:
        waterfall["five_phase_sensitivity"] = dict(five_phase_sensitivity)
    if fixed_share_sensitivity is not None:
        waterfall["fixed_share_sensitivity"] = dict(fixed_share_sensitivity)

    assert list(waterfall.keys())[:3] == ["sleeve_qlike", "gross_tracking_rmse", "net_economics"]
    return waterfall
