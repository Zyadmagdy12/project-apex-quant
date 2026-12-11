"""One-sided 90% multiplicative conformal defensive policy & delayed ACI sensitivity.

Strictly implements ``protocol.lock.json`` ``conformal_defensive``:
  - Nonconformity score: ``s_i = y_i / h_i`` computed strictly from actually issued forecasts
    of the SAME ``model_name`` and SAME ``phase_k``.
  - Calibration window: latest ``104`` mature, same-phase, non-overlapping scores satisfying
    ``exit_maturity_date <= current_freeze_date`` (respecting the 1-session feedback delay).
  - Fewer than ``104`` mature same-phase scores keeps conformal strictly inactive.
  - 90% one-sided upper bound: ``h_t^upper = h_t * s_(95)``, where ``ceil((104 + 1) * 0.90) = 95``
    (0-based index ``94`` in ascending sorted order).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .models import compute_point_allocation, load_modeling_config
from .protocol_loader import ProtocolLock, load_protocol_lock


@dataclass(frozen=True)
class ConformalConfig:
    """Protocol-locked conformal defensive parameters from ``protocol.lock.json``."""

    window_size: int
    same_phase_only: bool
    one_sided_alpha: float
    order_statistic_rank: int
    start_trade_k0: int
    epsilon_variance: float
    primary_vol_target: float
    leverage_cap: float
    hold_sessions: int


def load_conformal_config(lock: ProtocolLock | None = None) -> ConformalConfig:
    """Load all conformal parameters strictly via ``load_protocol_lock()``."""
    resolved = lock if lock is not None else load_protocol_lock()
    mcfg = load_modeling_config(resolved)
    window_size = int(resolved.get("conformal_defensive.window_size"))
    alpha = float(resolved.get("conformal_defensive.one_sided_alpha"))
    rank = int(resolved.get("conformal_defensive.order_statistic_rank"))
    same_phase = bool(resolved.get("conformal_defensive.same_phase_only"))
    start_k0 = int(resolved.get("conformal_defensive.start_trade_k0"))
    if rank != math.ceil((window_size + 1) * (1.0 - alpha)):
        raise ValueError(f"Conformal rank {rank} inconsistent with window_size={window_size}, alpha={alpha}")
    if not same_phase:
        raise ValueError("Protocol lock requires same_phase_only=True")
    return ConformalConfig(
        window_size=window_size,
        same_phase_only=same_phase,
        one_sided_alpha=alpha,
        order_statistic_rank=rank,
        start_trade_k0=start_k0,
        epsilon_variance=mcfg.epsilon_variance,
        primary_vol_target=mcfg.primary_vol_target,
        leverage_cap=mcfg.leverage_cap,
        hold_sessions=mcfg.hold_sessions,
    )


def _normalize_issued_with_outcomes(
    issued_df: pd.DataFrame,
    y_by_freeze_date: Mapping[str, float] | pd.Series | None = None,
) -> pd.DataFrame:
    """Normalize issued forecasts DataFrame and attach realized ``y_t`` if provided separately."""
    required = {"freeze_date", "exit_maturity_date", "h_t", "a_t", "model_name", "phase_k"}
    missing = required - set(issued_df.columns)
    if missing:
        raise ValueError(f"issued_df missing required columns: {sorted(missing)}")

    df = issued_df.copy().reset_index(drop=True)
    df["freeze_date"] = df["freeze_date"].astype(str)
    df["exit_maturity_date"] = df["exit_maturity_date"].astype(str)
    df["model_name"] = df["model_name"].astype(str)
    df["phase_k"] = df["phase_k"].astype(int)
    df["h_t"] = df["h_t"].astype(float)
    df["a_t"] = df["a_t"].astype(float)

    if np.any(~np.isfinite(df["h_t"].to_numpy(dtype=float))) or np.any(df["h_t"].to_numpy(dtype=float) <= 0.0):
        raise ValueError("All issued forecasts h_t must be finite and strictly positive")

    if y_by_freeze_date is not None:
        if isinstance(y_by_freeze_date, pd.Series):
            y_map = {str(k): float(v) if pd.notna(v) else math.nan for k, v in y_by_freeze_date.items()}
        else:
            y_map = {str(k): float(v) if v is not None and not pd.isna(v) else math.nan for k, v in y_by_freeze_date.items()}
        df["y_t"] = [y_map.get(fd, math.nan) for fd in df["freeze_date"]]
    elif "y_t" not in df.columns:
        raise ValueError("Either issued_df must contain 'y_t' or y_by_freeze_date must be provided")
    else:
        df["y_t"] = df["y_t"].astype(float)

    finite_y = df["y_t"].dropna().to_numpy(dtype=float)
    if np.any(finite_y < 0.0):
        raise ValueError("Conformal hard-fail: negative realized y_t encountered")
    return df


def compute_conformal_quantile_multiplier(
    mature_scores: Sequence[float] | np.ndarray,
    *,
    window_size: int = 104,
    order_statistic_rank: int = 95,
) -> float | None:
    """Return exact ``s_(rank)`` over the latest ``window_size`` scores, or ``None`` if insufficient."""
    arr = np.asarray(mature_scores, dtype=float)
    if arr.ndim != 1:
        raise ValueError("mature_scores must be 1D")
    if arr.size < window_size:
        return None
    if not (1 <= order_statistic_rank <= window_size):
        raise ValueError(f"order_statistic_rank {order_statistic_rank} outside [1, {window_size}]")
    window = arr[-window_size:]
    if np.any(~np.isfinite(window)) or np.any(window < 0.0):
        raise ValueError("Nonconformity scores must be finite and non-negative")
    sorted_scores = np.sort(window)
    return float(sorted_scores[order_statistic_rank - 1])


def apply_conformal_defensive_policy(
    issued_df: pd.DataFrame,
    *,
    y_by_freeze_date: Mapping[str, float] | pd.Series | None = None,
    vol_target: float | None = None,
    lock: ProtocolLock | None = None,
) -> pd.DataFrame:
    """Apply the locked 104-score same-phase 90% one-sided multiplicative conformal policy.

    Processes each ``(model_name, phase_k)`` stream in complete isolation so scores from another
    model class or another phase ``k' != k`` can NEVER enter calibration.
    """
    cfg = load_conformal_config(lock)
    df = _normalize_issued_with_outcomes(issued_df, y_by_freeze_date=y_by_freeze_date)

    # Preserve caller vol_target if present on records, else protocol primary_vol_target.
    default_tau = cfg.primary_vol_target if vol_target is None else float(vol_target)
    if "vol_target" not in df.columns:
        df["vol_target"] = default_tau

    # Sort deterministically within each (model_name, phase_k) by freeze_date.
    result_frames: list[pd.DataFrame] = []
    for (model_name, phase_k), grp in df.groupby(["model_name", "phase_k"], sort=True):
        sub = grp.sort_values("freeze_date").reset_index(drop=True)
        if not sub["freeze_date"].is_unique:
            raise ValueError(f"Duplicate freeze_date in ({model_name}, phase_k={phase_k})")
        if "entry_moc_date" in sub.columns:
            entries = sub["entry_moc_date"].astype(str).tolist()
            exits = sub["exit_maturity_date"].astype(str).tolist()
            for idx_i in range(1, len(sub)):
                if entries[idx_i] < exits[idx_i - 1]:
                    raise ValueError(
                        f"Overlapping holding windows in ({model_name}, phase_k={phase_k}): "
                        f"entry {entries[idx_i]} < prior exit {exits[idx_i - 1]}"
                    )

        # Store only this (model_name, phase_k)'s actually issued historical trades:
        # list of (exit_maturity_date, freeze_date, s_i)
        issued_history: list[tuple[str, str, float]] = []
        out_rows: list[dict[str, Any]] = []

        for trade_pos, row in enumerate(sub.itertuples(index=False), start=1):
            fd = str(row.freeze_date)
            exit_d = str(row.exit_maturity_date)
            h_t = float(row.h_t)
            a_point = float(row.a_t)
            tau_row = float(row.vol_target) if vol_target is None else default_tau
            y_val = float(row.y_t) if pd.notna(row.y_t) else math.nan

            # Strictly mature, same-phase, same-model scores: exit_maturity_date <= current_freeze_date.
            mature_items = [item for item in issued_history if item[0] <= fd]
            mature_items.sort(key=lambda item: (item[0], item[1]))
            n_mature = len(mature_items)

            if n_mature < cfg.window_size:
                active = False
                mult_s95: float | None = None
                h_upper = h_t
                a_def = a_point
                cap_def = bool(a_def >= cfg.leverage_cap - 1e-15)
                cal_window_used = n_mature
                cal_cutoff = mature_items[-1][0] if mature_items else None
            else:
                window_items = mature_items[-cfg.window_size :]
                scores = np.array([item[2] for item in window_items], dtype=float)
                q_mult = compute_conformal_quantile_multiplier(
                    scores,
                    window_size=cfg.window_size,
                    order_statistic_rank=cfg.order_statistic_rank,
                )
                assert q_mult is not None
                active = True
                mult_s95 = q_mult
                h_upper = max(h_t * q_mult, cfg.epsilon_variance)
                a_def, cap_def = compute_point_allocation(
                    h_upper,
                    vol_target=tau_row,
                    leverage_cap=cfg.leverage_cap,
                    hold_sessions=cfg.hold_sessions,
                    lock=lock,
                )
                cal_window_used = cfg.window_size
                cal_cutoff = window_items[-1][0]

            exceeded = bool(active and math.isfinite(y_val) and y_val > h_upper)
            rec = row._asdict()
            rec.update(
                {
                    "trade_seq": trade_pos,
                    "n_mature_same_phase": n_mature,
                    "calibration_window_used": cal_window_used,
                    "calibration_label_cutoff": cal_cutoff,
                    "conformal_active": active,
                    "multiplier_s95": mult_s95 if mult_s95 is not None else math.nan,
                    "h_t_upper": h_upper,
                    "a_t_defensive": a_def,
                    "cap_flag_defensive": cap_def,
                    "nonconformity_score": (y_val / h_t) if math.isfinite(y_val) else math.nan,
                    "exceeded_upper_bound": exceeded,
                }
            )
            out_rows.append(rec)

            # Record this trade's score into history for FUTURE trades (gated by exit_maturity_date <= future_freeze).
            if math.isfinite(y_val):
                issued_history.append((exit_d, fd, y_val / h_t))

        result_frames.append(pd.DataFrame(out_rows))

    return pd.concat(result_frames, ignore_index=True) if result_frames else pd.DataFrame()


def run_delayed_aci_sensitivity(
    issued_df: pd.DataFrame,
    *,
    y_by_freeze_date: Mapping[str, float] | pd.Series | None = None,
    gamma: float = 0.01,
    vol_target: float | None = None,
    lock: ProtocolLock | None = None,
) -> pd.DataFrame:
    """Optional delayed Adaptive Conformal Inference (ACI) sensitivity respecting 1-session feedback delay.

    Updates ``alpha_t`` strictly using mature active-trade exceedances satisfying
    ``exit_maturity_date <= current_freeze_date`` within the same ``(model_name, phase_k)`` stream.
    """
    if not math.isfinite(gamma) or gamma <= 0.0:
        raise ValueError(f"ACI step size gamma must be finite and > 0, got {gamma!r}")

    cfg = load_conformal_config(lock)
    df = _normalize_issued_with_outcomes(issued_df, y_by_freeze_date=y_by_freeze_date)
    default_tau = cfg.primary_vol_target if vol_target is None else float(vol_target)
    if "vol_target" not in df.columns:
        df["vol_target"] = default_tau

    result_frames: list[pd.DataFrame] = []
    for (model_name, phase_k), grp in df.groupby(["model_name", "phase_k"], sort=True):
        sub = grp.sort_values("freeze_date").reset_index(drop=True)
        issued_history: list[tuple[str, str, float]] = []
        # Pending feedback tuples for active ACI trades: (exit_maturity_date, freeze_date, err_indicator)
        pending_feedback: list[tuple[str, str, float]] = []
        alpha_t = cfg.one_sided_alpha
        n_feedback_applied = 0
        out_rows: list[dict[str, Any]] = []

        for trade_pos, row in enumerate(sub.itertuples(index=False), start=1):
            fd = str(row.freeze_date)
            exit_d = str(row.exit_maturity_date)
            h_t = float(row.h_t)
            a_point = float(row.a_t)
            tau_row = float(row.vol_target) if vol_target is None else default_tau
            y_val = float(row.y_t) if pd.notna(row.y_t) else math.nan

            # Consume ONLY mature feedback (exit_maturity_date <= fd), respecting 1-session delay.
            ready = [fb for fb in pending_feedback if fb[0] <= fd]
            if ready:
                ready.sort(key=lambda item: (item[0], item[1]))
                for _, _, err_j in ready:
                    alpha_t = float(np.clip(alpha_t + gamma * (cfg.one_sided_alpha - err_j), 0.0, 1.0))
                    n_feedback_applied += 1
                pending_feedback = [fb for fb in pending_feedback if fb[0] > fd]

            mature_items = [item for item in issued_history if item[0] <= fd]
            mature_items.sort(key=lambda item: (item[0], item[1]))
            n_mature = len(mature_items)

            if n_mature < cfg.window_size:
                active = False
                aci_rank: int | None = None
                aci_mult: float | None = None
                h_upper = h_t
                a_aci = a_point
                cap_aci = bool(a_aci >= cfg.leverage_cap - 1e-15)
            else:
                window_scores = np.sort(np.array([item[2] for item in mature_items[-cfg.window_size :]], dtype=float))
                rank_t = int(math.ceil((cfg.window_size + 1) * (1.0 - alpha_t)))
                active = True
                aci_rank = rank_t
                if rank_t > cfg.window_size:
                    aci_mult = math.inf
                    h_upper = math.inf
                    a_aci = 0.0
                    cap_aci = False
                elif rank_t <= 0:
                    aci_mult = 0.0
                    h_upper = cfg.epsilon_variance
                    a_aci, cap_aci = compute_point_allocation(
                        h_upper,
                        vol_target=tau_row,
                        leverage_cap=cfg.leverage_cap,
                        hold_sessions=cfg.hold_sessions,
                        lock=lock,
                    )
                else:
                    aci_mult = float(window_scores[rank_t - 1])
                    h_upper = max(h_t * aci_mult, cfg.epsilon_variance)
                    a_aci, cap_aci = compute_point_allocation(
                        h_upper,
                        vol_target=tau_row,
                        leverage_cap=cfg.leverage_cap,
                        hold_sessions=cfg.hold_sessions,
                        lock=lock,
                    )

            exceeded = bool(active and math.isfinite(y_val) and y_val > h_upper)
            out_rows.append(
                {
                    "model_name": model_name,
                    "phase_k": phase_k,
                    "trade_seq": trade_pos,
                    "freeze_date": fd,
                    "exit_maturity_date": exit_d,
                    "n_mature_same_phase": n_mature,
                    "conformal_active": active,
                    "alpha_t": alpha_t,
                    "aci_rank": aci_rank,
                    "aci_multiplier": aci_mult if aci_mult is not None else math.nan,
                    "h_t_upper_aci": h_upper,
                    "a_t_aci": a_aci,
                    "cap_flag_aci": cap_aci,
                    "n_feedback_applied": n_feedback_applied,
                    "exceeded_upper_bound_aci": exceeded,
                }
            )

            if math.isfinite(y_val):
                issued_history.append((exit_d, fd, y_val / h_t))
                if active:
                    pending_feedback.append((exit_d, fd, 1.0 if exceeded else 0.0))

        result_frames.append(pd.DataFrame(out_rows))

    return pd.concat(result_frames, ignore_index=True) if result_frames else pd.DataFrame()


def _exceedance_clustering_stats(exceed_flags: Sequence[bool]) -> tuple[int, int]:
    """Return ``(max_consecutive_exceedances, n_clusters_len_ge_2)``."""
    max_run = 0
    clusters_ge_2 = 0
    cur = 0
    for flag in exceed_flags:
        if flag:
            cur += 1
            if cur > max_run:
                max_run = cur
        else:
            if cur >= 2:
                clusters_ge_2 += 1
            cur = 0
    if cur >= 2:
        clusters_ge_2 += 1
    return max_run, clusters_ge_2


def summarize_conformal_diagnostics(
    conformal_df: pd.DataFrame,
    *,
    high_risk_quantile: float = 0.75,
    high_risk_mask: Sequence[bool] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exceedance rate, clustering, bound width, and ex-ante high-risk coverage."""
    if conformal_df.empty:
        raise ValueError("conformal_df is empty")
    if not (0.0 < high_risk_quantile < 1.0):
        raise ValueError(f"high_risk_quantile must lie in (0, 1), got {high_risk_quantile!r}")

    active = conformal_df.loc[conformal_df["conformal_active"].astype(bool) & conformal_df["y_t"].notna()].copy()
    n_total = int(len(conformal_df))
    n_active = int(len(active))
    if n_active == 0:
        return {
            "n_total_trades": n_total,
            "n_active_trades": 0,
            "exceedance_count": 0,
            "exceedance_rate": math.nan,
            "empirical_coverage": math.nan,
            "max_consecutive_exceedances": 0,
            "exceedance_cluster_count": 0,
            "mean_bound_width_s95": math.nan,
            "median_bound_width_s95": math.nan,
            "ex_ante_high_risk_threshold_h_t": math.nan,
            "ex_ante_high_risk_n": 0,
            "ex_ante_high_risk_coverage": math.nan,
            "mean_allocation_point": math.nan,
            "mean_allocation_defensive": math.nan,
            "mean_allocation_reduction": math.nan,
        }

    exceed_flags = (active["y_t"].to_numpy(dtype=float) > active["h_t_upper"].to_numpy(dtype=float)).tolist()
    exc_count = int(sum(exceed_flags))
    exc_rate = float(exc_count / n_active)
    max_run, n_clusters = _exceedance_clustering_stats(exceed_flags)

    mults = active["multiplier_s95"].to_numpy(dtype=float)
    h_vals = active["h_t"].to_numpy(dtype=float)

    if high_risk_mask is not None:
        hr_mask = np.asarray(high_risk_mask, dtype=bool)
        if hr_mask.shape != (n_active,):
            raise ValueError(f"high_risk_mask shape {hr_mask.shape} != active count ({n_active},)")
        hr_thresh = math.nan
    else:
        # Strictly ex-ante high-risk definition based solely on ex-ante forecast h_t.
        hr_thresh = float(np.quantile(h_vals, high_risk_quantile))
        hr_mask = h_vals >= hr_thresh

    hr_n = int(np.sum(hr_mask))
    hr_cov = float(1.0 - np.mean(np.asarray(exceed_flags, dtype=float)[hr_mask])) if hr_n > 0 else math.nan

    a_pt = active["a_t"].to_numpy(dtype=float)
    a_def = active["a_t_defensive"].to_numpy(dtype=float)
    return {
        "n_total_trades": n_total,
        "n_active_trades": n_active,
        "exceedance_count": exc_count,
        "exceedance_rate": exc_rate,
        "empirical_coverage": 1.0 - exc_rate,
        "max_consecutive_exceedances": max_run,
        "exceedance_cluster_count": n_clusters,
        "mean_bound_width_s95": float(np.mean(mults)),
        "median_bound_width_s95": float(np.median(mults)),
        "ex_ante_high_risk_threshold_h_t": hr_thresh,
        "ex_ante_high_risk_n": hr_n,
        "ex_ante_high_risk_coverage": hr_cov,
        "mean_allocation_point": float(np.mean(a_pt)),
        "mean_allocation_defensive": float(np.mean(a_def)),
        "mean_allocation_reduction": float(np.mean(a_pt - a_def)),
    }
