"""Covariance vs. direct variance attribution experiment (PROJECT_SPEC.md §5).

Holds marginal SPY and TLT daily variance forecasts strictly fixed and identical across
correlation estimators, varying ONLY the SPY-TLT correlation inside:

    h_t^cov(rho_t) = hold_sessions * (w^T Sigma_t(rho_t) w)
                   = 5 * (w_spy^2 * v_spy + w_tlt^2 * v_tlt + 2 * w_spy * w_tlt * rho_t * sqrt(v_spy * v_tlt))

with explicit disclosure of the starting-weight ``w = [0.60, 0.40]^T`` approximation, and
compares paired evaluation QLIKE and error decomposition against direct sleeve variance forecasts.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .accounting import build_drifting_sleeve_series
from .models import (
    audit_qlike_inputs,
    compute_ewma_daily_variance,
    compute_qlike,
    compute_qlike_per_obs,
    load_modeling_config,
)
from .protocol_loader import ProtocolLock

STARTING_WEIGHT_APPROXIMATION_DISCLOSURE = (
    "Uses fixed starting reset weights w = [0.60, 0.40]^T in h_t^cov = 5 * w^T Sigma_t w "
    "rather than intra-period drifting share weights; marginal SPY and TLT daily variance "
    "forecasts are held strictly identical across all correlation variants so paired differences "
    "isolate SPY-TLT correlation estimation alone."
)
_CORR_CLIP = 0.999999


def compute_covariance_sleeve_variance(
    v_spy: np.ndarray | pd.Series,
    v_tlt: np.ndarray | pd.Series,
    corr: np.ndarray | pd.Series,
    *,
    w_spy: float = 0.6,
    w_tlt: float = 0.4,
    hold_sessions: int = 5,
    eps: float = 1e-10,
) -> tuple[np.ndarray, int]:
    """Compute ``h_t^cov = hold_sessions * w^T Sigma_t w`` from fixed marginals and correlation ``corr``.

    Returns ``(h_cov, floor_activation_count)``.
    """
    vs = np.asarray(v_spy, dtype=float)
    vt = np.asarray(v_tlt, dtype=float)
    rho = np.asarray(corr, dtype=float)
    if not (vs.shape == vt.shape == rho.shape) or vs.ndim != 1:
        raise ValueError("v_spy, v_tlt, and corr must be 1D arrays of equal length")
    if np.any(~np.isfinite(vs)) or np.any(~np.isfinite(vt)) or np.any(~np.isfinite(rho)):
        raise ValueError("v_spy, v_tlt, and corr must be finite")
    if np.any(vs < 0.0) or np.any(vt < 0.0):
        raise ValueError("Marginal variances v_spy and v_tlt must be non-negative")

    rho_clipped = np.clip(rho, -_CORR_CLIP, _CORR_CLIP)
    cov_term = 2.0 * w_spy * w_tlt * rho_clipped * np.sqrt(vs * vt)
    daily_var = (w_spy ** 2) * vs + (w_tlt ** 2) * vt + cov_term
    raw_h = float(hold_sessions) * daily_var
    floor_hits = int(np.sum(raw_h < eps))
    return np.maximum(raw_h, eps), floor_hits


def _causal_expanding_correlation(r_spy: pd.Series, r_tlt: pd.Series, *, min_periods: int = 21) -> pd.Series:
    """Strictly causal expanding Pearson correlation ``rho_{<= t}`` using returns ending ``<= t``."""
    return r_spy.expanding(min_periods=min_periods).corr(r_tlt)


def run_correlation_attribution(
    spy_df: pd.DataFrame,
    tlt_df: pd.DataFrame,
    *,
    eval_freeze_dates: Sequence[str] | None = None,
    marginal_lambda: float | None = None,
    constant_corr_cutoff_date: str | None = None,
    lock: ProtocolLock | None = None,
) -> dict[str, Any]:
    """Run the pre-registered ``w^T Sigma_t w`` correlation attribution vs. direct sleeve variance.

    Parameters
    ----------
    spy_df, tlt_df:
        Aligned market frames (warm-up in dev mode) containing ``Close`` / ``Adj Close`` / ``Dividends``.
    eval_freeze_dates:
        Optional subset of freeze dates to score (must have mature ``y_t`` and valid 63d rolling history).
        If omitted, scores all mature sessions where 21d, 63d, and expanding correlations are finite.
    marginal_lambda:
        Single fixed EWMA decay shared across SPY marginal variance, TLT marginal variance, and direct
        60/40 reference sleeve variance (defaults to ``protocol.lock.json`` ``secondary_reference.lambda = 0.94``).
    constant_corr_cutoff_date:
        Optional ISO date; if provided, freezes the constant correlation at ``rho_{<= cutoff}`` for all
        evaluation dates ``> cutoff`` (otherwise uses strictly causal expanding ``rho_{<= t}`` at each ``t``).
    """
    cfg = load_modeling_config(lock)
    lam = cfg.fixed_ewma_lambda if marginal_lambda is None else float(marginal_lambda)
    eps = cfg.epsilon_variance
    w_s = cfg.sleeve_weight_spy
    w_t = cfg.sleeve_weight_tlt
    hold = cfg.hold_sessions

    sleeve = build_drifting_sleeve_series(spy_df, tlt_df, lock=lock)
    r_spy = sleeve["spy_total_return"].astype(float)
    r_tlt = sleeve["tlt_total_return"].astype(float)
    r_p = sleeve["sleeve_ref_return_1d"].astype(float)

    # Drop the initial NaN return row strictly before EWMA recursion.
    valid_ret = r_spy.notna() & r_tlt.notna() & r_p.notna()
    s_ret = sleeve.loc[valid_ret].copy()
    r_spy_v = s_ret["spy_total_return"].astype(float)
    r_tlt_v = s_ret["tlt_total_return"].astype(float)
    r_p_v = s_ret["sleeve_ref_return_1d"].astype(float)

    # Fixed, identical marginal daily variance forecasts for SPY and TLT + direct sleeve forecast.
    v_spy = pd.Series(
        compute_ewma_daily_variance((r_spy_v ** 2).to_numpy(dtype=float), lam, eps=eps),
        index=s_ret.index,
        dtype=float,
    )
    v_tlt = pd.Series(
        compute_ewma_daily_variance((r_tlt_v ** 2).to_numpy(dtype=float), lam, eps=eps),
        index=s_ret.index,
        dtype=float,
    )
    v_direct = pd.Series(
        compute_ewma_daily_variance((r_p_v ** 2).to_numpy(dtype=float), lam, eps=eps),
        index=s_ret.index,
        dtype=float,
    )
    h_direct_all = float(hold) * v_direct

    # Strictly causal SPY-TLT correlation variants using returns ending <= t.
    corr_exp = _causal_expanding_correlation(r_spy_v, r_tlt_v, min_periods=21)
    if constant_corr_cutoff_date is not None:
        cutoff = str(constant_corr_cutoff_date)
        hist_mask = r_spy_v.index <= cutoff
        if int(hist_mask.sum()) < 21:
            raise ValueError(f"Fewer than 21 returns <= constant_corr_cutoff_date {cutoff!r}")
        frozen_rho = float(r_spy_v.loc[hist_mask].corr(r_tlt_v.loc[hist_mask]))
        corr_const = pd.Series(
            np.where(r_spy_v.index <= cutoff, corr_exp.to_numpy(dtype=float), frozen_rho),
            index=s_ret.index,
            dtype=float,
        )
        const_corr_mode = f"frozen_expanding_at_{cutoff}"
    else:
        corr_const = corr_exp
        const_corr_mode = "causal_expanding_through_t"

    corr_21d = r_spy_v.rolling(21, min_periods=21).corr(r_tlt_v)
    corr_63d = r_spy_v.rolling(63, min_periods=63).corr(r_tlt_v)

    # Select evaluation origins with mature y_t and finite causal correlation estimates.
    mature_mask = (
        s_ret["label_is_mature"].astype(bool)
        & s_ret["y_t"].notna()
        & corr_const.notna()
        & corr_21d.notna()
        & corr_63d.notna()
    )
    if eval_freeze_dates is not None:
        target_set = [str(d) for d in eval_freeze_dates]
        missing = [d for d in target_set if d not in s_ret.index or not bool(mature_mask.loc[d])]
        if missing:
            raise ValueError(f"eval_freeze_dates missing mature labels or 63d correlation history: {missing[:5]}")
        eval_idx = pd.Index(target_set, name="session_date")
    else:
        eval_idx = s_ret.index[mature_mask]

    if len(eval_idx) == 0:
        raise ValueError("No eligible mature origins with 63d correlation history for attribution")

    y_eval = s_ret.loc[eval_idx, "y_t"].to_numpy(dtype=float)
    vs_eval = v_spy.loc[eval_idx].to_numpy(dtype=float)
    vt_eval = v_tlt.loc[eval_idx].to_numpy(dtype=float)
    rc_eval = corr_const.loc[eval_idx].to_numpy(dtype=float)
    r21_eval = corr_21d.loc[eval_idx].to_numpy(dtype=float)
    r63_eval = corr_63d.loc[eval_idx].to_numpy(dtype=float)
    h_dir_eval = h_direct_all.loc[eval_idx].to_numpy(dtype=float)

    h_const, fl_const = compute_covariance_sleeve_variance(
        vs_eval, vt_eval, rc_eval, w_spy=w_s, w_tlt=w_t, hold_sessions=hold, eps=eps
    )
    h_21, fl_21 = compute_covariance_sleeve_variance(
        vs_eval, vt_eval, r21_eval, w_spy=w_s, w_tlt=w_t, hold_sessions=hold, eps=eps
    )
    h_63, fl_63 = compute_covariance_sleeve_variance(
        vs_eval, vt_eval, r63_eval, w_spy=w_s, w_tlt=w_t, hold_sessions=hold, eps=eps
    )

    q_const = compute_qlike_per_obs(y_eval, h_const, eps=eps, lock=lock)
    q_21 = compute_qlike_per_obs(y_eval, h_21, eps=eps, lock=lock)
    q_63 = compute_qlike_per_obs(y_eval, h_63, eps=eps, lock=lock)
    q_dir = compute_qlike_per_obs(y_eval, h_dir_eval, eps=eps, lock=lock)

    marginal_part = float(hold) * ((w_s ** 2) * vs_eval + (w_t ** 2) * vt_eval)
    const_cov_part = h_const - marginal_part

    per_origin = pd.DataFrame(
        {
            "freeze_date": eval_idx.tolist(),
            "exit_maturity_date": s_ret.loc[eval_idx, "exit_maturity_date"].astype(str).tolist(),
            "y_t": y_eval,
            "v_spy": vs_eval,
            "v_tlt": vt_eval,
            "corr_const": rc_eval,
            "corr_21d": r21_eval,
            "corr_63d": r63_eval,
            "h_cov_const_corr": h_const,
            "h_cov_corr_21d": h_21,
            "h_cov_corr_63d": h_63,
            "h_direct": h_dir_eval,
            "variance_marginal_component": marginal_part,
            "variance_const_corr_component": const_cov_part,
            "variance_corr_shift_21d": h_21 - h_const,
            "variance_corr_shift_63d": h_63 - h_const,
            "qlike_cov_const_corr": q_const,
            "qlike_cov_corr_21d": q_21,
            "qlike_cov_corr_63d": q_63,
            "qlike_direct": q_dir,
            "delta_qlike_corr21_minus_const": q_21 - q_const,
            "delta_qlike_corr63_minus_const": q_63 - q_const,
            "delta_qlike_direct_minus_const": q_dir - q_const,
            "delta_qlike_direct_minus_corr21": q_dir - q_21,
            "delta_qlike_direct_minus_corr63": q_dir - q_63,
        }
    )

    def _err_stats(h_arr: np.ndarray) -> dict[str, float]:
        err = h_arr - y_eval
        return {
            "mean_qlike": compute_qlike(y_eval, h_arr, eps=eps, lock=lock),
            "mse": float(np.mean(err ** 2)),
            "mae": float(np.mean(np.abs(err))),
            "mean_bias": float(np.mean(err)),
            "mean_forecast": float(np.mean(h_arr)),
        }

    summary = {
        "metadata": {
            "starting_weight_approximation_disclosure": STARTING_WEIGHT_APPROXIMATION_DISCLOSURE,
            "weights": {"SPY": w_s, "TLT": w_t},
            "hold_sessions": hold,
            "marginal_lambda": lam,
            "constant_corr_mode": const_corr_mode,
            "n_obs": int(len(per_origin)),
            "date_start": str(eval_idx[0]),
            "date_end": str(eval_idx[-1]),
            "floor_activation_counts": {
                "cov_const_corr": fl_const,
                "cov_corr_21d": fl_21,
                "cov_corr_63d": fl_63,
            },
            "qlike_audits": {
                "cov_const_corr": audit_qlike_inputs(y_eval, h_const, eps=eps, lock=lock),
                "cov_corr_21d": audit_qlike_inputs(y_eval, h_21, eps=eps, lock=lock),
                "cov_corr_63d": audit_qlike_inputs(y_eval, h_63, eps=eps, lock=lock),
                "direct": audit_qlike_inputs(y_eval, h_dir_eval, eps=eps, lock=lock),
            },
        },
        "variants": {
            "cov_const_corr": _err_stats(h_const),
            "cov_corr_21d": _err_stats(h_21),
            "cov_corr_63d": _err_stats(h_63),
            "direct": _err_stats(h_dir_eval),
        },
        "paired_qlike_decomposition": {
            "corr21_minus_const": float(np.mean(q_21 - q_const)),
            "corr63_minus_const": float(np.mean(q_63 - q_const)),
            "direct_minus_const": float(np.mean(q_dir - q_const)),
            "direct_minus_corr21": float(np.mean(q_dir - q_21)),
            "direct_minus_corr63": float(np.mean(q_dir - q_63)),
            "mean_corr_const": float(np.mean(rc_eval)),
            "mean_corr_21d": float(np.mean(r21_eval)),
            "mean_corr_63d": float(np.mean(r63_eval)),
        },
    }
    # Sanity check exact additive decomposition identity:
    # (direct - const) == (corr21 - const) + (direct - corr21).
    decomp = summary["paired_qlike_decomposition"]
    assert math.isclose(
        decomp["direct_minus_const"],
        decomp["corr21_minus_const"] + decomp["direct_minus_corr21"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        decomp["direct_minus_const"],
        decomp["corr63_minus_const"] + decomp["direct_minus_corr63"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    return {"per_origin": per_origin, "summary": summary}
