"""Production accounting ledger, post-cost NAV fixed-point solver, and DTB3 cash accrual.

All locked constants, tolerances, cost schedules, and formulas are loaded via
``protocol_loader.load_protocol_lock()``.
"""

from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

from .protocol_loader import ProtocolLock, load_protocol_lock

NEXT_OPEN_EXECUTION_MODE = "next_open_execution_with_exact_open_to_close_segment"
_SIGN_PATTERNS: tuple[tuple[int, int], ...] = ((-1, -1), (-1, 1), (1, -1), (1, 1))
_DTB3_BILL_DAYS = 91.0
_DTB3_DISCOUNT_YEAR_DAYS = 360.0


@dataclass(frozen=True)
class AccountingConfig:
    """Protocol-locked accounting parameters loaded from ``protocol.lock.json``."""

    sleeve_weight_spy: float
    sleeve_weight_tlt: float
    hold_sessions: int
    solver_tolerance: float
    baseline_one_way_cost_bps: float
    cost_sensitivity_grid_bps: tuple[float, ...]
    primary_execution: str
    sensitivity_execution: str
    next_open_execution: str
    all_phases: tuple[int, ...]
    leverage_cap: float
    epsilon_variance: float
    corporate_action_mismatch_tol: float


def load_accounting_config(lock: ProtocolLock | None = None) -> AccountingConfig:
    """Load accounting constants strictly from ``protocol.lock.json``."""
    resolved = lock if lock is not None else load_protocol_lock()
    weights = resolved.get("clock_and_label.sleeve_reset_weights")
    return AccountingConfig(
        sleeve_weight_spy=float(weights["SPY"]),
        sleeve_weight_tlt=float(weights["TLT"]),
        hold_sessions=int(resolved.get("clock_and_label.hold_sessions")),
        solver_tolerance=float(resolved.get("accounting_and_costs.solver_tolerance")),
        baseline_one_way_cost_bps=float(resolved.get("accounting_and_costs.baseline_one_way_cost_bps")),
        cost_sensitivity_grid_bps=tuple(
            float(x) for x in resolved.get("accounting_and_costs.cost_sensitivity_grid_bps")
        ),
        primary_execution=str(resolved.get("accounting_and_costs.primary_execution")),
        sensitivity_execution=str(resolved.get("accounting_and_costs.sensitivity_execution")),
        next_open_execution=NEXT_OPEN_EXECUTION_MODE,
        all_phases=tuple(int(k) for k in resolved.get("calendar.all_phases")),
        leverage_cap=float(resolved.get("loss_and_metrics.leverage_cap")),
        epsilon_variance=float(resolved.get("loss_and_metrics.epsilon_variance")),
        corporate_action_mismatch_tol=float(
            resolved.get("missing_data_policy.corporate_action_mismatch_tol")
        ),
    )


def _as_finite_float(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(f"{name} must be a finite real number, got {type(value).__name__}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return out


def _as_positive_float(value: Any, name: str) -> float:
    out = _as_finite_float(value, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {out!r}")
    return out


def _reinvest_shares(shares: float, close_prev: float, dist: float, asset: str) -> float:
    """In-kind dividend/distribution reinvestment at ``Close_{s-1} - Dist_s``."""
    if dist == 0.0:
        return shares
    if dist < 0.0:
        raise ValueError(f"{asset} distribution must be non-negative, got {dist!r}")
    denom = close_prev - dist
    if denom <= 0.0:
        raise ValueError(f"{asset} close_prev - dist must be positive ({close_prev} - {dist})")
    return shares * (close_prev / denom)


def _calendar_gap_days(prev_iso: str, cur_iso: str) -> int:
    gap = (dt.date.fromisoformat(cur_iso) - dt.date.fromisoformat(prev_iso)).days
    if gap <= 0:
        raise ValueError(f"Non-positive calendar gap ({gap}) from {prev_iso} to {cur_iso}")
    return gap


def _normalize_date_str(val: Any) -> str:
    ts = pd.Timestamp(val)
    if pd.isna(ts):
        raise ValueError(f"Invalid date value: {val!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.strftime("%Y-%m-%d")


def _normalize_market_frame(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return a copy indexed by sorted unique ISO date strings ``YYYY-MM-DD``."""
    out = df.copy()
    if "session_date" in out.columns:
        dates = [_normalize_date_str(v) for v in out["session_date"]]
    elif "Date" in out.columns:
        dates = [_normalize_date_str(v) for v in out["Date"]]
    elif "date" in out.columns:
        dates = [_normalize_date_str(v) for v in out["date"]]
    else:
        dates = [_normalize_date_str(v) for v in out.index]
    out.index = pd.Index(dates, name="session_date")
    if out.index.has_duplicates:
        raise ValueError(f"{name} contains duplicate session dates")
    return out.sort_index()


def compute_dtb3_session_growth(d_pct: float, delta_calendar_days: int) -> float:
    """Convert ALFRED ``DTB3`` bank-discount quote (%) to actual calendar-day cash growth.

    Exact formula from ``protocol.lock.json``:
      ``d = d_pct / 100.0``
      ``P = 100.0 * (1.0 - d * 91.0 / 360.0)``
      ``r_1cal = (100.0 / P) ** (1.0 / 91.0) - 1.0``
      ``growth = (1.0 + r_1cal) ** delta_calendar_days - 1.0``
    Evaluated via ``expm1``/``log1p`` to avoid float64 cancellation error.
    """
    d_val = _as_finite_float(d_pct, "d_pct")
    if isinstance(delta_calendar_days, bool) or not isinstance(delta_calendar_days, (int, np.integer)):
        raise TypeError(f"delta_calendar_days must be int, got {type(delta_calendar_days).__name__}")
    delta = int(delta_calendar_days)
    if delta < 0:
        raise ValueError(f"delta_calendar_days must be non-negative, got {delta}")

    discount_frac = (d_val / 100.0) * (_DTB3_BILL_DAYS / _DTB3_DISCOUNT_YEAR_DAYS)
    if discount_frac >= 1.0:
        raise ValueError(f"Invalid DTB3 discount quote {d_val!r}: implies non-positive T-bill price")
    if d_val == 0.0 or delta == 0:
        return 0.0
    # Algebraically identical to (100 / P)**(delta / 91) - 1 with P = 100 * (1 - discount_frac).
    return float(math.expm1(-(delta / _DTB3_BILL_DAYS) * math.log1p(-discount_frac)))


def compute_drifting_sleeve_label(
    sessions: Sequence[Mapping[str, Any]],
    initial_sleeve_value: float = 100_000.0,
) -> float:
    """Compute the 5-session variance label ``y_t`` for a self-financing drifting 60/40 sleeve.

    Resets to protocol 60% SPY / 40% TLT at ``t1`` MOC close, reinvests session
    dividends into the paying asset at close, lets weights drift across ``t2..t6``
    without daily rebalancing, and excludes ``t0 -> t1`` and post-maturity sessions.
    """
    cfg = load_accounting_config()
    v0 = _as_positive_float(initial_sleeve_value, "initial_sleeve_value")

    by_label: dict[str, Mapping[str, Any]] = {}
    for row in sessions:
        lbl = str(row["label"])
        if lbl in by_label:
            raise ValueError(f"Duplicate session label: {lbl!r}")
        by_label[lbl] = row

    required = ["t1"] + [f"t{i}" for i in range(2, 2 + cfg.hold_sessions)]
    missing = [lbl for lbl in required if lbl not in by_label]
    if missing:
        raise ValueError(f"Missing required session label(s): {missing}")

    t1 = by_label["t1"]
    spy_prev = _as_positive_float(t1["SPY_close"], "t1.SPY_close")
    tlt_prev = _as_positive_float(t1["TLT_close"], "t1.TLT_close")
    q_spy = cfg.sleeve_weight_spy * v0 / spy_prev
    q_tlt = cfg.sleeve_weight_tlt * v0 / tlt_prev
    v_prev = v0

    y_t = 0.0
    for lbl in required[1:]:
        row = by_label[lbl]
        spy_c = _as_positive_float(row["SPY_close"], f"{lbl}.SPY_close")
        tlt_c = _as_positive_float(row["TLT_close"], f"{lbl}.TLT_close")
        spy_dist = _as_finite_float(row.get("SPY_dividends", 0.0), f"{lbl}.SPY_dividends") + _as_finite_float(
            row.get("SPY_capital_gains", 0.0), f"{lbl}.SPY_capital_gains"
        )
        tlt_dist = _as_finite_float(row.get("TLT_dividends", 0.0), f"{lbl}.TLT_dividends") + _as_finite_float(
            row.get("TLT_capital_gains", 0.0), f"{lbl}.TLT_capital_gains"
        )
        q_spy = _reinvest_shares(q_spy, spy_prev, spy_dist, "SPY")
        q_tlt = _reinvest_shares(q_tlt, tlt_prev, tlt_dist, "TLT")
        v_cur = q_spy * spy_c + q_tlt * tlt_c
        r_p = v_cur / v_prev - 1.0
        y_t += r_p * r_p
        v_prev = v_cur
        spy_prev = spy_c
        tlt_prev = tlt_c

    return float(y_t)


def solve_post_cost_nav_rebalance(
    N_pre: float,
    x0_spy: float,
    x0_tlt: float,
    cash0: float,
    a_t: float,
    w_spy: float,
    w_tlt: float,
    c: float,
) -> dict[str, Any]:
    """Solve the exact piecewise-linear post-cost NAV fixed-point rebalance equation.

    Equation: ``N_post = N_pre - c * (|w_spy * N_post - x0_spy| + |w_tlt * N_post - x0_tlt|)``.
    Here ``w_spy`` and ``w_tlt`` are the target portfolio weights (already scaled by ``a_t``).
    Costs are debited once per ETF dollar traded; balancing cash is never double-charged.
    """
    cfg = load_accounting_config()
    n_pre = _as_finite_float(N_pre, "N_pre")
    x_spy = _as_finite_float(x0_spy, "x0_spy")
    x_tlt = _as_finite_float(x0_tlt, "x0_tlt")
    c0 = _as_finite_float(cash0, "cash0")
    alloc = _as_finite_float(a_t, "a_t")
    ws = _as_finite_float(w_spy, "w_spy")
    wt = _as_finite_float(w_tlt, "w_tlt")
    cost_rate = _as_finite_float(c, "c")

    if n_pre < 0.0:
        raise ValueError(f"N_pre must be non-negative, got {n_pre!r}")
    if cost_rate < 0.0:
        raise ValueError(f"c must be non-negative, got {cost_rate!r}")
    if not (0.0 <= alloc <= cfg.leverage_cap):
        raise ValueError(f"a_t must lie in [0, {cfg.leverage_cap}], got {alloc!r}")
    if ws < 0.0 or wt < 0.0:
        raise ValueError(f"Target weights must be non-negative, got w_spy={ws!r}, w_tlt={wt!r}")
    if abs((ws + wt) - alloc) > 1e-12:
        raise ValueError(f"Target weights w_spy + w_tlt ({ws + wt}) must equal a_t ({alloc})")

    scale = max(1.0, abs(n_pre))
    tol = cfg.solver_tolerance * scale
    if abs((x_spy + x_tlt + c0) - n_pre) > max(1e-9, tol):
        raise ValueError(
            f"Pre-rebalance accounting mismatch: x0_spy + x0_tlt + cash0 ({x_spy + x_tlt + c0}) != N_pre ({n_pre})"
        )
    if cost_rate * (ws + wt) >= 1.0:
        raise ValueError(f"Cost rate c={cost_rate} too large for total risky weight {ws + wt}")

    if cost_rate == 0.0 or n_pre == 0.0:
        n_post = n_pre
    else:
        # f(N) = N + c*(|ws*N - x_spy| + |wt*N - x_tlt|) is strictly increasing with a unique root.
        # On every sign region, the linear lower bound agrees with f(N) iff the sign pattern matches.
        best_n = n_pre
        best_res = math.inf
        for s_spy, s_tlt in _SIGN_PATTERNS:
            denom = 1.0 + cost_rate * (s_spy * ws + s_tlt * wt)
            cand = (n_pre + cost_rate * (s_spy * x_spy + s_tlt * x_tlt)) / denom
            res = abs(cand + cost_rate * (abs(ws * cand - x_spy) + abs(wt * cand - x_tlt)) - n_pre)
            if res < best_res:
                best_res = res
                best_n = cand
        n_post = best_n

    post_spy = ws * n_post
    post_tlt = wt * n_post
    spy_trade = post_spy - x_spy
    tlt_trade = post_tlt - x_tlt
    turnover = abs(spy_trade) + abs(tlt_trade)
    total_cost = cost_rate * turnover
    post_cash = (1.0 - alloc) * n_post
    cash_from_flow = c0 - spy_trade - tlt_trade - total_cost
    residual = abs(n_post - (n_pre - total_cost))

    if residual > tol:
        raise RuntimeError(f"Post-cost NAV fixed-point residual {residual:.3e} exceeded tolerance {tol:.3e}")
    if abs((post_spy + post_tlt + post_cash) - n_post) > tol:
        raise RuntimeError("Post-cost holdings identity violated: Shares_Value + Cash != N_post")
    if abs(post_cash - cash_from_flow) > tol:
        raise RuntimeError(
            f"Cash flow identity violated: (1-a_t)*N_post ({post_cash}) != cash0 - trades - cost ({cash_from_flow})"
        )

    funding_breach = bool(post_cash < 0.0)
    return {
        "N_post": float(n_post),
        "post_spy_dollars": float(post_spy),
        "post_tlt_dollars": float(post_tlt),
        "post_cash": float(post_cash),
        "spy_trade_dollars": float(spy_trade),
        "tlt_trade_dollars": float(tlt_trade),
        "total_turnover_dollars": float(turnover),
        "total_cost_dollars": float(total_cost),
        "fixed_point_residual": float(residual),
        "funding_breach": funding_breach,
        "funding_deficit_dollars": float(max(0.0, -post_cash)),
    }


def simulate_fixed_share_moc(
    cash_t: float,
    x0_spy: float,
    x0_tlt: float,
    a_t: float,
    c: float,
    spy_close_t: float,
    tlt_close_t: float,
    spy_close_t1: float,
    tlt_close_t1: float,
    overnight_cash_growth_t_to_t1: float,
) -> dict[str, Any]:
    """Prior-close fixed-share MOC execution sensitivity with explicit funding-breach logging.

    Sizes target shares at session ``t`` close via the post-cost NAV fixed point,
    accrues overnight cash to ``t+1`` close, executes frozen share orders unchanged
    at ``t+1`` close prices, debits ``c * turnover`` once, and never resizes orders.
    """
    cfg = load_accounting_config()
    c_t = _as_finite_float(cash_t, "cash_t")
    x_spy = _as_finite_float(x0_spy, "x0_spy")
    x_tlt = _as_finite_float(x0_tlt, "x0_tlt")
    alloc = _as_finite_float(a_t, "a_t")
    cost_rate = _as_finite_float(c, "c")
    p_spy_t = _as_positive_float(spy_close_t, "spy_close_t")
    p_tlt_t = _as_positive_float(tlt_close_t, "tlt_close_t")
    p_spy_t1 = _as_positive_float(spy_close_t1, "spy_close_t1")
    p_tlt_t1 = _as_positive_float(tlt_close_t1, "tlt_close_t1")
    g_cash = _as_finite_float(overnight_cash_growth_t_to_t1, "overnight_cash_growth_t_to_t1")

    w_spy = cfg.sleeve_weight_spy * alloc
    w_tlt = cfg.sleeve_weight_tlt * alloc
    n_t = x_spy + x_tlt + c_t
    sizing = solve_post_cost_nav_rebalance(
        N_pre=n_t,
        x0_spy=x_spy,
        x0_tlt=x_tlt,
        cash0=c_t,
        a_t=alloc,
        w_spy=w_spy,
        w_tlt=w_tlt,
        c=cost_rate,
    )

    q0_spy = x_spy / p_spy_t
    q0_tlt = x_tlt / p_tlt_t
    q_spy_target = sizing["post_spy_dollars"] / p_spy_t
    q_tlt_target = sizing["post_tlt_dollars"] / p_tlt_t
    delta_q_spy = q_spy_target - q0_spy
    delta_q_tlt = q_tlt_target - q0_tlt

    x_pre_spy_t1 = q0_spy * p_spy_t1
    x_pre_tlt_t1 = q0_tlt * p_tlt_t1
    cash_pre_t1 = c_t * (1.0 + g_cash)
    n_pre_t1 = x_pre_spy_t1 + x_pre_tlt_t1 + cash_pre_t1

    spy_trade = delta_q_spy * p_spy_t1
    tlt_trade = delta_q_tlt * p_tlt_t1
    post_spy = q_spy_target * p_spy_t1
    post_tlt = q_tlt_target * p_tlt_t1
    turnover = abs(spy_trade) + abs(tlt_trade)
    total_cost = cost_rate * turnover
    post_cash = cash_pre_t1 - spy_trade - tlt_trade - total_cost
    n_post = n_pre_t1 - total_cost

    tol = cfg.solver_tolerance * max(1.0, abs(n_pre_t1))
    if abs((post_spy + post_tlt + post_cash) - n_post) > tol:
        raise RuntimeError("Fixed-share MOC holdings identity violated: Shares_Value + Cash != N_post")

    funding_breach = bool(post_cash < 0.0)
    return {
        "N_size_at_t_close": float(sizing["N_post"]),
        "frozen_shares": {"SPY": float(q_spy_target), "TLT": float(q_tlt_target)},
        "N_pre_t1": float(n_pre_t1),
        "N_post": float(n_post),
        "post_spy_dollars": float(post_spy),
        "post_tlt_dollars": float(post_tlt),
        "post_cash": float(post_cash),
        "spy_trade_dollars": float(spy_trade),
        "tlt_trade_dollars": float(tlt_trade),
        "total_turnover_dollars": float(turnover),
        "total_cost_dollars": float(total_cost),
        "funding_breach": funding_breach,
        "funding_deficit_dollars": float(max(0.0, -post_cash)),
    }


def _extract_asset_arrays(
    df: pd.DataFrame,
    asset: str,
    tol_corp_action: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(close, total_dist, total_return_relative)`` aligned to ``df.index``."""
    if "Close" not in df.columns:
        raise ValueError(f"{asset} frame missing required 'Close' column")
    close = df["Close"].to_numpy(dtype=float)
    if np.any(~np.isfinite(close)) or np.any(close <= 0.0):
        raise ValueError(f"{asset} contains missing or non-positive Close values")

    div = df["Dividends"].to_numpy(dtype=float) if "Dividends" in df.columns else np.zeros_like(close)
    cap = df["Capital Gains"].to_numpy(dtype=float) if "Capital Gains" in df.columns else np.zeros_like(close)
    if np.any(~np.isfinite(div)) or np.any(div < 0.0) or np.any(~np.isfinite(cap)) or np.any(cap < 0.0):
        raise ValueError(f"{asset} contains invalid Dividends or Capital Gains values")
    dist = div + cap

    rel = np.full(len(close), np.nan, dtype=float)
    if len(close) > 1:
        denom = close[:-1] - dist[1:]
        if np.any(denom <= 0.0):
            raise ValueError(f"{asset} has Close_{{t-1}} - Dist_t <= 0")
        rel[1:] = close[1:] / denom

        if "Adj Close" in df.columns:
            adj = df["Adj Close"].to_numpy(dtype=float)
            if np.any(~np.isfinite(adj)) or np.any(adj <= 0.0):
                raise ValueError(f"{asset} contains invalid Adj Close values")
            adj_rel = adj[1:] / adj[:-1]
            max_diff = float(np.max(np.abs(rel[1:] - adj_rel)))
            if max_diff > tol_corp_action:
                raise ValueError(
                    f"{asset} corporate-action mismatch {max_diff:.3e} exceeds lock tolerance {tol_corp_action:.3e}"
                )
    return close, dist, rel


def build_drifting_sleeve_series(
    spy_df: pd.DataFrame,
    tlt_df: pd.DataFrame,
    *,
    schedule_df: pd.DataFrame | None = None,
    initial_sleeve_value: float = 100_000.0,
    lock: ProtocolLock | None = None,
) -> pd.DataFrame:
    """Build unscaled drifting 60/40 sleeve benchmark and 5-session variance label ``y_t``.

    When ``schedule_df`` is None, produces a daily table indexed by ``session_date``
    with daily total returns, the cumulative buy-and-hold drifting 60/40 sleeve value,
    and daily-origin 5-session drifting variance labels ``y_t`` (NaN when ``t+6`` falls
    outside the input slice). When ``schedule_df`` is provided, returns one row per
    scheduled trade with its exact drifting label ``y_t``.
    """
    cfg = load_accounting_config(lock)
    v0 = _as_positive_float(initial_sleeve_value, "initial_sleeve_value")

    spy = _normalize_market_frame(spy_df, "SPY")
    tlt = _normalize_market_frame(tlt_df, "TLT")
    if not spy.index.equals(tlt.index):
        raise ValueError("SPY and TLT frames must share identical sorted session_date indices")

    dates = spy.index.to_list()
    n = len(dates)
    spy_close, spy_dist, spy_rel = _extract_asset_arrays(spy, "SPY", cfg.corporate_action_mismatch_tol)
    tlt_close, tlt_dist, tlt_rel = _extract_asset_arrays(tlt, "TLT", cfg.corporate_action_mismatch_tol)
    w_spy, w_tlt = cfg.sleeve_weight_spy, cfg.sleeve_weight_tlt
    hold = cfg.hold_sessions

    if schedule_df is not None:
        date_to_idx = {d: i for i, d in enumerate(dates)}
        rows: list[dict[str, Any]] = []
        for rec in schedule_df.to_dict(orient="records"):
            entry_d = _normalize_date_str(rec["entry_moc_date"])
            ret_dates = [_normalize_date_str(d) for d in rec["return_end_dates"]]
            if len(ret_dates) != hold:
                raise ValueError(f"Expected {hold} return_end_dates, got {len(ret_dates)}")
            if entry_d not in date_to_idx:
                raise ValueError(f"entry_moc_date {entry_d} missing from market data")
            missing = [d for d in ret_dates if d not in date_to_idx]
            if missing:
                raise ValueError(f"return_end_dates missing from market data: {missing}")

            # Build session sequence matching compute_drifting_sleeve_label convention.
            sess: list[dict[str, Any]] = [
                {
                    "label": "t1",
                    "date": entry_d,
                    "SPY_close": float(spy_close[date_to_idx[entry_d]]),
                    "TLT_close": float(tlt_close[date_to_idx[entry_d]]),
                    "SPY_dividends": 0.0,
                    "TLT_dividends": 0.0,
                }
            ]
            for j, rd in enumerate(ret_dates, start=2):
                idx = date_to_idx[rd]
                sess.append(
                    {
                        "label": f"t{j}",
                        "date": rd,
                        "SPY_close": float(spy_close[idx]),
                        "TLT_close": float(tlt_close[idx]),
                        "SPY_dividends": float(spy_dist[idx]),
                        "TLT_dividends": float(tlt_dist[idx]),
                    }
                )
            y_val = compute_drifting_sleeve_label(sess, initial_sleeve_value=v0)
            rows.append(
                {
                    "phase_k": int(rec["phase_k"]) if "phase_k" in rec else 0,
                    "trade_num": int(rec["trade_num"]) if "trade_num" in rec else len(rows) + 1,
                    "freeze_date": _normalize_date_str(rec["freeze_date"]),
                    "entry_moc_date": entry_d,
                    "exit_maturity_date": _normalize_date_str(rec["exit_maturity_date"]),
                    "y_t": y_val,
                }
            )
        return pd.DataFrame(rows)

    spy_ret = spy_rel - 1.0
    tlt_ret = tlt_rel - 1.0
    sleeve_ref_ret = w_spy * spy_ret + w_tlt * tlt_ret

    # Unscaled cumulative buy-and-hold drifting 60/40 benchmark from session 0.
    cum_spy = np.ones(n, dtype=float)
    cum_tlt = np.ones(n, dtype=float)
    if n > 1:
        cum_spy[1:] = np.cumprod(spy_rel[1:])
        cum_tlt[1:] = np.cumprod(tlt_rel[1:])
    drifting_val = v0 * (w_spy * cum_spy + w_tlt * cum_tlt)
    drifting_ret = np.full(n, np.nan, dtype=float)
    if n > 1:
        drifting_ret[1:] = drifting_val[1:] / drifting_val[:-1] - 1.0

    # Daily-origin 5-session drifting variance label y_t (reset 60/40 at i+1, drift i+2..i+6).
    y_arr = np.full(n, np.nan, dtype=float)
    entry_dates: list[str | None] = [None] * n
    exit_dates: list[str | None] = [None] * n
    mature_flags = np.zeros(n, dtype=bool)
    max_origin = n - hold - 1
    if max_origin > 0:
        w_spy_cum = np.ones(max_origin, dtype=float)
        w_tlt_cum = np.ones(max_origin, dtype=float)
        v_prev = np.ones(max_origin, dtype=float)
        y_acc = np.zeros(max_origin, dtype=float)
        for j in range(1, hold + 1):
            w_spy_cum = w_spy_cum * spy_rel[1 + j : 1 + j + max_origin]
            w_tlt_cum = w_tlt_cum * tlt_rel[1 + j : 1 + j + max_origin]
            v_cur = w_spy * w_spy_cum + w_tlt * w_tlt_cum
            r_j = v_cur / v_prev - 1.0
            y_acc += r_j * r_j
            v_prev = v_cur
        y_arr[:max_origin] = y_acc
        mature_flags[:max_origin] = True
        for i in range(max_origin):
            entry_dates[i] = dates[i + 1]
            exit_dates[i] = dates[i + 1 + hold]

    return pd.DataFrame(
        {
            "spy_total_return": spy_ret,
            "tlt_total_return": tlt_ret,
            "sleeve_ref_return_1d": sleeve_ref_ret,
            "sleeve_drifting_value": drifting_val,
            "sleeve_drifting_return_1d": drifting_ret,
            "entry_moc_date": entry_dates,
            "exit_maturity_date": exit_dates,
            "y_t": y_arr,
            "label_is_mature": mature_flags,
        },
        index=pd.Index(dates, name="session_date"),
    )


def _normalize_dtb3_map(dtb3_df: pd.DataFrame) -> dict[str, float]:
    """Return ``{session_date: d_pct}`` directly from PIT-joined ALFRED DTB3 (no extra lag)."""
    norm = _normalize_market_frame(dtb3_df, "DTB3")
    col = "value" if "value" in norm.columns else ("DTB3" if "DTB3" in norm.columns else None)
    if col is None:
        raise ValueError("DTB3 frame must contain a 'value' or 'DTB3' column")
    vals = norm[col].to_numpy(dtype=float)
    if np.any(~np.isfinite(vals)):
        raise ValueError("DTB3 frame contains missing or non-finite values")
    return {d: float(v) for d, v in zip(norm.index.to_list(), vals)}


def _resolve_allocation(allocations: Mapping[str, float] | pd.Series, freeze_date: str, cap: float) -> float:
    if isinstance(allocations, pd.Series):
        if freeze_date not in allocations.index:
            raise KeyError(f"Missing allocation a_t for freeze_date {freeze_date!r}")
        raw = allocations.loc[freeze_date]
    else:
        if freeze_date not in allocations:
            raise KeyError(f"Missing allocation a_t for freeze_date {freeze_date!r}")
        raw = allocations[freeze_date]
    val = _as_finite_float(raw, f"a_t[{freeze_date}]")
    if not (0.0 <= val <= cap):
        raise ValueError(f"Allocation a_t[{freeze_date}]={val} outside [0, {cap}]")
    return val


def simulate_phase_portfolio(
    schedule_df: pd.DataFrame,
    spy_df: pd.DataFrame,
    tlt_df: pd.DataFrame,
    dtb3_df: pd.DataFrame,
    allocations: Mapping[str, float] | pd.Series,
    *,
    phase_k: int | None = None,
    cost_bps: float | None = None,
    execution_mode: str | None = None,
    initial_nav: float = 100_000.0,
    lock: ProtocolLock | None = None,
) -> dict[str, Any]:
    """Simulate a full phase ``k in {0..4}`` portfolio ledger across cost and execution modes.

    Enforces ``Shares_Value + Cash == NAV`` on every day, forbids zero-time returns
    (embedding rebalance costs into the first holding day's net return), uses PIT-joined
    ``DTB3`` as-is with exact calendar-day compounding, and supports all 3 execution modes:
      1. ``idealized_target_weight_moc_post_cost_nav``
      2. ``prior_close_fixed_share_orders_log_funding_breach``
      3. ``next_open_execution_with_exact_open_to_close_segment``
    """
    cfg = load_accounting_config(lock)
    nav0 = _as_positive_float(initial_nav, "initial_nav")
    bps = cfg.baseline_one_way_cost_bps if cost_bps is None else _as_finite_float(cost_bps, "cost_bps")
    if bps < 0.0:
        raise ValueError(f"cost_bps must be non-negative, got {bps!r}")
    c = bps / 10_000.0

    mode = cfg.primary_execution if execution_mode is None else str(execution_mode)
    valid_modes = {cfg.primary_execution, cfg.sensitivity_execution, cfg.next_open_execution}
    if mode not in valid_modes:
        raise ValueError(f"Unsupported execution_mode {mode!r}; expected one of {sorted(valid_modes)}")

    sched = schedule_df.copy()
    if phase_k is not None:
        if phase_k not in cfg.all_phases:
            raise ValueError(f"Unsupported phase_k {phase_k!r}; expected one of {cfg.all_phases}")
        if "phase_k" in sched.columns:
            sched = sched.loc[sched["phase_k"] == phase_k].copy()
        resolved_phase = int(phase_k)
    else:
        if "phase_k" in sched.columns:
            unique_phases = sorted(int(x) for x in sched["phase_k"].unique())
            if len(unique_phases) != 1 or unique_phases[0] not in cfg.all_phases:
                raise ValueError(f"schedule_df must contain exactly one valid phase_k, got {unique_phases}")
            resolved_phase = unique_phases[0]
        else:
            resolved_phase = 0

    if sched.empty:
        raise ValueError(f"No scheduled trades found for phase_k={resolved_phase}")
    if "trade_num" in sched.columns:
        sched = sched.sort_values("trade_num").reset_index(drop=True)
    else:
        sched = sched.reset_index(drop=True)
        sched["trade_num"] = np.arange(1, len(sched) + 1, dtype=int)

    spy = _normalize_market_frame(spy_df, "SPY")
    tlt = _normalize_market_frame(tlt_df, "TLT")
    if not spy.index.equals(tlt.index):
        raise ValueError("SPY and TLT frames must share identical sorted session_date indices")
    dtb3 = _normalize_dtb3_map(dtb3_df)

    spy_close_arr, spy_dist_arr, _ = _extract_asset_arrays(spy, "SPY", cfg.corporate_action_mismatch_tol)
    tlt_close_arr, tlt_dist_arr, _ = _extract_asset_arrays(tlt, "TLT", cfg.corporate_action_mismatch_tol)
    idx_map = {d: i for i, d in enumerate(spy.index.to_list())}

    need_open = mode == cfg.next_open_execution
    if need_open:
        for asset, frame in (("SPY", spy), ("TLT", tlt)):
            if "Open" not in frame.columns:
                raise ValueError(f"{asset} frame missing required 'Open' column for {mode}")
        spy_open_arr = spy["Open"].to_numpy(dtype=float)
        tlt_open_arr = tlt["Open"].to_numpy(dtype=float)
        if (
            np.any(~np.isfinite(spy_open_arr))
            or np.any(spy_open_arr <= 0.0)
            or np.any(~np.isfinite(tlt_open_arr))
            or np.any(tlt_open_arr <= 0.0)
        ):
            raise ValueError("SPY/TLT Open prices must be finite and strictly positive")
    else:
        spy_open_arr = np.empty(0, dtype=float)
        tlt_open_arr = np.empty(0, dtype=float)

    def _px_close(d: str) -> tuple[float, float]:
        if d not in idx_map:
            raise ValueError(f"Session {d} missing from SPY/TLT market data")
        i = idx_map[d]
        return float(spy_close_arr[i]), float(tlt_close_arr[i])

    def _px_open(d: str) -> tuple[float, float]:
        i = idx_map[d]
        return float(spy_open_arr[i]), float(tlt_open_arr[i])

    def _dist(d: str) -> tuple[float, float]:
        i = idx_map[d]
        return float(spy_dist_arr[i]), float(tlt_dist_arr[i])

    def _dtb3_val(d: str) -> float:
        if d not in dtb3:
            raise ValueError(f"Session {d} missing from PIT-joined DTB3 frame")
        return dtb3[d]

    trades = sched.to_dict(orient="records")
    for idx_t, rec in enumerate(trades):
        ret_dates = [_normalize_date_str(d) for d in rec["return_end_dates"]]
        if len(ret_dates) != cfg.hold_sessions:
            raise ValueError(f"Trade #{rec['trade_num']} has {len(ret_dates)} return_end_dates != {cfg.hold_sessions}")
        entry_d = _normalize_date_str(rec["entry_moc_date"])
        exit_d = _normalize_date_str(rec["exit_maturity_date"])
        if ret_dates[-1] != exit_d:
            raise ValueError(f"Trade #{rec['trade_num']} last return_end_date {ret_dates[-1]} != exit {exit_d}")
        if idx_t > 0:
            prev_exit = _normalize_date_str(trades[idx_t - 1]["exit_maturity_date"])
            if entry_d != prev_exit:
                raise ValueError(
                    f"Phase {resolved_phase} tiling gap: trade #{rec['trade_num']} entry {entry_d} != prior exit {prev_exit}"
                )

    daily_rows: list[dict[str, Any]] = []
    trade_rows: list[dict[str, Any]] = []
    seen_ledger_dates: set[str] = set()
    max_residual = 0.0

    q_spy = 0.0
    q_tlt = 0.0
    cash = nav0
    # Saved holdings at next trade's freeze_date (hold day 4 of prior trade) for fixed-share mode.
    saved_freeze_state: dict[str, tuple[float, float, float]] = {}

    prev_close_nav = nav0
    prev_session_for_open: str | None = None

    for t_idx, rec in enumerate(trades):
        trade_num = int(rec["trade_num"])
        freeze_d = _normalize_date_str(rec["freeze_date"])
        entry_d = _normalize_date_str(rec["entry_moc_date"])
        exit_d = _normalize_date_str(rec["exit_maturity_date"])
        ret_dates = [_normalize_date_str(d) for d in rec["return_end_dates"]]
        a_t = _resolve_allocation(allocations, freeze_d, cfg.leverage_cap)
        w_spy = cfg.sleeve_weight_spy * a_t
        w_tlt = cfg.sleeve_weight_tlt * a_t

        if mode == cfg.primary_execution:
            spy_e, tlt_e = _px_close(entry_d)
            x0_spy = q_spy * spy_e
            x0_tlt = q_tlt * tlt_e
            n_pre = x0_spy + x0_tlt + cash
            rebal = solve_post_cost_nav_rebalance(
                N_pre=n_pre,
                x0_spy=x0_spy,
                x0_tlt=x0_tlt,
                cash0=cash,
                a_t=a_t,
                w_spy=w_spy,
                w_tlt=w_tlt,
                c=c,
            )
            q_spy = rebal["post_spy_dollars"] / spy_e
            q_tlt = rebal["post_tlt_dollars"] / tlt_e
            cash = rebal["post_cash"]
            n_post = rebal["N_post"]
            turnover = rebal["total_turnover_dollars"]
            cost = rebal["total_cost_dollars"]
            breach = rebal["funding_breach"]
            deficit = rebal["funding_deficit_dollars"]

            trade_rows.append(
                {
                    "phase_k": resolved_phase,
                    "trade_num": trade_num,
                    "freeze_date": freeze_d,
                    "entry_moc_date": entry_d,
                    "exit_maturity_date": exit_d,
                    "a_t": a_t,
                    "execution_mode": mode,
                    "cost_bps": bps,
                    "N_pre": n_pre,
                    "N_post": n_post,
                    "turnover_dollars": turnover,
                    "cost_dollars": cost,
                    "funding_breach": breach,
                    "funding_deficit_dollars": deficit,
                    "open_to_close_return": math.nan,
                }
            )

            prev_s = entry_d
            prev_spy_c, prev_tlt_c = spy_e, tlt_e
            prev_nav = n_post
            for d_idx, cur_s in enumerate(ret_dates, start=1):
                if cur_s in seen_ledger_dates:
                    raise RuntimeError(f"Duplicate ledger session date (zero-time return forbidden): {cur_s}")
                seen_ledger_dates.add(cur_s)

                cur_spy_c, cur_tlt_c = _px_close(cur_s)
                d_spy, d_tlt = _dist(cur_s)
                q_spy = _reinvest_shares(q_spy, prev_spy_c, d_spy, "SPY")
                q_tlt = _reinvest_shares(q_tlt, prev_tlt_c, d_tlt, "TLT")
                g_cash = compute_dtb3_session_growth(_dtb3_val(cur_s), _calendar_gap_days(prev_s, cur_s))
                cash *= 1.0 + g_cash

                spy_val = q_spy * cur_spy_c
                tlt_val = q_tlt * cur_tlt_c
                nav_s = spy_val + tlt_val + cash
                residual = abs((spy_val + tlt_val + cash) - nav_s)
                max_residual = max(max_residual, residual)
                if residual > 1e-12 * max(1.0, abs(nav_s)):
                    raise RuntimeError(f"Ledger invariant breach on {cur_s}: residual={residual:.3e}")

                if d_idx == 1:
                    gross_ret = nav_s / n_post - 1.0
                    net_ret = nav_s / n_pre - 1.0
                    row_turn, row_cost, rebal_flag = turnover, cost, True
                else:
                    gross_ret = nav_s / prev_nav - 1.0
                    net_ret = gross_ret
                    row_turn, row_cost, rebal_flag = 0.0, 0.0, False

                daily_rows.append(
                    {
                        "session_date": cur_s,
                        "phase_k": resolved_phase,
                        "trade_num": trade_num,
                        "hold_day": d_idx,
                        "spy_shares": q_spy,
                        "tlt_shares": q_tlt,
                        "spy_value": spy_val,
                        "tlt_value": tlt_val,
                        "cash": cash,
                        "nav": nav_s,
                        "gross_return": gross_ret,
                        "net_return": net_ret,
                        "cash_growth": g_cash,
                        "turnover_dollars": row_turn,
                        "cost_dollars": row_cost,
                        "rebalance_occurred": rebal_flag,
                        "funding_breach": breach if d_idx == 1 else False,
                        "funding_deficit_dollars": deficit if d_idx == 1 else 0.0,
                        "accounting_residual": residual,
                    }
                )
                prev_s = cur_s
                prev_spy_c, prev_tlt_c = cur_spy_c, cur_tlt_c
                prev_nav = nav_s

        elif mode == cfg.sensitivity_execution:
            spy_f, tlt_f = _px_close(freeze_d)
            spy_e, tlt_e = _px_close(entry_d)
            if t_idx == 0:
                q_spy_f, q_tlt_f, cash_f = 0.0, 0.0, nav0
                # Overnight cash accrual from freeze_date to entry_moc_date before execution.
                g_on = compute_dtb3_session_growth(_dtb3_val(entry_d), _calendar_gap_days(freeze_d, entry_d))
                cash = cash_f * (1.0 + g_on)
            else:
                if freeze_d not in saved_freeze_state:
                    raise RuntimeError(f"Missing saved freeze-date state for {freeze_d} in fixed-share mode")
                q_spy_f, q_tlt_f, cash_f = saved_freeze_state[freeze_d]

            x_spy_f = q_spy_f * spy_f
            x_tlt_f = q_tlt_f * tlt_f
            sizing_t = solve_post_cost_nav_rebalance(
                N_pre=x_spy_f + x_tlt_f + cash_f,
                x0_spy=x_spy_f,
                x0_tlt=x_tlt_f,
                cash0=cash_f,
                a_t=a_t,
                w_spy=w_spy,
                w_tlt=w_tlt,
                c=c,
            )
            delta_q_spy = sizing_t["post_spy_dollars"] / spy_f - q_spy_f
            delta_q_tlt = sizing_t["post_tlt_dollars"] / tlt_f - q_tlt_f

            # Execute frozen share orders unchanged at t+1 close (never resize).
            n_pre = q_spy * spy_e + q_tlt * tlt_e + cash
            spy_trade = delta_q_spy * spy_e
            tlt_trade = delta_q_tlt * tlt_e
            turnover = abs(spy_trade) + abs(tlt_trade)
            cost = c * turnover
            q_spy += delta_q_spy
            q_tlt += delta_q_tlt
            cash = cash - spy_trade - tlt_trade - cost
            n_post = n_pre - cost

            rebal_res = abs((q_spy * spy_e + q_tlt * tlt_e + cash) - n_post)
            max_residual = max(max_residual, rebal_res)
            if rebal_res > 1e-12 * max(1.0, abs(n_pre)):
                raise RuntimeError(f"Fixed-share rebalance invariant breach on {entry_d}: residual={rebal_res:.3e}")

            breach = bool(cash < 0.0)
            deficit = float(max(0.0, -cash))
            trade_rows.append(
                {
                    "phase_k": resolved_phase,
                    "trade_num": trade_num,
                    "freeze_date": freeze_d,
                    "entry_moc_date": entry_d,
                    "exit_maturity_date": exit_d,
                    "a_t": a_t,
                    "execution_mode": mode,
                    "cost_bps": bps,
                    "N_pre": n_pre,
                    "N_post": n_post,
                    "turnover_dollars": turnover,
                    "cost_dollars": cost,
                    "funding_breach": breach,
                    "funding_deficit_dollars": deficit,
                    "open_to_close_return": math.nan,
                }
            )

            prev_s = entry_d
            prev_spy_c, prev_tlt_c = spy_e, tlt_e
            prev_nav = n_post
            for d_idx, cur_s in enumerate(ret_dates, start=1):
                if cur_s in seen_ledger_dates:
                    raise RuntimeError(f"Duplicate ledger session date (zero-time return forbidden): {cur_s}")
                seen_ledger_dates.add(cur_s)

                cur_spy_c, cur_tlt_c = _px_close(cur_s)
                d_spy, d_tlt = _dist(cur_s)
                q_spy = _reinvest_shares(q_spy, prev_spy_c, d_spy, "SPY")
                q_tlt = _reinvest_shares(q_tlt, prev_tlt_c, d_tlt, "TLT")
                g_cash = compute_dtb3_session_growth(_dtb3_val(cur_s), _calendar_gap_days(prev_s, cur_s))
                # Only positive cash earns T-bill yield; negative cash deficit stays logged without financing rate.
                if cash > 0.0:
                    cash *= 1.0 + g_cash

                spy_val = q_spy * cur_spy_c
                tlt_val = q_tlt * cur_tlt_c
                nav_s = spy_val + tlt_val + cash
                residual = abs((spy_val + tlt_val + cash) - nav_s)
                max_residual = max(max_residual, residual)
                if residual > 1e-12 * max(1.0, abs(nav_s)):
                    raise RuntimeError(f"Ledger invariant breach on {cur_s}: residual={residual:.3e}")

                if d_idx == cfg.hold_sessions - 1:
                    saved_freeze_state[cur_s] = (q_spy, q_tlt, cash)

                if d_idx == 1:
                    gross_ret = nav_s / n_post - 1.0
                    net_ret = nav_s / n_pre - 1.0
                    row_turn, row_cost, rebal_flag = turnover, cost, True
                else:
                    gross_ret = nav_s / prev_nav - 1.0
                    net_ret = gross_ret
                    row_turn, row_cost, rebal_flag = 0.0, 0.0, False

                daily_rows.append(
                    {
                        "session_date": cur_s,
                        "phase_k": resolved_phase,
                        "trade_num": trade_num,
                        "hold_day": d_idx,
                        "spy_shares": q_spy,
                        "tlt_shares": q_tlt,
                        "spy_value": spy_val,
                        "tlt_value": tlt_val,
                        "cash": cash,
                        "nav": nav_s,
                        "gross_return": gross_ret,
                        "net_return": net_ret,
                        "cash_growth": g_cash,
                        "turnover_dollars": row_turn,
                        "cost_dollars": row_cost,
                        "rebalance_occurred": rebal_flag,
                        "funding_breach": bool(cash < 0.0),
                        "funding_deficit_dollars": float(max(0.0, -cash)),
                        "accounting_residual": residual,
                    }
                )
                prev_s = cur_s
                prev_spy_c, prev_tlt_c = cur_spy_c, cur_tlt_c
                prev_nav = nav_s

        else:
            # next_open_execution_with_exact_open_to_close_segment
            if entry_d in seen_ledger_dates:
                raise RuntimeError(f"Duplicate ledger session date (zero-time return forbidden): {entry_d}")
            seen_ledger_dates.add(entry_d)

            spy_o, tlt_o = _px_open(entry_d)
            spy_e, tlt_e = _px_close(entry_d)
            g_cash_entry = 0.0
            if t_idx > 0 and prev_session_for_open is not None:
                prev_spy_c, prev_tlt_c = _px_close(prev_session_for_open)
                d_spy_e, d_tlt_e = _dist(entry_d)
                q_spy = _reinvest_shares(q_spy, prev_spy_c, d_spy_e, "SPY")
                q_tlt = _reinvest_shares(q_tlt, prev_tlt_c, d_tlt_e, "TLT")
                g_cash_entry = compute_dtb3_session_growth(
                    _dtb3_val(entry_d), _calendar_gap_days(prev_session_for_open, entry_d)
                )
                cash *= 1.0 + g_cash_entry

            x0_spy_open = q_spy * spy_o
            x0_tlt_open = q_tlt * tlt_o
            n_pre_open = x0_spy_open + x0_tlt_open + cash
            rebal = solve_post_cost_nav_rebalance(
                N_pre=n_pre_open,
                x0_spy=x0_spy_open,
                x0_tlt=x0_tlt_open,
                cash0=cash,
                a_t=a_t,
                w_spy=w_spy,
                w_tlt=w_tlt,
                c=c,
            )
            q_spy = rebal["post_spy_dollars"] / spy_o
            q_tlt = rebal["post_tlt_dollars"] / tlt_o
            cash = rebal["post_cash"]
            n_post_open = rebal["N_post"]
            turnover = rebal["total_turnover_dollars"]
            cost = rebal["total_cost_dollars"]

            # Exact open-to-close segment on rebalance session entry_d.
            spy_val_c = q_spy * spy_e
            tlt_val_c = q_tlt * tlt_e
            nav_entry_close = spy_val_c + tlt_val_c + cash
            residual_e = abs((spy_val_c + tlt_val_c + cash) - nav_entry_close)
            max_residual = max(max_residual, residual_e)
            if residual_e > 1e-12 * max(1.0, abs(nav_entry_close)):
                raise RuntimeError(f"Ledger invariant breach on {entry_d}: residual={residual_e:.3e}")

            otc_ret = nav_entry_close / n_post_open - 1.0
            entry_gross_ret = (n_pre_open / prev_close_nav) * (nav_entry_close / n_post_open) - 1.0
            entry_net_ret = nav_entry_close / prev_close_nav - 1.0

            trade_rows.append(
                {
                    "phase_k": resolved_phase,
                    "trade_num": trade_num,
                    "freeze_date": freeze_d,
                    "entry_moc_date": entry_d,
                    "exit_maturity_date": exit_d,
                    "a_t": a_t,
                    "execution_mode": mode,
                    "cost_bps": bps,
                    "N_pre": n_pre_open,
                    "N_post": n_post_open,
                    "turnover_dollars": turnover,
                    "cost_dollars": cost,
                    "funding_breach": rebal["funding_breach"],
                    "funding_deficit_dollars": rebal["funding_deficit_dollars"],
                    "open_to_close_return": otc_ret,
                }
            )
            daily_rows.append(
                {
                    "session_date": entry_d,
                    "phase_k": resolved_phase,
                    "trade_num": trade_num,
                    "hold_day": 1,
                    "spy_shares": q_spy,
                    "tlt_shares": q_tlt,
                    "spy_value": spy_val_c,
                    "tlt_value": tlt_val_c,
                    "cash": cash,
                    "nav": nav_entry_close,
                    "gross_return": entry_gross_ret,
                    "net_return": entry_net_ret,
                    "cash_growth": g_cash_entry,
                    "turnover_dollars": turnover,
                    "cost_dollars": cost,
                    "rebalance_occurred": True,
                    "funding_breach": rebal["funding_breach"],
                    "funding_deficit_dollars": rebal["funding_deficit_dollars"],
                    "accounting_residual": residual_e,
                }
            )

            prev_s = entry_d
            prev_spy_c, prev_tlt_c = spy_e, tlt_e
            prev_close_nav = nav_entry_close
            # Remaining 4 close-to-close sessions before the next trade's open rebalance on ret_dates[-1].
            # On the final trade there is no subsequent open rebalance, so book ret_dates[-1] close-to-close.
            tail_dates = ret_dates if t_idx == len(trades) - 1 else ret_dates[:-1]
            for d_idx, cur_s in enumerate(tail_dates, start=2):
                if cur_s in seen_ledger_dates:
                    raise RuntimeError(f"Duplicate ledger session date (zero-time return forbidden): {cur_s}")
                seen_ledger_dates.add(cur_s)

                cur_spy_c, cur_tlt_c = _px_close(cur_s)
                d_spy, d_tlt = _dist(cur_s)
                q_spy = _reinvest_shares(q_spy, prev_spy_c, d_spy, "SPY")
                q_tlt = _reinvest_shares(q_tlt, prev_tlt_c, d_tlt, "TLT")
                g_cash = compute_dtb3_session_growth(_dtb3_val(cur_s), _calendar_gap_days(prev_s, cur_s))
                cash *= 1.0 + g_cash

                spy_val = q_spy * cur_spy_c
                tlt_val = q_tlt * cur_tlt_c
                nav_s = spy_val + tlt_val + cash
                residual = abs((spy_val + tlt_val + cash) - nav_s)
                max_residual = max(max_residual, residual)
                if residual > 1e-12 * max(1.0, abs(nav_s)):
                    raise RuntimeError(f"Ledger invariant breach on {cur_s}: residual={residual:.3e}")

                ret_s = nav_s / prev_close_nav - 1.0
                daily_rows.append(
                    {
                        "session_date": cur_s,
                        "phase_k": resolved_phase,
                        "trade_num": trade_num,
                        "hold_day": d_idx,
                        "spy_shares": q_spy,
                        "tlt_shares": q_tlt,
                        "spy_value": spy_val,
                        "tlt_value": tlt_val,
                        "cash": cash,
                        "nav": nav_s,
                        "gross_return": ret_s,
                        "net_return": ret_s,
                        "cash_growth": g_cash,
                        "turnover_dollars": 0.0,
                        "cost_dollars": 0.0,
                        "rebalance_occurred": False,
                        "funding_breach": False,
                        "funding_deficit_dollars": 0.0,
                        "accounting_residual": residual,
                    }
                )
                prev_s = cur_s
                prev_spy_c, prev_tlt_c = cur_spy_c, cur_tlt_c
                prev_close_nav = nav_s
            prev_session_for_open = prev_s

    daily_df = pd.DataFrame(daily_rows)
    trade_df = pd.DataFrame(trade_rows)
    return {
        "daily_ledger": daily_df,
        "trade_log": trade_df,
        "summary": {
            "phase_k": resolved_phase,
            "execution_mode": mode,
            "cost_bps": bps,
            "initial_nav": nav0,
            "final_nav": float(daily_df["nav"].iloc[-1]),
            "total_turnover_dollars": float(trade_df["turnover_dollars"].sum()),
            "total_cost_dollars": float(trade_df["cost_dollars"].sum()),
            "funding_breach_count": int(trade_df["funding_breach"].sum()),
            "max_funding_deficit_dollars": float(trade_df["funding_deficit_dollars"].max()),
            "max_accounting_residual": float(max_residual),
            "n_trades": len(trade_df),
            "n_daily_rows": len(daily_df),
        },
    }
