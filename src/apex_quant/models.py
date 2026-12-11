"""Walk-forward variance models, QLIKE loss/sizing, and purged/embargoed inner CV.

Implements all 4 protocol-locked variance forecasters strictly from ``protocol.lock.json``:
  1. ``QLIKE_Tuned_EWMA`` (primary benchmark, annual refit + audit table)
  2. ``Fixed_EWMA_094`` (secondary reference, fixed lambda = 0.94)
  3. ``Direct_HAR_RV`` (econometric challenger, non-negative linear HAR-RV)
  4. ``Gamma_Boosted_Tree`` (primary ML challenger, locked to sklearn HistGradientBoostingRegressor(loss="gamma"))

All training, inner CV, early stopping, and annual refits strictly enforce label maturity
(``exit_maturity_date <= current_freeze_date``) and exclude label/meta columns from model inputs.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingRegressor

from .calendar_utils import xnys_sessions
from .features import FEATURE_COLUMNS, LABEL_AND_META_COLUMNS
from .protocol_loader import ProtocolLock, load_protocol_lock
from .schemas import (
    IssuedForecastRecord,
    compute_feature_row_hash,
    compute_model_config_hash,
    issued_forecasts_to_dataframe,
    validate_issued_forecast_record,
)

TRADING_DAYS_PER_YEAR = 252.0
FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {"entry_moc_date", "exit_maturity_date", "y_t", "label_is_mature"} | set(LABEL_AND_META_COLUMNS)
)
HAR_FEATURE_COLUMNS: tuple[str, ...] = ("sleeve_rv_1d", "sleeve_rv_5d", "sleeve_rv_21d")
DEFAULT_HAR_ALPHA_GRID: tuple[float, ...] = (0.0, 1e-6, 1e-4, 1e-2)
DEFAULT_GAMMA_PARAM_GRID: dict[str, tuple[Any, ...]] = {
    "max_depth": (2, 3),
    "min_samples_leaf": (20, 40),
    "l2_regularization": (1.0, 10.0),
    "learning_rate": (0.03, 0.05),
}
DEFAULT_GAMMA_ITER_GRID: tuple[int, ...] = (20, 40, 60, 80, 100, 125, 150)
DEFAULT_RANDOM_STATE = 42
_TIE_TOL = 1e-12


@dataclass(frozen=True)
class ModelingConfig:
    """Protocol-locked modeling, loss, and sizing parameters from ``protocol.lock.json``."""

    epsilon_variance: float
    primary_vol_target: float
    sensitivity_vol_target: float
    leverage_cap: float
    hold_sessions: int
    sleeve_weight_spy: float
    sleeve_weight_tlt: float
    lambda_grid: tuple[float, ...]
    min_mature_labels: int
    fallback_and_tie_break_lambda: float
    fixed_ewma_lambda: float
    primary_benchmark_name: str
    secondary_reference_name: str
    econometric_challenger_name: str
    primary_ml_challenger_name: str
    ml_locked_library: str
    ml_loss: str
    all_phases: tuple[int, ...]
    warmup_end: str


def load_modeling_config(lock: ProtocolLock | None = None) -> ModelingConfig:
    """Load all modeling parameters strictly via ``load_protocol_lock()``."""
    resolved = lock if lock is not None else load_protocol_lock()
    weights = resolved.get("clock_and_label.sleeve_reset_weights")
    return ModelingConfig(
        epsilon_variance=float(resolved.get("loss_and_metrics.epsilon_variance")),
        primary_vol_target=float(resolved.get("loss_and_metrics.primary_vol_target")),
        sensitivity_vol_target=float(resolved.get("loss_and_metrics.sensitivity_vol_target")),
        leverage_cap=float(resolved.get("loss_and_metrics.leverage_cap")),
        hold_sessions=int(resolved.get("clock_and_label.hold_sessions")),
        sleeve_weight_spy=float(weights["SPY"]),
        sleeve_weight_tlt=float(weights["TLT"]),
        lambda_grid=tuple(float(x) for x in resolved.get("models.primary_benchmark.lambda_grid")),
        min_mature_labels=int(resolved.get("models.primary_benchmark.min_mature_labels")),
        fallback_and_tie_break_lambda=float(resolved.get("models.primary_benchmark.fallback_and_tie_break_lambda")),
        fixed_ewma_lambda=float(resolved.get("models.secondary_reference.lambda")),
        primary_benchmark_name=str(resolved.get("models.primary_benchmark.name")),
        secondary_reference_name=str(resolved.get("models.secondary_reference.name")),
        econometric_challenger_name=str(resolved.get("models.econometric_challenger.name")),
        primary_ml_challenger_name=str(resolved.get("models.primary_ml_challenger.name")),
        ml_locked_library=str(resolved.get("models.primary_ml_challenger.locked_library")),
        ml_loss=str(resolved.get("models.primary_ml_challenger.loss")),
        all_phases=tuple(int(k) for k in resolved.get("calendar.all_phases")),
        warmup_end=str(resolved.get("calendar.warmup_end")),
    )


# ------------------------------------------- QLIKE loss, audit, & point sizing

def _as_1d_finite_pair(y_true: Any, h_pred: Any) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true, dtype=float)
    h = np.asarray(h_pred, dtype=float)
    if y.ndim != 1 or h.ndim != 1 or y.shape != h.shape:
        raise ValueError(f"y_true {y.shape} and h_pred {h.shape} must be 1D arrays of equal length")
    if y.size == 0:
        raise ValueError("y_true and h_pred must be non-empty")
    if not np.all(np.isfinite(y)):
        raise ValueError("y_true contains NaN or non-finite values")
    if not np.all(np.isfinite(h)):
        raise ValueError("h_pred contains NaN or non-finite values")
    return y, h


def audit_qlike_inputs(
    y_true: Any,
    h_pred: Any,
    eps: float | None = None,
    *,
    lock: ProtocolLock | None = None,
) -> dict[str, int]:
    """Return explicit audit counts of ``h < eps``, ``y == 0``, and ``y < 0``."""
    resolved_eps = load_modeling_config(lock).epsilon_variance if eps is None else float(eps)
    if not math.isfinite(resolved_eps) or resolved_eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {resolved_eps!r}")
    y, h = _as_1d_finite_pair(y_true, h_pred)
    return {
        "n": int(y.size),
        "h_below_eps_count": int(np.sum(h < resolved_eps)),
        "y_zero_count": int(np.sum(y == 0.0)),
        "y_negative_count": int(np.sum(y < 0.0)),
    }


def compute_qlike_per_obs(
    y_true: Any,
    h_pred: Any,
    eps: float | None = None,
    *,
    lock: ProtocolLock | None = None,
) -> np.ndarray:
    """Compute per-observation evaluation QLIKE: ``log(max(h, eps)) + y / max(h, eps)``.

    Hard-fails (``ValueError``) on any ``y < 0``. Preserves exact ``y == 0`` raw.
    """
    resolved_eps = load_modeling_config(lock).epsilon_variance if eps is None else float(eps)
    if not math.isfinite(resolved_eps) or resolved_eps <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {resolved_eps!r}")
    y, h = _as_1d_finite_pair(y_true, h_pred)
    neg_count = int(np.sum(y < 0.0))
    if neg_count > 0:
        raise ValueError(f"QLIKE hard-fail: found {neg_count} negative y_true value(s) (min={float(np.min(y)):.3e})")
    h_safe = np.maximum(h, resolved_eps)
    return np.log(h_safe) + (y / h_safe)


def compute_qlike(
    y_true: Any,
    h_pred: Any,
    eps: float | None = None,
    *,
    lock: ProtocolLock | None = None,
) -> float:
    """Compute mean evaluation QLIKE ``mean(log(max(h, eps)) + y / max(h, eps))``."""
    return float(np.mean(compute_qlike_per_obs(y_true, h_pred, eps=eps, lock=lock)))


def compute_point_allocation(
    h_t: float,
    vol_target: float | None = None,
    *,
    leverage_cap: float | None = None,
    hold_sessions: int | None = None,
    lock: ProtocolLock | None = None,
) -> tuple[float, bool]:
    """Compute point-forecast risky allocation ``a_t = min(cap, tau / sqrt((252/5) * h_t))``."""
    cfg = load_modeling_config(lock)
    tau = cfg.primary_vol_target if vol_target is None else float(vol_target)
    cap = cfg.leverage_cap if leverage_cap is None else float(leverage_cap)
    hold = cfg.hold_sessions if hold_sessions is None else int(hold_sessions)

    h = float(h_t)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"h_t must be finite and strictly positive, got {h_t!r}")
    if not math.isfinite(tau) or tau <= 0.0:
        raise ValueError(f"vol_target must be finite and strictly positive, got {tau!r}")
    if not math.isfinite(cap) or cap <= 0.0:
        raise ValueError(f"leverage_cap must be finite and strictly positive, got {cap!r}")
    if hold <= 0:
        raise ValueError(f"hold_sessions must be positive, got {hold!r}")

    ann_vol = math.sqrt((TRADING_DAYS_PER_YEAR / float(hold)) * h)
    a_t = min(cap, tau / ann_vol)
    cap_flag = bool(a_t >= cap - 1e-15)
    return float(a_t), cap_flag


# ------------------------------------------- strict feature extraction & frame normalization

def _normalize_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure a feature/label DataFrame has string ISO ``session_date`` index sorted ascending."""
    out = df.copy()
    if "session_date" in out.columns:
        out = out.set_index("session_date")
    elif "freeze_date" in out.columns and out.index.name not in {"session_date", "freeze_date"}:
        out = out.set_index("freeze_date")
    idx_str = [pd.Timestamp(str(x)).strftime("%Y-%m-%d") for x in out.index]
    out.index = pd.Index(idx_str, name="session_date")
    if not out.index.is_unique:
        raise ValueError("Feature DataFrame contains duplicate session dates")
    return out.sort_index()


def extract_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Extract strictly the 41 causal ``FEATURE_COLUMNS`` and assert zero label/meta leakage."""
    if not set(FEATURE_COLUMNS).isdisjoint(FORBIDDEN_FEATURE_COLUMNS):
        raise RuntimeError("FEATURE_COLUMNS overlaps forbidden label/meta columns")
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required FEATURE_COLUMNS: {missing}")
    X = df.loc[:, list(FEATURE_COLUMNS)].astype(float)
    assert set(X.columns) == set(FEATURE_COLUMNS)
    assert set(X.columns).isdisjoint({"entry_moc_date", "exit_maturity_date", "y_t", "label_is_mature"})
    arr = X.to_numpy(dtype=float)
    if np.any(~np.isfinite(arr)):
        raise ValueError("Extracted FEATURE_COLUMNS matrix contains NaN or non-finite values")
    return X


def _filter_mature_rows(df: pd.DataFrame, current_freeze_date: str) -> pd.DataFrame:
    """Return strictly mature rows with valid ``y_t >= 0`` and ``exit_maturity_date <= current_freeze_date``."""
    norm = _normalize_feature_frame(df)
    for col in ("entry_moc_date", "exit_maturity_date", "y_t"):
        if col not in norm.columns:
            raise ValueError(f"Training DataFrame missing required column {col!r}")
    valid_dates = norm["entry_moc_date"].notna() & norm["exit_maturity_date"].notna() & norm["y_t"].notna()
    if "label_is_mature" in norm.columns:
        valid_dates = valid_dates & norm["label_is_mature"].astype(bool)
    sub = norm.loc[valid_dates].copy()
    if sub.empty:
        return sub
    sub["entry_moc_date"] = sub["entry_moc_date"].astype(str)
    sub["exit_maturity_date"] = sub["exit_maturity_date"].astype(str)
    sub = sub.loc[(sub.index <= current_freeze_date) & (sub["exit_maturity_date"] <= current_freeze_date)].copy()
    y_vals = sub["y_t"].to_numpy(dtype=float)
    if np.any(~np.isfinite(y_vals)) or np.any(y_vals < 0.0):
        raise ValueError("Mature training labels contain NaN, non-finite, or negative y_t values")
    return sub


# ------------------------------------------- purged & embargoed chronological inner CV

@dataclass(frozen=True)
class PurgedEmbargoedFold:
    """One chronological inner-CV fold with verified zero label overlap and >=5-session embargo."""

    fold_id: int
    train_indices: np.ndarray
    val_indices: np.ndarray
    train_max_freeze_date: str
    train_max_exit_date: str
    val_min_freeze_date: str
    val_min_entry_date: str
    val_max_exit_date: str
    min_boundary_gap_sessions: int
    n_purged_or_embargoed: int


def _build_session_position_map(
    dates_needed: Sequence[str],
    session_calendar: Sequence[str] | None = None,
    *,
    lock: ProtocolLock | None = None,
) -> dict[str, int]:
    """Map ISO dates to integer session indices using XNYS (or caller-provided synthetic calendar)."""
    unique_dates = sorted(set(str(d) for d in dates_needed))
    if not unique_dates:
        return {}
    if session_calendar is not None:
        cal = sorted(set(str(d) for d in session_calendar))
        missing = [d for d in unique_dates if d not in set(cal)]
        if missing:
            raise ValueError(f"Dates missing from supplied session_calendar: {missing[:5]}")
        return {d: i for i, d in enumerate(cal)}

    # Prefer official XNYS calendar whenever all supplied dates are genuine XNYS sessions.
    xnys = [d.isoformat() for d in xnys_sessions(unique_dates[0], unique_dates[-1], lock=lock)]
    xnys_set = set(xnys)
    if all(d in xnys_set for d in unique_dates):
        return {d: i for i, d in enumerate(xnys)}
    # Synthetic non-XNYS fallback: ordered union of all observed dates.
    return {d: i for i, d in enumerate(unique_dates)}


def build_purged_embargoed_splits(
    freeze_dates: Sequence[str],
    entry_moc_dates: Sequence[str],
    exit_maturity_dates: Sequence[str],
    *,
    current_freeze_date: str,
    n_splits: int = 3,
    embargo_sessions: int = 5,
    min_train_size: int = 10,
    session_calendar: Sequence[str] | None = None,
    lock: ProtocolLock | None = None,
) -> list[PurgedEmbargoedFold]:
    """Build expanding chronological inner-CV splits with strict maturity, purge, and >=5-session embargo.

    Guarantees on every returned fold:
      (a) Every admitted training AND validation row satisfies ``exit_maturity_date <= current_freeze_date``.
      (b) Zero overlap between any training row's label window ``[entry_moc_date, exit_maturity_date]``
          and any validation row's label window.
      (c) Minimum ``embargo_sessions`` (``>= 5``) NYSE sessions between every training row's
          ``exit_maturity_date`` (and ``freeze_date``) and the validation block's earliest ``freeze_date``.
    """
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits}")
    if embargo_sessions < 5:
        raise ValueError(f"embargo_sessions must be >= 5 per protocol lock, got {embargo_sessions}")
    n_total = len(freeze_dates)
    if len(entry_moc_dates) != n_total or len(exit_maturity_dates) != n_total:
        raise ValueError("freeze_dates, entry_moc_dates, and exit_maturity_dates must have equal length")

    # (a) Strict label-maturity gate at current_freeze_date.
    eligible_pos: list[int] = []
    for i in range(n_total):
        f_d, e_d, x_d = freeze_dates[i], entry_moc_dates[i], exit_maturity_dates[i]
        if pd.isna(f_d) or pd.isna(e_d) or pd.isna(x_d):
            continue
        f_s, e_s, x_s = str(f_d), str(e_d), str(x_d)
        if f_s <= current_freeze_date and x_s <= current_freeze_date:
            eligible_pos.append(i)

    # Sort eligible rows strictly chronologically by freeze_date.
    eligible_pos.sort(key=lambda idx: str(freeze_dates[idx]))
    n_elig = len(eligible_pos)
    if n_elig < min_train_size + n_splits:
        raise ValueError(
            f"Insufficient mature observations ({n_elig}) for {n_splits} purged/embargoed folds "
            f"(min_train_size={min_train_size})"
        )

    all_dates = [str(freeze_dates[i]) for i in eligible_pos] + [str(entry_moc_dates[i]) for i in eligible_pos] + [
        str(exit_maturity_dates[i]) for i in eligible_pos
    ]
    pos_map = _build_session_position_map(all_dates, session_calendar=session_calendar, lock=lock)

    f_idx = np.array([pos_map[str(freeze_dates[i])] for i in eligible_pos], dtype=int)
    e_idx = np.array([pos_map[str(entry_moc_dates[i])] for i in eligible_pos], dtype=int)
    x_idx = np.array([pos_map[str(exit_maturity_dates[i])] for i in eligible_pos], dtype=int)
    elig_arr = np.array(eligible_pos, dtype=int)

    # Partition chronologically into (n_splits + 1) contiguous chunks; chunk 0 is initial train base.
    chunks = np.array_split(np.arange(n_elig, dtype=int), n_splits + 1)
    folds: list[PurgedEmbargoedFold] = []

    for m in range(1, n_splits + 1):
        val_local = chunks[m]
        if val_local.size == 0:
            continue
        val_start = int(val_local[0])
        cand_local = np.arange(0, val_start, dtype=int)

        val_min_f = int(np.min(f_idx[val_local]))
        val_min_e = int(np.min(e_idx[val_local]))
        val_max_x = int(np.max(x_idx[val_local]))

        # Purge any label-window overlap AND enforce >= embargo_sessions gap before validation boundary.
        no_overlap = (x_idx[cand_local] < val_min_e) | (e_idx[cand_local] > val_max_x)
        respects_embargo = (val_min_f - x_idx[cand_local] >= embargo_sessions) & (
            val_min_f - f_idx[cand_local] >= embargo_sessions
        )
        keep_mask = no_overlap & respects_embargo
        train_local = cand_local[keep_mask]
        if train_local.size < min_train_size:
            continue

        n_dropped = int(cand_local.size - train_local.size)
        min_gap = int(np.min(val_min_f - x_idx[train_local]))
        train_orig = elig_arr[train_local]
        val_orig = elig_arr[val_local]
        folds.append(
            PurgedEmbargoedFold(
                fold_id=len(folds),
                train_indices=train_orig,
                val_indices=val_orig,
                train_max_freeze_date=max(str(freeze_dates[i]) for i in train_orig),
                train_max_exit_date=max(str(exit_maturity_dates[i]) for i in train_orig),
                val_min_freeze_date=min(str(freeze_dates[i]) for i in val_orig),
                val_min_entry_date=min(str(entry_moc_dates[i]) for i in val_orig),
                val_max_exit_date=max(str(exit_maturity_dates[i]) for i in val_orig),
                min_boundary_gap_sessions=min_gap,
                n_purged_or_embargoed=n_dropped,
            )
        )

    if not folds:
        raise ValueError(
            f"Zero valid purged/embargoed folds could be formed from {n_elig} mature rows "
            f"(embargo={embargo_sessions}, min_train_size={min_train_size})"
        )
    return folds


# ------------------------------------------- EWMA models (Fixed 0.94 & Annual QLIKE-Tuned)

def compute_ewma_daily_variance(
    sq_returns: pd.Series | np.ndarray,
    lam: float,
    *,
    eps: float = 1e-10,
) -> np.ndarray:
    """Strictly causal daily EWMA recursion ``v_t = lam * v_{t-1} + (1 - lam) * r_t^2``."""
    if not (0.0 < lam < 1.0):
        raise ValueError(f"EWMA lambda must lie in (0, 1), got {lam!r}")
    r2 = np.asarray(sq_returns, dtype=float)
    if r2.ndim != 1 or r2.size == 0:
        raise ValueError("sq_returns must be a non-empty 1D array")
    if np.any(~np.isfinite(r2)) or np.any(r2 < 0.0):
        raise ValueError("sq_returns must be finite and non-negative")

    v = np.empty_like(r2, dtype=float)
    v[0] = max(float(r2[0]), eps)
    one_minus = 1.0 - lam
    for t in range(1, r2.size):
        v[t] = lam * v[t - 1] + one_minus * float(r2[t])
    return v


def _extract_sleeve_sq_returns(df: pd.DataFrame) -> pd.Series:
    """Extract strictly causal daily squared 60/40 reference sleeve returns ``r_t^2``."""
    norm = _normalize_feature_frame(df)
    if "sleeve_rv_1d" in norm.columns:
        s = norm["sleeve_rv_1d"].astype(float)
    elif "sleeve_ref_return_1d" in norm.columns:
        s = (norm["sleeve_ref_return_1d"].astype(float)) ** 2
    else:
        raise ValueError("Input frame must contain 'sleeve_rv_1d' or 'sleeve_ref_return_1d'")
    if s.isna().any() or not np.all(np.isfinite(s.to_numpy(dtype=float))) or (s < 0.0).any():
        raise ValueError("Daily squared sleeve returns contain NaN, non-finite, or negative values")
    return s


def first_xnys_session_of_year(year: int, *, lock: ProtocolLock | None = None) -> str:
    """Return the ISO date string of the first official XNYS session in calendar ``year``."""
    sessions = xnys_sessions(f"{year:04d}-01-01", f"{year:04d}-01-15", lock=lock)
    if not sessions:
        raise ValueError(f"Could not locate first XNYS session for year {year}")
    return sessions[0].isoformat()


def _ewma_grid_forecasts(
    sq_returns: pd.Series,
    lambdas: Sequence[float],
    hold_sessions: int,
    eps: float,
) -> dict[float, pd.Series]:
    out: dict[float, pd.Series] = {}
    for lam in lambdas:
        v = compute_ewma_daily_variance(sq_returns.to_numpy(dtype=float), lam, eps=eps)
        out[float(lam)] = pd.Series(float(hold_sessions) * v, index=sq_returns.index, dtype=float)
    return out


class FixedEWMAModel:
    """Secondary reference: daily EWMA with fixed ``lambda = 0.94`` issuing ``h_t = 5 * v_t``."""

    def __init__(self, *, lam: float | None = None, lock: ProtocolLock | None = None) -> None:
        self.cfg = load_modeling_config(lock)
        self.lam = self.cfg.fixed_ewma_lambda if lam is None else float(lam)
        self.model_name = self.cfg.secondary_reference_name
        self.config_hash = compute_model_config_hash(
            {"model_name": self.model_name, "lambda": self.lam, "hold_sessions": self.cfg.hold_sessions}
        )

    def forecast_series(self, feature_df: pd.DataFrame) -> pd.Series:
        r2 = _extract_sleeve_sq_returns(feature_df)
        v = compute_ewma_daily_variance(r2.to_numpy(dtype=float), self.lam, eps=self.cfg.epsilon_variance)
        return pd.Series(float(self.cfg.hold_sessions) * v, index=r2.index, name=self.model_name)


class QLIKETunedEWMAModel:
    """Primary benchmark: expanding-window annual QLIKE-tuned EWMA with full selection audit."""

    def __init__(self, *, lock: ProtocolLock | None = None) -> None:
        self.lock = lock
        self.cfg = load_modeling_config(lock)
        self.model_name = self.cfg.primary_benchmark_name

    def select_lambda_for_year(
        self,
        feature_df: pd.DataFrame,
        year: int,
        *,
        precomputed_grid: Mapping[float, pd.Series] | None = None,
        first_session_of_year: str | None = None,
    ) -> dict[str, Any]:
        """Select optimal ``lambda`` for calendar ``year`` using ONLY mature labels strictly before ``year``."""
        norm = _normalize_feature_frame(feature_df)
        cutoff_session = (
            first_xnys_session_of_year(year, lock=self.lock)
            if first_session_of_year is None
            else str(first_session_of_year)
        )
        grid = (
            precomputed_grid
            if precomputed_grid is not None
            else _ewma_grid_forecasts(
                _extract_sleeve_sq_returns(norm),
                self.cfg.lambda_grid,
                self.cfg.hold_sessions,
                self.cfg.epsilon_variance,
            )
        )

        # Admit ONLY mature historical origins strictly before first_xnys_session(year).
        has_label = norm["y_t"].notna() & norm["exit_maturity_date"].notna()
        if "label_is_mature" in norm.columns:
            has_label = has_label & norm["label_is_mature"].astype(bool)
        mature = norm.loc[has_label].copy()
        if not mature.empty:
            mature["exit_maturity_date"] = mature["exit_maturity_date"].astype(str)
            mature = mature.loc[(mature.index < cutoff_session) & (mature["exit_maturity_date"] < cutoff_session)]

        n_mature = int(len(mature))
        losses: dict[float, float] = {}
        if n_mature > 0:
            y_vec = mature["y_t"].to_numpy(dtype=float)
            for lam in self.cfg.lambda_grid:
                h_vec = grid[lam].loc[mature.index].to_numpy(dtype=float)
                losses[lam] = compute_qlike(y_vec, h_vec, eps=self.cfg.epsilon_variance, lock=self.lock)
            label_cutoff: str | None = str(mature["exit_maturity_date"].max())
            train_cutoff: str | None = str(mature.index.max())
        else:
            for lam in self.cfg.lambda_grid:
                losses[lam] = math.nan
            label_cutoff = None
            train_cutoff = None

        fallback_lam = self.cfg.fallback_and_tie_break_lambda
        if n_mature < self.cfg.min_mature_labels:
            selected_lam = fallback_lam
            fallback_used = True
            tie_break_used = False
        else:
            min_loss = min(losses.values())
            tied = [lam for lam, val in losses.items() if abs(val - min_loss) <= _TIE_TOL]
            if len(tied) > 1:
                tie_break_used = True
                if any(abs(lam - fallback_lam) <= 1e-12 for lam in tied):
                    selected_lam = fallback_lam
                else:
                    selected_lam = min(tied, key=lambda lam: (abs(lam - fallback_lam), lam))
            else:
                tie_break_used = False
                selected_lam = tied[0]
            fallback_used = False

        row: dict[str, Any] = {
            "year": int(year),
            "first_session_of_year": cutoff_session,
            "selected_lambda": float(selected_lam),
            "n_mature_labels": n_mature,
            "train_cutoff": train_cutoff,
            "label_cutoff": label_cutoff,
            "fallback_used": bool(fallback_used),
            "tie_break_used": bool(tie_break_used),
        }
        for lam in self.cfg.lambda_grid:
            row[f"qlike_{int(round(lam * 100)):03d}"] = losses[lam]
        return row

    def forecast_with_audit(
        self,
        feature_df: pd.DataFrame,
        target_freeze_dates: Sequence[str] | None = None,
    ) -> tuple[pd.Series, pd.DataFrame]:
        """Return causal walk-forward forecasts and the complete annual selection audit table."""
        norm = _normalize_feature_frame(feature_df)
        r2 = _extract_sleeve_sq_returns(norm)
        grid = _ewma_grid_forecasts(r2, self.cfg.lambda_grid, self.cfg.hold_sessions, self.cfg.epsilon_variance)

        eval_dates = list(norm.index) if target_freeze_dates is None else [str(d) for d in target_freeze_dates]
        years = sorted({int(d[:4]) for d in eval_dates})

        audit_rows: list[dict[str, Any]] = []
        selected_by_year: dict[int, float] = {}
        for y in years:
            rec = self.select_lambda_for_year(norm, y, precomputed_grid=grid)
            audit_rows.append(rec)
            selected_by_year[y] = rec["selected_lambda"]

        audit_df = pd.DataFrame(audit_rows)
        forecasts = pd.Series(
            [float(grid[selected_by_year[int(d[:4])]].loc[d]) for d in eval_dates],
            index=pd.Index(eval_dates, name="session_date"),
            name=self.model_name,
            dtype=float,
        )
        return forecasts, audit_df


# ------------------------------------------- Direct HAR-RV (non-negative, purged CV)

def _fit_nnls_har(X_har: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    """Solve non-negative least squares with intercept >= 0 and L2 penalty ``alpha`` on slopes."""
    n = X_har.shape[0]
    A = np.column_stack([np.ones(n, dtype=float), X_har])
    b = y.astype(float)
    if alpha > 0.0:
        reg = np.zeros((X_har.shape[1], X_har.shape[1] + 1), dtype=float)
        scale = math.sqrt(alpha * float(n))
        for j in range(X_har.shape[1]):
            reg[j, j + 1] = scale
        A = np.vstack([A, reg])
        b = np.concatenate([b, np.zeros(X_har.shape[1], dtype=float)])
    coef, _ = nnls(A, b)
    return coef


class DirectHARRVModel:
    """Econometric challenger: non-negative linear HAR-RV on (1d, 5d, 21d) sleeve variance proxies."""

    def __init__(
        self,
        *,
        alpha_grid: Sequence[float] = DEFAULT_HAR_ALPHA_GRID,
        n_splits: int = 3,
        embargo_sessions: int = 5,
        lock: ProtocolLock | None = None,
    ) -> None:
        self.lock = lock
        self.cfg = load_modeling_config(lock)
        self.model_name = self.cfg.econometric_challenger_name
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.n_splits = int(n_splits)
        self.embargo_sessions = int(embargo_sessions)

        self.selected_alpha_: float | None = None
        self.coef_: np.ndarray | None = None
        self.train_cutoff_: str | None = None
        self.label_cutoff_: str | None = None
        self.cv_scores_: dict[float, float] = {}
        self.floor_activation_count_: int = 0

    def _extract_har_matrix(self, df: pd.DataFrame) -> np.ndarray:
        X_full = extract_model_features(df)
        return X_full.loc[:, list(HAR_FEATURE_COLUMNS)].to_numpy(dtype=float)

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        current_freeze_date: str,
        fixed_alpha: float | None = None,
        session_calendar: Sequence[str] | None = None,
    ) -> "DirectHARRVModel":
        mature = _filter_mature_rows(train_df, current_freeze_date)
        if len(mature) < 5:
            raise ValueError(f"Direct_HAR_RV requires >= 5 mature rows, got {len(mature)}")
        X = self._extract_har_matrix(mature)
        y = mature["y_t"].to_numpy(dtype=float)
        eps = self.cfg.epsilon_variance

        if fixed_alpha is not None:
            best_alpha = float(fixed_alpha)
            self.cv_scores_ = {}
        else:
            folds = build_purged_embargoed_splits(
                mature.index.tolist(),
                mature["entry_moc_date"].tolist(),
                mature["exit_maturity_date"].tolist(),
                current_freeze_date=current_freeze_date,
                n_splits=self.n_splits,
                embargo_sessions=self.embargo_sessions,
                session_calendar=session_calendar,
                lock=self.lock,
            )
            cv_scores: dict[float, float] = {}
            for alpha in self.alpha_grid:
                fold_losses: list[float] = []
                for fold in folds:
                    coef_f = _fit_nnls_har(X[fold.train_indices], y[fold.train_indices], alpha)
                    A_val = np.column_stack([np.ones(fold.val_indices.size), X[fold.val_indices]])
                    preds = np.maximum(A_val @ coef_f, eps)
                    fold_losses.append(compute_qlike(y[fold.val_indices], preds, eps=eps, lock=self.lock))
                cv_scores[alpha] = float(np.mean(fold_losses))
            self.cv_scores_ = cv_scores
            best_alpha = min(self.alpha_grid, key=lambda a: (cv_scores[a], a))

        self.selected_alpha_ = best_alpha
        self.coef_ = _fit_nnls_har(X, y, best_alpha)
        self.train_cutoff_ = str(mature.index.max())
        self.label_cutoff_ = str(mature["exit_maturity_date"].max())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("DirectHARRVModel must be fitted before predict()")
        X = self._extract_har_matrix(df)
        raw = np.column_stack([np.ones(X.shape[0]), X]) @ self.coef_
        eps = self.cfg.epsilon_variance
        floored = int(np.sum(raw < eps))
        self.floor_activation_count_ += floored
        return np.maximum(raw, eps)

    def config_hash(self) -> str:
        return compute_model_config_hash(
            {
                "model_name": self.model_name,
                "features": list(HAR_FEATURE_COLUMNS),
                "non_negative": True,
                "selected_alpha": self.selected_alpha_,
                "n_splits": self.n_splits,
                "embargo_sessions": self.embargo_sessions,
            }
        )


# ------------------------------------------- Gamma-Loss Boosted Tree (locked sklearn HGBR)

class GammaBoostedTreeModel:
    """Primary ML challenger strictly locked to ``sklearn.ensemble.HistGradientBoostingRegressor(loss='gamma')``."""

    def __init__(
        self,
        *,
        param_grid: Mapping[str, Sequence[Any]] | None = None,
        iter_grid: Sequence[int] = DEFAULT_GAMMA_ITER_GRID,
        n_splits: int = 3,
        embargo_sessions: int = 5,
        random_state: int = DEFAULT_RANDOM_STATE,
        lock: ProtocolLock | None = None,
    ) -> None:
        self.lock = lock
        self.cfg = load_modeling_config(lock)
        if self.cfg.ml_locked_library != "sklearn.ensemble.HistGradientBoostingRegressor":
            raise ValueError(f"Unexpected locked ML library: {self.cfg.ml_locked_library!r}")
        if self.cfg.ml_loss != "gamma":
            raise ValueError(f"Unexpected locked ML loss: {self.cfg.ml_loss!r}")

        self.model_name = self.cfg.primary_ml_challenger_name
        src_grid = DEFAULT_GAMMA_PARAM_GRID if param_grid is None else param_grid
        self.param_grid: dict[str, tuple[Any, ...]] = {
            "max_depth": tuple(src_grid["max_depth"]),
            "min_samples_leaf": tuple(src_grid["min_samples_leaf"]),
            "l2_regularization": tuple(float(x) for x in src_grid["l2_regularization"]),
            "learning_rate": tuple(float(x) for x in src_grid["learning_rate"]),
        }
        self.iter_grid = tuple(sorted(int(m) for m in iter_grid))
        if not self.iter_grid or self.iter_grid[0] <= 0:
            raise ValueError(f"iter_grid must contain positive integers, got {iter_grid!r}")
        self.n_splits = int(n_splits)
        self.embargo_sessions = int(embargo_sessions)
        self.random_state = int(random_state)

        self.estimator_: HistGradientBoostingRegressor | None = None
        self.selected_params_: dict[str, Any] | None = None
        self.train_cutoff_: str | None = None
        self.label_cutoff_: str | None = None
        self.y_zero_clamp_count_: int = 0
        self.y_exact_zero_count_: int = 0
        self.cv_best_qlike_: float | None = None
        self.last_folds_: list[PurgedEmbargoedFold] = []

    def _make_estimator(self, params: Mapping[str, Any], max_iter: int) -> HistGradientBoostingRegressor:
        # Strictly early_stopping=False so sklearn never creates a random validation split.
        return HistGradientBoostingRegressor(
            loss="gamma",
            max_iter=int(max_iter),
            max_depth=int(params["max_depth"]),
            min_samples_leaf=int(params["min_samples_leaf"]),
            l2_regularization=float(params["l2_regularization"]),
            learning_rate=float(params["learning_rate"]),
            early_stopping=False,
            random_state=self.random_state,
        )

    def _clamp_gamma_targets(self, y: np.ndarray) -> tuple[np.ndarray, int, int]:
        if np.any(y < 0.0):
            raise ValueError("Gamma_Boosted_Tree hard-fail: negative y_t encountered")
        eps = self.cfg.epsilon_variance
        clamped_count = int(np.sum(y < eps))
        exact_zero_count = int(np.sum(y == 0.0))
        return np.maximum(y, eps), clamped_count, exact_zero_count

    def _param_candidates(self) -> list[dict[str, Any]]:
        keys = ("max_depth", "min_samples_leaf", "l2_regularization", "learning_rate")
        return [
            dict(zip(keys, vals))
            for vals in itertools.product(*(self.param_grid[k] for k in keys))
        ]

    def fit(
        self,
        train_df: pd.DataFrame,
        *,
        current_freeze_date: str,
        fixed_params: Mapping[str, Any] | None = None,
        session_calendar: Sequence[str] | None = None,
    ) -> "GammaBoostedTreeModel":
        mature = _filter_mature_rows(train_df, current_freeze_date)
        if len(mature) < 15:
            raise ValueError(f"Gamma_Boosted_Tree requires >= 15 mature rows, got {len(mature)}")
        X = extract_model_features(mature).to_numpy(dtype=float)
        y_raw = mature["y_t"].to_numpy(dtype=float)
        y_gamma, clamp_count, exact_zero_count = self._clamp_gamma_targets(y_raw)
        eps = self.cfg.epsilon_variance

        if fixed_params is not None:
            best_params = dict(fixed_params)
            best_max_iter = int(best_params["max_iter"])
            self.last_folds_ = []
            self.cv_best_qlike_ = None
        else:
            folds = build_purged_embargoed_splits(
                mature.index.tolist(),
                mature["entry_moc_date"].tolist(),
                mature["exit_maturity_date"].tolist(),
                current_freeze_date=current_freeze_date,
                n_splits=self.n_splits,
                embargo_sessions=self.embargo_sessions,
                session_calendar=session_calendar,
                lock=self.lock,
            )
            self.last_folds_ = folds
            max_budget = max(self.iter_grid)
            checkpoints = set(self.iter_grid)

            best_loss = math.inf
            best_params = {}
            best_max_iter = self.iter_grid[0]

            for cand in self._param_candidates():
                losses_by_iter: dict[int, list[float]] = {m: [] for m in self.iter_grid}
                for fold in folds:
                    est = self._make_estimator(cand, max_iter=max_budget)
                    est.fit(X[fold.train_indices], y_gamma[fold.train_indices])
                    X_val = X[fold.val_indices]
                    # Evaluation QLIKE strictly preserves raw y_val (including exact y_val == 0).
                    y_val = y_raw[fold.val_indices]
                    last_pred: np.ndarray | None = None
                    for step, pred in enumerate(est.staged_predict(X_val), start=1):
                        last_pred = pred
                        if step in checkpoints:
                            losses_by_iter[step].append(compute_qlike(y_val, pred, eps=eps, lock=self.lock))
                    # If estimator converged before max_budget, score remaining checkpoints with final stage.
                    if last_pred is not None:
                        final_qlike = compute_qlike(y_val, last_pred, eps=eps, lock=self.lock)
                        for m in self.iter_grid:
                            if len(losses_by_iter[m]) < len(losses_by_iter[self.iter_grid[0]]):
                                losses_by_iter[m].append(final_qlike)

                for m in self.iter_grid:
                    mean_loss = float(np.mean(losses_by_iter[m]))
                    if mean_loss < best_loss - 1e-15:
                        best_loss = mean_loss
                        best_params = dict(cand)
                        best_max_iter = m

            best_params["max_iter"] = int(best_max_iter)
            self.cv_best_qlike_ = best_loss

        final_est = self._make_estimator(best_params, max_iter=best_max_iter)
        final_est.fit(X, y_gamma)
        assert isinstance(final_est, HistGradientBoostingRegressor)
        assert final_est.loss == "gamma"
        assert final_est.early_stopping is False

        self.estimator_ = final_est
        self.selected_params_ = dict(best_params)
        self.train_cutoff_ = str(mature.index.max())
        self.label_cutoff_ = str(mature["exit_maturity_date"].max())
        self.y_zero_clamp_count_ = clamp_count
        self.y_exact_zero_count_ = exact_zero_count
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.estimator_ is None:
            raise RuntimeError("GammaBoostedTreeModel must be fitted before predict()")
        X = extract_model_features(df).to_numpy(dtype=float)
        preds = np.asarray(self.estimator_.predict(X), dtype=float)
        if np.any(~np.isfinite(preds)) or np.any(preds <= 0.0):
            raise RuntimeError("GammaBoostedTreeModel produced non-finite or non-positive variance forecast")
        return preds

    def config_hash(self) -> str:
        return compute_model_config_hash(
            {
                "model_name": self.model_name,
                "library": self.cfg.ml_locked_library,
                "loss": self.cfg.ml_loss,
                "features": list(FEATURE_COLUMNS),
                "random_state": self.random_state,
                "early_stopping": False,
                "n_splits": self.n_splits,
                "embargo_sessions": self.embargo_sessions,
                "selected_params": self.selected_params_,
            }
        )


# ------------------------------------------- unified walk-forward runner

ALL_MODEL_NAMES: tuple[str, ...] = (
    "QLIKE_Tuned_EWMA",
    "Fixed_EWMA_094",
    "Direct_HAR_RV",
    "Gamma_Boosted_Tree",
)


def run_walk_forward_models(
    feature_df: pd.DataFrame,
    schedule_df: pd.DataFrame,
    *,
    models: Sequence[str] = ALL_MODEL_NAMES,
    vol_target: float | None = None,
    gamma_param_grid: Mapping[str, Sequence[Any]] | None = None,
    gamma_iter_grid: Sequence[int] = DEFAULT_GAMMA_ITER_GRID,
    session_calendar: Sequence[str] | None = None,
    lock: ProtocolLock | None = None,
) -> dict[str, Any]:
    """Run requested walk-forward variance models over ``schedule_df`` and emit validated forecast tables.

    Strictly enforces ``exit_maturity_date <= freeze_date`` at every annual refit, inner CV split,
    and per-trade model update. Hyperparameters for HAR-RV and Gamma Boosted Tree are tuned once per
    calendar year via purged/embargoed chronological inner CV and refitted on all mature labels
    available at each trade's ``freeze_date``.
    """
    cfg = load_modeling_config(lock)
    tau = cfg.primary_vol_target if vol_target is None else float(vol_target)
    requested = tuple(str(m) for m in models)
    unknown = set(requested) - set(ALL_MODEL_NAMES)
    if unknown:
        raise ValueError(f"Unsupported model name(s): {sorted(unknown)}")

    norm = _normalize_feature_frame(feature_df)
    X_all = extract_model_features(norm)
    first_session = str(norm.index[0])

    sched = schedule_df.copy().reset_index(drop=True)
    for col in ("freeze_date", "entry_moc_date", "exit_maturity_date"):
        if col not in sched.columns:
            raise ValueError(f"schedule_df missing required column {col!r}")
    if "phase_k" not in sched.columns:
        sched["phase_k"] = 0
    invalid_phases = set(int(p) for p in sched["phase_k"].unique()) - set(cfg.all_phases)
    if invalid_phases:
        raise ValueError(f"Unsupported phase_k value(s) in schedule_df: {sorted(invalid_phases)}")
    sched = sched.sort_values(["phase_k", "freeze_date"]).reset_index(drop=True)

    # Precompute causal feature row hashes for every scheduled freeze_date.
    feat_hashes: dict[str, str] = {}
    for fd in sched["freeze_date"].astype(str).unique():
        if fd not in X_all.index:
            raise KeyError(f"Scheduled freeze_date {fd!r} not found in feature_df")
        feat_hashes[fd] = compute_feature_row_hash(X_all.loc[fd].to_numpy(dtype=float), FEATURE_COLUMNS)

    # Precompute mature label cutoff available at any freeze_date (for fixed EWMA metadata).
    has_label = norm["y_t"].notna() & norm["exit_maturity_date"].notna()
    if "label_is_mature" in norm.columns:
        has_label = has_label & norm["label_is_mature"].astype(bool)
    mature_all = norm.loc[has_label, ["exit_maturity_date"]].copy()
    mature_all["exit_maturity_date"] = mature_all["exit_maturity_date"].astype(str)

    def _latest_mature_exit(fd: str) -> str:
        elig = mature_all.loc[(mature_all.index <= fd) & (mature_all["exit_maturity_date"] <= fd)]
        return str(elig["exit_maturity_date"].max()) if not elig.empty else first_session

    forecasts_by_model: dict[str, pd.DataFrame] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    ewma_audit_df: pd.DataFrame | None = None

    if cfg.secondary_reference_name in requested:
        fixed_model = FixedEWMAModel(lock=lock)
        fixed_series = fixed_model.forecast_series(norm)
        recs: list[IssuedForecastRecord] = []
        for row in sched.itertuples(index=False):
            fd = str(row.freeze_date)
            h_t = float(fixed_series.loc[fd])
            a_t, cap_flag = compute_point_allocation(h_t, vol_target=tau, lock=lock)
            recs.append(
                validate_issued_forecast_record(
                    IssuedForecastRecord(
                        freeze_date=fd,
                        feature_hash=feat_hashes[fd],
                        train_cutoff=fd,
                        label_cutoff=_latest_mature_exit(fd),
                        model_config_hash=fixed_model.config_hash,
                        h_t=h_t,
                        a_t=a_t,
                        cap_flag=cap_flag,
                        model_name=fixed_model.model_name,
                        phase_k=int(row.phase_k),
                        vol_target=tau,
                        entry_moc_date=str(row.entry_moc_date),
                        exit_maturity_date=str(row.exit_maturity_date),
                        y_zero_clamp_count=0,
                    ),
                    leverage_cap=cfg.leverage_cap,
                )
            )
        forecasts_by_model[fixed_model.model_name] = issued_forecasts_to_dataframe(recs, leverage_cap=cfg.leverage_cap)
        diagnostics[fixed_model.model_name] = {"lambda": fixed_model.lam, "n_forecasts": len(recs)}

    if cfg.primary_benchmark_name in requested:
        tuned_model = QLIKETunedEWMAModel(lock=lock)
        unique_fds = sorted(sched["freeze_date"].astype(str).unique())
        tuned_series, ewma_audit_df = tuned_model.forecast_with_audit(norm, target_freeze_dates=unique_fds)
        audit_by_year = {int(r["year"]): r for r in ewma_audit_df.to_dict(orient="records")}
        recs = []
        for row in sched.itertuples(index=False):
            fd = str(row.freeze_date)
            yr = int(fd[:4])
            a_row = audit_by_year[yr]
            h_t = float(tuned_series.loc[fd])
            a_t, cap_flag = compute_point_allocation(h_t, vol_target=tau, lock=lock)
            cfg_hash = compute_model_config_hash(
                {
                    "model_name": tuned_model.model_name,
                    "year": yr,
                    "selected_lambda": a_row["selected_lambda"],
                    "lambda_grid": list(cfg.lambda_grid),
                    "min_mature_labels": cfg.min_mature_labels,
                }
            )
            recs.append(
                validate_issued_forecast_record(
                    IssuedForecastRecord(
                        freeze_date=fd,
                        feature_hash=feat_hashes[fd],
                        train_cutoff=fd,
                        label_cutoff=str(a_row["label_cutoff"]) if a_row["label_cutoff"] is not None else first_session,
                        model_config_hash=cfg_hash,
                        h_t=h_t,
                        a_t=a_t,
                        cap_flag=cap_flag,
                        model_name=tuned_model.model_name,
                        phase_k=int(row.phase_k),
                        vol_target=tau,
                        entry_moc_date=str(row.entry_moc_date),
                        exit_maturity_date=str(row.exit_maturity_date),
                        y_zero_clamp_count=0,
                    ),
                    leverage_cap=cfg.leverage_cap,
                )
            )
        forecasts_by_model[tuned_model.model_name] = issued_forecasts_to_dataframe(recs, leverage_cap=cfg.leverage_cap)
        diagnostics[tuned_model.model_name] = {
            "n_forecasts": len(recs),
            "years_audited": len(ewma_audit_df),
        }

    if cfg.econometric_challenger_name in requested:
        unique_fds = sorted(sched["freeze_date"].astype(str).unique())
        har_preds: dict[str, tuple[float, str, str, str]] = {}
        tuned_alpha_by_year: dict[int, float] = {}
        total_floor_hits = 0
        for fd in unique_fds:
            yr = int(fd[:4])
            har = DirectHARRVModel(lock=lock)
            if yr not in tuned_alpha_by_year:
                har.fit(norm, current_freeze_date=fd, session_calendar=session_calendar)
                tuned_alpha_by_year[yr] = float(har.selected_alpha_)
            else:
                har.fit(norm, current_freeze_date=fd, fixed_alpha=tuned_alpha_by_year[yr], session_calendar=session_calendar)
            h_t = float(har.predict(norm.loc[[fd]])[0])
            total_floor_hits += har.floor_activation_count_
            har_preds[fd] = (h_t, str(har.train_cutoff_), str(har.label_cutoff_), har.config_hash())

        recs = []
        for row in sched.itertuples(index=False):
            fd = str(row.freeze_date)
            h_t, t_cut, l_cut, cfg_hash = har_preds[fd]
            a_t, cap_flag = compute_point_allocation(h_t, vol_target=tau, lock=lock)
            recs.append(
                validate_issued_forecast_record(
                    IssuedForecastRecord(
                        freeze_date=fd,
                        feature_hash=feat_hashes[fd],
                        train_cutoff=t_cut,
                        label_cutoff=l_cut,
                        model_config_hash=cfg_hash,
                        h_t=h_t,
                        a_t=a_t,
                        cap_flag=cap_flag,
                        model_name=cfg.econometric_challenger_name,
                        phase_k=int(row.phase_k),
                        vol_target=tau,
                        entry_moc_date=str(row.entry_moc_date),
                        exit_maturity_date=str(row.exit_maturity_date),
                        y_zero_clamp_count=0,
                    ),
                    leverage_cap=cfg.leverage_cap,
                )
            )
        forecasts_by_model[cfg.econometric_challenger_name] = issued_forecasts_to_dataframe(recs, leverage_cap=cfg.leverage_cap)
        diagnostics[cfg.econometric_challenger_name] = {
            "n_forecasts": len(recs),
            "selected_alpha_by_year": tuned_alpha_by_year,
            "floor_activation_count": total_floor_hits,
        }

    if cfg.primary_ml_challenger_name in requested:
        unique_fds = sorted(sched["freeze_date"].astype(str).unique())
        gbt_preds: dict[str, tuple[float, str, str, str, int]] = {}
        tuned_params_by_year: dict[int, dict[str, Any]] = {}
        total_clamp_hits = 0
        for fd in unique_fds:
            yr = int(fd[:4])
            gbt = GammaBoostedTreeModel(
                param_grid=gamma_param_grid,
                iter_grid=gamma_iter_grid,
                lock=lock,
            )
            if yr not in tuned_params_by_year:
                gbt.fit(norm, current_freeze_date=fd, session_calendar=session_calendar)
                tuned_params_by_year[yr] = dict(gbt.selected_params_)
            else:
                gbt.fit(
                    norm,
                    current_freeze_date=fd,
                    fixed_params=tuned_params_by_year[yr],
                    session_calendar=session_calendar,
                )
            h_t = float(gbt.predict(norm.loc[[fd]])[0])
            total_clamp_hits += gbt.y_zero_clamp_count_
            gbt_preds[fd] = (h_t, str(gbt.train_cutoff_), str(gbt.label_cutoff_), gbt.config_hash(), gbt.y_zero_clamp_count_)

        recs = []
        for row in sched.itertuples(index=False):
            fd = str(row.freeze_date)
            h_t, t_cut, l_cut, cfg_hash, clamp_cnt = gbt_preds[fd]
            a_t, cap_flag = compute_point_allocation(h_t, vol_target=tau, lock=lock)
            recs.append(
                validate_issued_forecast_record(
                    IssuedForecastRecord(
                        freeze_date=fd,
                        feature_hash=feat_hashes[fd],
                        train_cutoff=t_cut,
                        label_cutoff=l_cut,
                        model_config_hash=cfg_hash,
                        h_t=h_t,
                        a_t=a_t,
                        cap_flag=cap_flag,
                        model_name=cfg.primary_ml_challenger_name,
                        phase_k=int(row.phase_k),
                        vol_target=tau,
                        entry_moc_date=str(row.entry_moc_date),
                        exit_maturity_date=str(row.exit_maturity_date),
                        y_zero_clamp_count=clamp_cnt,
                    ),
                    leverage_cap=cfg.leverage_cap,
                )
            )
        forecasts_by_model[cfg.primary_ml_challenger_name] = issued_forecasts_to_dataframe(recs, leverage_cap=cfg.leverage_cap)
        diagnostics[cfg.primary_ml_challenger_name] = {
            "n_forecasts": len(recs),
            "selected_params_by_year": tuned_params_by_year,
            "total_y_zero_clamp_count": total_clamp_hits,
        }

    return {
        "forecasts_by_model": forecasts_by_model,
        "ewma_annual_audit": ewma_audit_df,
        "diagnostics": diagnostics,
    }
