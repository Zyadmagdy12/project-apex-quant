"""Exhibit 0 synthetic walk-forward protocol, extrapolation audit, and Panel 01 renderer.

This module preserves the frozen Exhibit 0 contract constants and adds the
synthetic random-walk simulation, lagged-price walk-forward protocol
(``Last-Price Naive``, ``OLS``, ``RandomForestRegressor``), relative-skill
metrics with explicit denominator-positive guards, causal running-record-high
extrapolation audit, and Dark Broadcast template visualization.

Real NVDA data and metrics remain strictly locked until after Phase 4B.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Sequence

from joblib import Parallel, delayed
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

N_PATHS = 50
N_SESSIONS = 1500
SEED = 42
REAL_NVDA_METRICS_ALLOWED_FROM_PHASE = "4B"
EXHIBIT0_SAMPLE_ONLY = True

DEFAULT_MU = 0.0
DEFAULT_SIGMA = 0.015
DEFAULT_P0 = 100.0
DEFAULT_N_LAGS = 5
DEFAULT_WARMUP_SESSIONS = 250
DEFAULT_REFIT_EVERY = 50

# Project Apex Dark Broadcast palette
DARK_BG = "#0b0f17"
CARD_BG = "#111827"
CARD_BORDER = "#1f2937"
GRID_COLOR = "#1e293b"
TEXT_PRIMARY = "#f8fafc"
TEXT_SECONDARY = "#cbd5e1"
TEXT_MUTED = "#94a3b8"
ACCENT_CYAN = "#22d3ee"
ACCENT_EMERALD = "#10b981"
ACCENT_CORAL = "#f43f5e"
ACCENT_AMBER = "#f59e0b"


@dataclass(frozen=True)
class Exhibit0Spec:
    n_paths: int = N_PATHS
    n_sessions: int = N_SESSIONS
    seed: int = SEED
    sample_only: bool = EXHIBIT0_SAMPLE_ONLY
    real_nvda_allowed_from_phase: str = REAL_NVDA_METRICS_ALLOWED_FROM_PHASE


def validate_exhibit0_spec(spec: Exhibit0Spec) -> None:
    """Raise ``ValueError`` if the Exhibit 0 spec deviates from the constants."""
    if spec.n_paths != N_PATHS:
        raise ValueError(f"n_paths must be {N_PATHS}, got {spec.n_paths}")
    if spec.n_sessions != N_SESSIONS:
        raise ValueError(f"n_sessions must be {N_SESSIONS}, got {spec.n_sessions}")
    if spec.seed != SEED:
        raise ValueError(f"seed must be {SEED}, got {spec.seed}")
    if spec.sample_only is not True:
        raise ValueError("Exhibit 0 must be sample-only")
    if spec.real_nvda_allowed_from_phase != REAL_NVDA_METRICS_ALLOWED_FROM_PHASE:
        raise ValueError("real NVDA metrics must stay locked until Phase 4B")


@dataclass(frozen=True)
class WalkForwardConfig:
    """Configuration for the synthetic walk-forward protocol."""

    n_lags: int = DEFAULT_N_LAGS
    warmup_sessions: int = DEFAULT_WARMUP_SESSIONS
    refit_every: int = DEFAULT_REFIT_EVERY
    rf_random_state: int = SEED
    mu: float = DEFAULT_MU
    sigma: float = DEFAULT_SIGMA
    p0: float = DEFAULT_P0
    n_jobs: int = -1

    def __post_init__(self) -> None:
        if self.n_lags < 1:
            raise ValueError(f"n_lags must be >= 1, got {self.n_lags}")
        if self.warmup_sessions <= self.n_lags:
            raise ValueError(
                f"warmup_sessions ({self.warmup_sessions}) must exceed n_lags ({self.n_lags})"
            )
        if self.refit_every < 1:
            raise ValueError(f"refit_every must be >= 1, got {self.refit_every}")
        if self.sigma < 0.0:
            raise ValueError(f"sigma must be non-negative, got {self.sigma}")
        if self.p0 <= 0.0:
            raise ValueError(f"p0 must be strictly positive, got {self.p0}")


@dataclass(frozen=True)
class PathMetrics:
    """Evaluation metrics for one walk-forward path."""

    r2_naive: float
    r2_ols: float
    r2_rf: float
    r2_vs_last_naive: float
    r2_vs_last_ols: float
    r2_vs_last_rf: float
    rmse_naive: float
    rmse_ols: float
    rmse_rf: float


@dataclass(frozen=True)
class PathWalkForwardResult:
    """Full out-of-sample walk-forward record for a single price path."""

    path_index: int
    prices: np.ndarray
    origins: np.ndarray
    p_last: np.ndarray
    y_true: np.ndarray
    pred_naive: np.ndarray
    pred_ols: np.ndarray
    pred_rf: np.ndarray
    rf_train_min: np.ndarray
    rf_train_max: np.ndarray
    is_record_high: np.ndarray
    metrics: PathMetrics


@dataclass(frozen=True)
class ExtrapolationAuditResult:
    """Strictly causal running-record-high extrapolation audit across paths."""

    n_total_oos: int
    n_record_highs: int
    n_reversals: int
    n_continuations: int
    reversal_rate: float
    p_last: np.ndarray
    y_true: np.ndarray
    pred_naive: np.ndarray
    pred_ols: np.ndarray
    pred_rf: np.ndarray
    rf_train_max: np.ndarray
    realized_pct_move: np.ndarray
    ols_pred_pct_move: np.ndarray
    rf_pred_pct_move: np.ndarray
    rf_non_extrapolation_rate: float
    rf_strict_pullback_rate: float
    ols_above_train_max_rate: float
    mean_realized_pct_move: float
    mean_ols_pred_pct_move: float
    mean_rf_pred_pct_move: float
    rmse_naive: float
    rmse_ols: float
    rmse_rf: float
    bias_ols: float
    bias_rf: float


@dataclass(frozen=True)
class Exhibit0SimulationResult:
    """Aggregated 50-path synthetic Exhibit 0 simulation and audit bundle."""

    spec: Exhibit0Spec
    config: WalkForwardConfig
    paths: np.ndarray
    path_results: tuple[PathWalkForwardResult, ...]
    audit: ExtrapolationAuditResult
    summary: dict[str, Any]


def simulate_random_walk_paths(
    n_paths: int = N_PATHS,
    n_sessions: int = N_SESSIONS,
    *,
    seed: int = SEED,
    mu: float = DEFAULT_MU,
    sigma: float = DEFAULT_SIGMA,
    p0: float = DEFAULT_P0,
) -> np.ndarray:
    """Simulate martingale GBM random-walk price paths of shape ``(n_paths, n_sessions)``.

    With ``mu = 0.0``, the Ito correction ``-0.5 * sigma^2`` yields
    ``E[P_{t+1} | P_t] = P_t`` so next-day price innovations are strictly
    unpredictable in level as well as log return.
    """
    if n_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {n_paths}")
    if n_sessions < 2:
        raise ValueError(f"n_sessions must be >= 2, got {n_sessions}")
    if sigma < 0.0:
        raise ValueError(f"sigma must be non-negative, got {sigma}")
    if p0 <= 0.0:
        raise ValueError(f"p0 must be strictly positive, got {p0}")

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_sessions - 1))
    drift = mu - 0.5 * sigma * sigma
    log_returns = drift + sigma * z

    paths = np.empty((n_paths, n_sessions), dtype=np.float64)
    paths[:, 0] = p0
    paths[:, 1:] = p0 * np.exp(np.cumsum(log_returns, axis=1))
    return paths


def _validate_1d_matching(*arrays: np.ndarray) -> tuple[np.ndarray, ...]:
    converted = tuple(np.asarray(arr, dtype=np.float64) for arr in arrays)
    first = converted[0]
    if first.ndim != 1 or first.size == 0:
        raise ValueError("inputs must be non-empty 1D arrays")
    for arr in converted:
        if arr.shape != first.shape:
            raise ValueError(f"shape mismatch: expected {first.shape}, got {arr.shape}")
        if not np.all(np.isfinite(arr)):
            raise ValueError("inputs must contain only finite values")
    return converted


def compute_conventional_r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute conventional price-level R^2 with positive-variance guard."""
    y_t, y_p = _validate_1d_matching(y_true, y_pred)
    denom = float(np.sum((y_t - np.mean(y_t)) ** 2))
    if not np.isfinite(denom) or denom <= 0.0:
        raise ValueError(
            f"Conventional R^2 denominator sum((P_{{t+1}} - mean(P))^2) must be positive, got {denom}"
        )
    num = float(np.sum((y_t - y_p) ** 2))
    return float(1.0 - num / denom)


def compute_r2_vs_last_price(
    y_true: np.ndarray, p_last: np.ndarray, y_pred: np.ndarray
) -> float:
    """Compute ``1 - sum((P_{t+1} - P_hat_{t+1})^2) / sum((P_{t+1} - P_t)^2)``.

    Raises ``ValueError`` whenever ``sum((P_{t+1} - P_t)^2) <= 0``.
    """
    y_t, p_l, y_p = _validate_1d_matching(y_true, p_last, y_pred)
    denom = float(np.sum((y_t - p_l) ** 2))
    if not np.isfinite(denom) or denom <= 0.0:
        raise ValueError(
            f"Denominator sum((P_{{t+1}} - P_t)^2) must be strictly positive, got {denom}"
        )
    num = float(np.sum((y_t - y_p) ** 2))
    return float(1.0 - num / denom)


def compute_rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute root mean squared prediction error."""
    y_t, y_p = _validate_1d_matching(y_true, y_pred)
    return float(np.sqrt(np.mean((y_t - y_p) ** 2)))


def build_lagged_price_features(
    prices: np.ndarray, n_lags: int = DEFAULT_N_LAGS
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build strictly causal lagged-price design matrix ``[P_t, ..., P_{t-n_lags+1}]``.

    Returns ``(X, y_next, p_last, origins)`` where each row ``i`` corresponds to
    forecast origin ``t = n_lags - 1 + i``, ``p_last[i] = P_t``, and
    ``y_next[i] = P_{t+1}``.
    """
    if n_lags < 1:
        raise ValueError(f"n_lags must be >= 1, got {n_lags}")
    p = np.asarray(prices, dtype=np.float64)
    if p.ndim != 1 or p.size <= n_lags:
        raise ValueError(
            f"prices must be 1D with length > n_lags ({n_lags}), got shape {p.shape}"
        )
    if not np.all(np.isfinite(p)):
        raise ValueError("prices must contain only finite values")

    n_rows = p.size - n_lags
    X = np.column_stack([p[n_lags - 1 - k : p.size - 1 - k] for k in range(n_lags)])
    p_last = p[n_lags - 1 : p.size - 1].copy()
    y_next = p[n_lags:].copy()
    origins = np.arange(n_lags - 1, p.size - 1, dtype=np.int64)
    if X.shape != (n_rows, n_lags):
        raise AssertionError(f"unexpected feature matrix shape {X.shape}")
    return X, y_next, p_last, origins


def compute_running_record_high_mask(prices: np.ndarray) -> np.ndarray:
    """Return strictly causal boolean mask ``P_t == max_{s <= t} P_s``."""
    p = np.asarray(prices, dtype=np.float64)
    if p.ndim != 1 or p.size == 0:
        raise ValueError("prices must be a non-empty 1D array")
    if not np.all(np.isfinite(p)):
        raise ValueError("prices must contain only finite values")
    running_max = np.maximum.accumulate(p)
    return p >= running_max


def run_path_walk_forward(
    prices: np.ndarray,
    *,
    config: WalkForwardConfig = WalkForwardConfig(),
    path_index: int = 0,
) -> PathWalkForwardResult:
    """Run expanding walk-forward Naive, OLS, and default RandomForest on one path."""
    p = np.asarray(prices, dtype=np.float64)
    X_all, y_all, p_last_all, origins_all = build_lagged_price_features(p, config.n_lags)

    eligible = np.flatnonzero(origins_all >= config.warmup_sessions)
    if eligible.size == 0:
        raise ValueError(
            f"No OOS origins available with warmup_sessions={config.warmup_sessions} "
            f"for path length {p.size}"
        )
    i0 = int(eligible[0])
    if i0 < 1:
        raise ValueError("Warmup must leave at least 1 prior training sample")

    n_oos = y_all.size - i0
    origins_oos = origins_all[i0:]
    p_last_oos = p_last_all[i0:]
    y_true_oos = y_all[i0:]

    full_record_high = compute_running_record_high_mask(p)
    is_record_high_oos = full_record_high[origins_oos]

    pred_naive = p_last_oos.copy()
    pred_ols = np.empty(n_oos, dtype=np.float64)
    pred_rf = np.empty(n_oos, dtype=np.float64)
    rf_train_min = np.empty(n_oos, dtype=np.float64)
    rf_train_max = np.empty(n_oos, dtype=np.float64)

    for i in range(i0, y_all.size, config.refit_every):
        end = min(i + config.refit_every, y_all.size)
        # Strictly causal training window: for origin t = origins_all[i],
        # all y_train = y_all[:i] satisfy target_time <= t.
        X_train = X_all[:i]
        y_train = y_all[:i]
        X_block = X_all[i:end]

        ols = LinearRegression()
        ols.fit(X_train, y_train)

        rf = RandomForestRegressor(random_state=config.rf_random_state, n_jobs=1)
        rf.fit(X_train, y_train)

        sl = slice(i - i0, end - i0)
        pred_ols[sl] = ols.predict(X_block)
        pred_rf[sl] = rf.predict(X_block)
        rf_train_min[sl] = float(np.min(y_train))
        rf_train_max[sl] = float(np.max(y_train))

    metrics = PathMetrics(
        r2_naive=compute_conventional_r2(y_true_oos, pred_naive),
        r2_ols=compute_conventional_r2(y_true_oos, pred_ols),
        r2_rf=compute_conventional_r2(y_true_oos, pred_rf),
        r2_vs_last_naive=compute_r2_vs_last_price(y_true_oos, p_last_oos, pred_naive),
        r2_vs_last_ols=compute_r2_vs_last_price(y_true_oos, p_last_oos, pred_ols),
        r2_vs_last_rf=compute_r2_vs_last_price(y_true_oos, p_last_oos, pred_rf),
        rmse_naive=compute_rmse(y_true_oos, pred_naive),
        rmse_ols=compute_rmse(y_true_oos, pred_ols),
        rmse_rf=compute_rmse(y_true_oos, pred_rf),
    )

    return PathWalkForwardResult(
        path_index=path_index,
        prices=p.copy(),
        origins=origins_oos,
        p_last=p_last_oos,
        y_true=y_true_oos,
        pred_naive=pred_naive,
        pred_ols=pred_ols,
        pred_rf=pred_rf,
        rf_train_min=rf_train_min,
        rf_train_max=rf_train_max,
        is_record_high=is_record_high_oos,
        metrics=metrics,
    )


def compute_extrapolation_audit(
    path_results: Sequence[PathWalkForwardResult],
) -> ExtrapolationAuditResult:
    """Aggregate the causal running-record-high extrapolation audit across paths.

    Conditions strictly on OOS dates where ``P_t == max_{s <= t} P_s`` and
    retains ALL next-day outcomes ``P_{t+1}`` (both continuations and reversals).
    """
    if not path_results:
        raise ValueError("path_results must be non-empty")

    n_total_oos = sum(int(res.y_true.size) for res in path_results)
    p_last_list = []
    y_true_list = []
    pred_naive_list = []
    pred_ols_list = []
    pred_rf_list = []
    rf_max_list = []

    for res in path_results:
        mask = res.is_record_high
        if np.any(mask):
            p_last_list.append(res.p_last[mask])
            y_true_list.append(res.y_true[mask])
            pred_naive_list.append(res.pred_naive[mask])
            pred_ols_list.append(res.pred_ols[mask])
            pred_rf_list.append(res.pred_rf[mask])
            rf_max_list.append(res.rf_train_max[mask])

    if not p_last_list:
        raise ValueError("No running-record-high observations found across OOS origins")

    p_last = np.concatenate(p_last_list)
    y_true = np.concatenate(y_true_list)
    pred_naive = np.concatenate(pred_naive_list)
    pred_ols = np.concatenate(pred_ols_list)
    pred_rf = np.concatenate(pred_rf_list)
    rf_train_max = np.concatenate(rf_max_list)

    n_record_highs = int(y_true.size)
    n_reversals = int(np.sum(y_true < p_last))
    n_continuations = n_record_highs - n_reversals

    realized_pct = 100.0 * (y_true - p_last) / p_last
    ols_pct = 100.0 * (pred_ols - p_last) / p_last
    rf_pct = 100.0 * (pred_rf - p_last) / p_last

    return ExtrapolationAuditResult(
        n_total_oos=n_total_oos,
        n_record_highs=n_record_highs,
        n_reversals=n_reversals,
        n_continuations=n_continuations,
        reversal_rate=float(n_reversals / n_record_highs),
        p_last=p_last,
        y_true=y_true,
        pred_naive=pred_naive,
        pred_ols=pred_ols,
        pred_rf=pred_rf,
        rf_train_max=rf_train_max,
        realized_pct_move=realized_pct,
        ols_pred_pct_move=ols_pct,
        rf_pred_pct_move=rf_pct,
        rf_non_extrapolation_rate=float(np.mean(pred_rf <= p_last + 1e-12)),
        rf_strict_pullback_rate=float(np.mean(pred_rf < p_last)),
        ols_above_train_max_rate=float(np.mean(pred_ols > rf_train_max)),
        mean_realized_pct_move=float(np.mean(realized_pct)),
        mean_ols_pred_pct_move=float(np.mean(ols_pct)),
        mean_rf_pred_pct_move=float(np.mean(rf_pct)),
        rmse_naive=compute_rmse(y_true, pred_naive),
        rmse_ols=compute_rmse(y_true, pred_ols),
        rmse_rf=compute_rmse(y_true, pred_rf),
        bias_ols=float(np.mean(pred_ols - y_true)),
        bias_rf=float(np.mean(pred_rf - y_true)),
    )


def _metric_summary(values: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "std": float(np.std(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _summarize_protocol(
    path_results: Sequence[PathWalkForwardResult],
    audit: ExtrapolationAuditResult,
) -> dict[str, Any]:
    rf_within_bounds = all(
        bool(
            np.all(res.pred_rf >= res.rf_train_min - 1e-12)
            and np.all(res.pred_rf <= res.rf_train_max + 1e-12)
        )
        for res in path_results
    )
    max_naive_r2lp_abs = max(
        abs(res.metrics.r2_vs_last_naive) for res in path_results
    )
    return {
        "n_paths": len(path_results),
        "n_oos_per_path": int(path_results[0].y_true.size),
        "r2_naive": _metric_summary([r.metrics.r2_naive for r in path_results]),
        "r2_ols": _metric_summary([r.metrics.r2_ols for r in path_results]),
        "r2_rf": _metric_summary([r.metrics.r2_rf for r in path_results]),
        "r2_vs_last_naive": _metric_summary(
            [r.metrics.r2_vs_last_naive for r in path_results]
        ),
        "r2_vs_last_ols": _metric_summary(
            [r.metrics.r2_vs_last_ols for r in path_results]
        ),
        "r2_vs_last_rf": _metric_summary(
            [r.metrics.r2_vs_last_rf for r in path_results]
        ),
        "rmse_naive": _metric_summary([r.metrics.rmse_naive for r in path_results]),
        "rmse_ols": _metric_summary([r.metrics.rmse_ols for r in path_results]),
        "rmse_rf": _metric_summary([r.metrics.rmse_rf for r in path_results]),
        "max_abs_naive_r2_vs_last": float(max_naive_r2lp_abs),
        "rf_within_train_bounds_all_steps": rf_within_bounds,
        "audit": {
            "n_total_oos": audit.n_total_oos,
            "n_record_highs": audit.n_record_highs,
            "n_reversals": audit.n_reversals,
            "n_continuations": audit.n_continuations,
            "reversal_rate": audit.reversal_rate,
            "rf_non_extrapolation_rate": audit.rf_non_extrapolation_rate,
            "rf_strict_pullback_rate": audit.rf_strict_pullback_rate,
            "ols_above_train_max_rate": audit.ols_above_train_max_rate,
            "mean_realized_pct_move": audit.mean_realized_pct_move,
            "mean_ols_pred_pct_move": audit.mean_ols_pred_pct_move,
            "mean_rf_pred_pct_move": audit.mean_rf_pred_pct_move,
            "rmse_naive": audit.rmse_naive,
            "rmse_ols": audit.rmse_ols,
            "rmse_rf": audit.rmse_rf,
            "bias_ols": audit.bias_ols,
            "bias_rf": audit.bias_rf,
        },
    }


def run_exhibit0_synthetic_protocol(
    *,
    spec: Exhibit0Spec | None = None,
    config: WalkForwardConfig = WalkForwardConfig(),
) -> Exhibit0SimulationResult:
    """Execute the full 50-path synthetic Exhibit 0 walk-forward & audit protocol."""
    active_spec = spec if spec is not None else Exhibit0Spec()
    validate_exhibit0_spec(active_spec)

    paths = simulate_random_walk_paths(
        active_spec.n_paths,
        active_spec.n_sessions,
        seed=active_spec.seed,
        mu=config.mu,
        sigma=config.sigma,
        p0=config.p0,
    )

    if config.n_jobs == 1 or active_spec.n_paths == 1:
        results_list = [
            run_path_walk_forward(paths[idx], config=config, path_index=idx)
            for idx in range(active_spec.n_paths)
        ]
    else:
        results_list = Parallel(n_jobs=config.n_jobs, prefer="threads")(
            delayed(run_path_walk_forward)(paths[idx], config=config, path_index=idx)
            for idx in range(active_spec.n_paths)
        )

    path_results = tuple(results_list)
    audit = compute_extrapolation_audit(path_results)
    summary = _summarize_protocol(path_results, audit)
    return Exhibit0SimulationResult(
        spec=active_spec,
        config=config,
        paths=paths,
        path_results=path_results,
        audit=audit,
        summary=summary,
    )


def _select_illustrative_path(
    path_results: Sequence[PathWalkForwardResult],
) -> PathWalkForwardResult:
    """Select the synthetic path with the strongest OOS upward record-high excursion."""
    best = path_results[0]
    best_score = -np.inf
    for res in path_results:
        n_rh = int(np.sum(res.is_record_high))
        excursion = float(np.max(res.prices) / res.prices[0])
        score = excursion + 0.01 * n_rh
        if score > best_score:
            best_score = score
            best = res
    return best


def _style_dark_axis(ax: Any) -> None:
    ax.set_facecolor(CARD_BG)
    ax.grid(True, color=GRID_COLOR, linestyle="-", linewidth=0.65, alpha=0.65, zorder=0)
    ax.set_axisbelow(True)
    for spine_name, spine in ax.spines.items():
        if spine_name in ("top", "right"):
            spine.set_visible(False)
        else:
            spine.set_color("#334155")
            spine.set_linewidth(0.9)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8.5, length=3.5, width=0.8)


def _add_card_backdrop(
    fig: Any,
    rect: tuple[float, float, float, float],
    *,
    edge_color: str = CARD_BORDER,
    linestyle: str = "-",
    linewidth: float = 1.1,
) -> Any:
    from matplotlib.patches import FancyBboxPatch

    x0, y0, w, h = rect
    patch = FancyBboxPatch(
        (x0, y0),
        w,
        h,
        boxstyle="round,pad=0.0,rounding_size=0.012",
        transform=fig.transFigure,
        facecolor=CARD_BG,
        edgecolor=edge_color,
        linewidth=linewidth,
        linestyle=linestyle,
        zorder=-1,
    )
    fig.patches.append(patch)
    return patch


def render_panel_01_template(
    result: Exhibit0SimulationResult,
    *,
    png_path: str | Path = Path("outputs/phase1/panel_01_template_synthetic.png"),
    pdf_path: str | Path = Path("outputs/phase1/panel_01_template_synthetic.pdf"),
    dpi: int = 300,
) -> tuple[Path, Path]:
    """Render Panel 01 synthetic template in Project Apex Dark Broadcast aesthetic."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    png_out = Path(png_path)
    pdf_out = Path(pdf_path)
    png_out.parent.mkdir(parents=True, exist_ok=True)
    pdf_out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "figure.facecolor": DARK_BG,
            "savefig.facecolor": DARK_BG,
        }
    )

    fig = plt.figure(figsize=(16.5, 10.2), dpi=dpi, facecolor=DARK_BG)

    try:
        # Header banner
        fig.text(
            0.035,
            0.958,
            "PROJECT APEX  |  EXHIBIT 0 — PANEL 01: THE RETAIL ML TRAP",
            fontsize=15.5,
            fontweight="bold",
            color=TEXT_PRIMARY,
            ha="left",
            va="top",
        )
        fig.text(
            0.035,
            0.922,
            "SYNTHETIC RANDOM WALK TEMPLATE ONLY — REAL NVDA LOCKED UNTIL POST-PHASE 4B",
            fontsize=9.8,
            fontweight="bold",
            color=ACCENT_CORAL,
            ha="left",
            va="top",
            bbox=dict(
                boxstyle="round,pad=0.35,rounding_size=0.18",
                facecolor="#1b1220",
                edgecolor=ACCENT_CORAL,
                linewidth=1.1,
            ),
        )
        fig.text(
            0.965,
            0.954,
            (
                f"N = {result.spec.n_paths} Martingale GBM Paths × {result.spec.n_sessions:,} Sessions"
                f"  |  seed = {result.spec.seed}  |  μ = {result.config.mu:.1%}, σ = {result.config.sigma:.1%}"
            ),
            fontsize=9.0,
            color=TEXT_MUTED,
            ha="right",
            va="top",
        )
        fig.text(
            0.965,
            0.924,
            (
                f"Features: {result.config.n_lags} Price Lags  |  Warm-up: {result.config.warmup_sessions} Sessions"
                f"  |  Expanding Refit Every {result.config.refit_every} Sessions"
            ),
            fontsize=8.6,
            color=TEXT_MUTED,
            ha="right",
            va="top",
        )

        # Card geometry in figure coordinates: 2x2 cards
        # Top row: y in [0.495, 0.870], Bottom row: y in [0.065, 0.440]
        # Left col: x in [0.035, 0.485], Right col: x in [0.515, 0.965]
        card_a_rect = (0.035, 0.495, 0.450, 0.375)
        card_b_rect = (0.515, 0.495, 0.450, 0.375)
        card_c_rect = (0.035, 0.065, 0.450, 0.375)
        card_d_rect = (0.515, 0.065, 0.450, 0.375)

        _add_card_backdrop(fig, card_a_rect)
        _add_card_backdrop(fig, card_b_rect)
        _add_card_backdrop(fig, card_c_rect)
        _add_card_backdrop(
            fig, card_d_rect, edge_color=ACCENT_CORAL, linestyle="--", linewidth=1.2
        )

        # ------------------------------------------------------------------
        # CARD (a): 50-Path R^2 vs R^2_vs_last_price
        # ------------------------------------------------------------------
        fig.text(
            0.050,
            0.854,
            "(a) 50-Path Skill Illusion: Price-Level R² vs. Skill Over Last Price",
            fontsize=11.0,
            fontweight="bold",
            color=TEXT_PRIMARY,
            va="top",
        )
        fig.text(
            0.050,
            0.826,
            "High conventional R² (> 0.95) masks zero/negative forecast skill on unpredictable random walks",
            fontsize=8.3,
            color=TEXT_MUTED,
            va="top",
        )

        ax_a1 = fig.add_axes([0.072, 0.542, 0.175, 0.248])
        ax_a2 = fig.add_axes([0.292, 0.542, 0.178, 0.248])
        _style_dark_axis(ax_a1)
        _style_dark_axis(ax_a2)

        models = ["Last-Price\nNaive", "OLS", "Random\nForest"]
        colors = [ACCENT_CYAN, ACCENT_EMERALD, ACCENT_CORAL]
        r2_vals = [
            np.array([r.metrics.r2_naive for r in result.path_results]),
            np.array([r.metrics.r2_ols for r in result.path_results]),
            np.array([r.metrics.r2_rf for r in result.path_results]),
        ]
        r2lp_vals = [
            np.array([r.metrics.r2_vs_last_naive for r in result.path_results]),
            np.array([r.metrics.r2_vs_last_ols for r in result.path_results]),
            np.array([r.metrics.r2_vs_last_rf for r in result.path_results]),
        ]

        rng_vis = np.random.default_rng(101)
        x_pos = np.arange(3)

        # Left subpanel: Conventional R^2
        all_r2_min = min(float(np.min(v)) for v in r2_vals)
        y1_lo = max(-0.2, min(0.85, all_r2_min - 0.04))
        for idx, (vals, col) in enumerate(zip(r2_vals, colors)):
            med = float(np.median(vals))
            q25, q75 = np.percentile(vals, [25, 75])
            ax_a1.bar(
                idx,
                med - y1_lo,
                bottom=y1_lo,
                width=0.52,
                color=col,
                alpha=0.22,
                edgecolor=col,
                linewidth=1.2,
                zorder=2,
            )
            jitter = rng_vis.uniform(-0.14, 0.14, size=vals.size)
            ax_a1.scatter(
                np.full(vals.size, idx) + jitter,
                vals,
                s=14,
                color=col,
                alpha=0.72,
                edgecolors="none",
                zorder=3,
            )
            ax_a1.errorbar(
                idx,
                med,
                yerr=[[med - q25], [q75 - med]],
                fmt="o",
                color=TEXT_PRIMARY,
                ecolor=TEXT_PRIMARY,
                elinewidth=1.4,
                capsize=4,
                markersize=4.5,
                zorder=4,
            )
            ax_a1.text(
                idx,
                min(1.015, float(np.max(vals)) + 0.008),
                f"{med:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=col,
            )

        ax_a1.set_xticks(x_pos)
        ax_a1.set_xticklabels(models, fontsize=8.0, color=TEXT_SECONDARY)
        ax_a1.set_ylim(y1_lo, 1.045)
        ax_a1.set_title("Conventional Price R²", fontsize=9.2, color=TEXT_PRIMARY, pad=6)
        ax_a1.set_ylabel("R² (Level)", fontsize=8.4, color=TEXT_SECONDARY)

        # Right subpanel: R^2 vs Last Price (symlog/linear hybrid or zoomed clipped view? No — keep exact data scale!)
        all_lp_min = min(float(np.min(v)) for v in r2lp_vals)
        all_lp_max = max(float(np.max(v)) for v in r2lp_vals)
        ax_a2.axhline(0.0, color=ACCENT_CYAN, linestyle="--", linewidth=1.1, alpha=0.85, zorder=2)

        for idx, (vals, col) in enumerate(zip(r2lp_vals, colors)):
            med = float(np.median(vals))
            q25, q75 = np.percentile(vals, [25, 75])
            jitter = rng_vis.uniform(-0.14, 0.14, size=vals.size)
            ax_a2.scatter(
                np.full(vals.size, idx) + jitter,
                vals,
                s=15,
                color=col,
                alpha=0.75,
                edgecolors="none",
                zorder=3,
            )
            if idx == 0:
                ax_a2.scatter(
                    [idx], [0.0], s=48, color=TEXT_PRIMARY, zorder=5
                )
            else:
                ax_a2.errorbar(
                    idx,
                    med,
                    yerr=[[med - q25], [q75 - med]],
                    fmt="D",
                    color=TEXT_PRIMARY,
                    ecolor=TEXT_PRIMARY,
                    elinewidth=1.4,
                    capsize=4,
                    markersize=4.5,
                    zorder=5,
                )

        span_lp = max(1.0, all_lp_max - all_lp_min)
        y2_lo = all_lp_min - 0.18 * span_lp
        y2_hi = max(2.2, all_lp_max + 0.20 * span_lp)
        ax_a2.set_ylim(y2_lo, y2_hi)
        for idx, (vals, col) in enumerate(zip(r2lp_vals, colors)):
            med = float(np.median(vals))
            if idx in (0, 1):
                label_y = float(np.max(vals)) + 0.045 * span_lp
                va = "bottom"
            else:
                label_y = float(np.min(vals)) - 0.045 * span_lp
                va = "top"
            ax_a2.text(
                idx,
                label_y,
                f"med {med:.3f}",
                ha="center",
                va=va,
                fontsize=8.0,
                fontweight="bold",
                color=col,
            )

        ax_a2.set_xticks(x_pos)
        ax_a2.set_xticklabels(models, fontsize=8.0, color=TEXT_SECONDARY)
        ax_a2.set_title("R² vs. Last Price", fontsize=9.2, color=TEXT_PRIMARY, pad=6)
        ax_a2.set_ylabel("Skill vs. Naive", fontsize=8.4, color=TEXT_SECONDARY)

        # ------------------------------------------------------------------
        # CARD (b): Example Synthetic Path Walk-Forward Trace
        # ------------------------------------------------------------------
        ex = _select_illustrative_path(result.path_results)
        fig.text(
            0.530,
            0.854,
            f"(b) Example Synthetic Path #{ex.path_index:02d} — Walk-Forward Trace",
            fontsize=11.0,
            fontweight="bold",
            color=TEXT_PRIMARY,
            va="top",
        )
        fig.text(
            0.530,
            0.826,
            (
                f"OLS R²={ex.metrics.r2_ols:.3f} (vs last {ex.metrics.r2_vs_last_ols:+.3f})  |  "
                f"RF R²={ex.metrics.r2_rf:.3f} (vs last {ex.metrics.r2_vs_last_rf:+.3f})  —  "
                "RF hits flat training-ceiling steps"
            ),
            fontsize=8.1,
            color=TEXT_MUTED,
            va="top",
        )

        ax_b = fig.add_axes([0.560, 0.542, 0.388, 0.248])
        _style_dark_axis(ax_b)

        t_all = np.arange(ex.prices.size)
        t_oos = ex.origins + 1  # target session index t+1

        ax_b.axvspan(
            0,
            result.config.warmup_sessions,
            color="#1e293b",
            alpha=0.45,
            label="Warm-up",
            zorder=1,
        )
        ax_b.axvline(
            result.config.warmup_sessions,
            color="#475569",
            linestyle=":",
            linewidth=1.0,
            zorder=2,
        )
        ax_b.plot(
            t_all,
            ex.prices,
            color=TEXT_PRIMARY,
            linewidth=1.25,
            alpha=0.92,
            label="Realized Path",
            zorder=3,
        )
        ax_b.plot(
            t_oos,
            ex.pred_ols,
            color=ACCENT_EMERALD,
            linewidth=1.05,
            alpha=0.88,
            linestyle="--",
            label="OLS Forecast",
            zorder=4,
        )
        ax_b.plot(
            t_oos,
            ex.pred_rf,
            color=ACCENT_CORAL,
            linewidth=1.25,
            alpha=0.92,
            label="RF Forecast",
            zorder=5,
        )
        ax_b.plot(
            t_oos,
            ex.rf_train_max,
            color=ACCENT_AMBER,
            linewidth=0.95,
            linestyle=":",
            alpha=0.85,
            label="max(y_train) Ceiling",
            zorder=4,
        )

        # Highlight record-high points on OOS trace
        rh_idx = np.flatnonzero(ex.is_record_high)
        ax_b.scatter(
            ex.origins[rh_idx],
            ex.p_last[rh_idx],
            s=11,
            color=ACCENT_CYAN,
            alpha=0.75,
            zorder=6,
            label="Record High (t)",
        )

        p_min = float(np.min(ex.prices))
        p_max = float(np.max(ex.prices))
        p_pad = 0.08 * max(1.0, p_max - p_min)
        ax_b.set_ylim(p_min - p_pad, p_max + p_pad * 1.45)
        ax_b.set_xlim(0, ex.prices.size - 1)
        ax_b.set_xlabel("Trading Session Index (t)", fontsize=8.4, color=TEXT_SECONDARY)
        ax_b.set_ylabel("Synthetic Price", fontsize=8.4, color=TEXT_SECONDARY)
        ax_b.legend(
            loc="upper left",
            ncol=3,
            fontsize=7.3,
            frameon=True,
            facecolor="#0f172a",
            edgecolor="#334155",
            labelcolor=TEXT_SECONDARY,
            columnspacing=0.9,
            handlelength=1.6,
        )

        # ------------------------------------------------------------------
        # CARD (c): Causal Running-Record-High Extrapolation Audit
        # ------------------------------------------------------------------
        audit = result.audit
        fig.text(
            0.050,
            0.424,
            "(c) Causal Running-Record-High Extrapolation Audit (All 50 Paths)",
            fontsize=11.0,
            fontweight="bold",
            color=TEXT_PRIMARY,
            va="top",
        )
        fig.text(
            0.050,
            0.396,
            (
                f"Causal mask $P_t = \\max_{{s \\leq t}} P_s$ (N = {audit.n_record_highs:,} events; "
                f"reversals $P_{{t+1}} < P_t$ = {audit.n_reversals:,} [{audit.reversal_rate:.1%}] retained)"
            ),
            fontsize=8.2,
            color=TEXT_MUTED,
            va="top",
        )

        ax_c = fig.add_axes([0.095, 0.112, 0.372, 0.246])
        _style_dark_axis(ax_c)

        # Compare distribution of next-day percentage delta (P_hat_{t+1} - P_t)/P_t vs Realized
        categories = [
            ("Realized\nOutcome", audit.realized_pct_move, TEXT_PRIMARY),
            ("OLS\nForecast", audit.ols_pred_pct_move, ACCENT_EMERALD),
            ("Random Forest\nForecast", audit.rf_pred_pct_move, ACCENT_CORAL),
        ]

        rng_audit = np.random.default_rng(202)
        all_moves = np.concatenate([c[1] for c in categories])
        q_lo, q_hi = np.percentile(all_moves, [0.5, 99.5])
        x_lim_lo = min(-5.0, float(q_lo) - 1.2)
        x_lim_hi = max(9.5, float(q_hi) + 5.2)

        ax_c.axvline(0.0, color=ACCENT_CYAN, linestyle="--", linewidth=1.2, zorder=2)
        ax_c.text(
            0.35,
            2.42,
            "Naive = 0.00%\nRF ceiling (pred ≤ $P_t$)",
            fontsize=7.4,
            color=ACCENT_CYAN,
            va="bottom",
            ha="left",
        )

        for row_idx, (lbl, vals, col) in enumerate(categories):
            y_base = 2 - row_idx  # top to bottom: Realized (2), OLS (1), RF (0)
            if vals.size > 900:
                pick = rng_audit.choice(vals.size, size=900, replace=False)
                pts = vals[pick]
            else:
                pts = vals
            jitter_y = rng_audit.uniform(-0.18, 0.18, size=pts.size)
            ax_c.scatter(
                pts,
                np.full(pts.size, y_base) + jitter_y,
                s=8,
                color=col,
                alpha=0.28,
                edgecolors="none",
                zorder=2,
            )
            bp = ax_c.boxplot(
                [vals],
                positions=[y_base],
                orientation="horizontal",
                widths=0.36,
                patch_artist=True,
                showfliers=False,
                zorder=4,
                boxprops=dict(facecolor=col, alpha=0.35, edgecolor=col, linewidth=1.2),
                medianprops=dict(color=TEXT_PRIMARY, linewidth=1.6),
                whiskerprops=dict(color=col, linewidth=1.1),
                capprops=dict(color=col, linewidth=1.1),
            )
            _ = bp
            mean_v = float(np.mean(vals))
            ax_c.text(
                x_lim_hi - 0.35,
                y_base,
                f"mean {mean_v:+.2f}%",
                ha="right",
                va="center",
                fontsize=7.9,
                fontweight="bold",
                color=col,
            )

        ax_c.set_yticks([2, 1, 0])
        ax_c.set_yticklabels([c[0] for c in categories], fontsize=8.2, color=TEXT_SECONDARY)
        ax_c.set_xlim(x_lim_lo, x_lim_hi)
        ax_c.set_ylim(-0.62, 2.95)
        ax_c.set_xlabel("Next-Day Move Relative to Record High $P_t$ (%)", fontsize=8.4, color=TEXT_SECONDARY)

        # Callout summary pill placed in open upper-left space (above RF row, left of Realized/OLS)
        ax_c.text(
            0.02,
            0.95,
            (
                f"RF pred ≤ $P_t$: {audit.rf_non_extrapolation_rate:.1%}\n"
                f"OLS > max($y_{{train}}$): {audit.ols_above_train_max_rate:.1%}\n"
                f"Record-High RMSE:\n"
                f"  Naive {audit.rmse_naive:.2f} | OLS {audit.rmse_ols:.2f} | RF {audit.rmse_rf:.2f}"
            ),
            transform=ax_c.transAxes,
            fontsize=7.3,
            color=TEXT_SECONDARY,
            va="top",
            ha="left",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#0f172a",
                edgecolor="#334155",
                linewidth=0.9,
                alpha=0.94,
            ),
            zorder=6,
        )

        # ------------------------------------------------------------------
        # CARD (d): Locked Real NVDA Placeholder Card
        # ------------------------------------------------------------------
        fig.text(
            0.530,
            0.424,
            "(d) Historical NVDA Case Study — Phase-Gated Holdout Card",
            fontsize=11.0,
            fontweight="bold",
            color=TEXT_PRIMARY,
            va="top",
        )
        fig.text(
            0.530,
            0.396,
            "Withheld per protocol.lock.json isolation_and_audit policy (zero real NVDA metrics prior to Phase 4B)",
            fontsize=8.1,
            color=TEXT_MUTED,
            va="top",
        )

        ax_d = fig.add_axes([0.535, 0.088, 0.410, 0.285])
        ax_d.set_facecolor("#0d1320")
        ax_d.set_xticks([])
        ax_d.set_yticks([])
        for spine in ax_d.spines.values():
            spine.set_color("#334155")
            spine.set_linewidth(0.9)

        ax_d.text(
            0.50,
            0.86,
            "LOCKED — REAL NVDA UNLOCKED POST-PHASE 4B",
            transform=ax_d.transAxes,
            fontsize=10.2,
            fontweight="bold",
            color=ACCENT_CORAL,
            ha="center",
            va="center",
            bbox=dict(
                boxstyle="round,pad=0.38",
                facecolor="#1b1220",
                edgecolor=ACCENT_CORAL,
                linewidth=1.1,
            ),
        )

        lock_rows = [
            ("Contract", "PROJECT_SPEC.md §2.2 · protocol.lock.json (Phase 4B gate)"),
            ("Custody", "vault_heldout/raw/NVDA.parquet (dev-mode read = HARD_ERROR)"),
            ("Isolation", "EXHIBIT0_SAMPLE_ONLY = True · No 2018–2026 metrics in Phase 1–4A"),
            ("Protocol", "Identical 5-lag walk-forward (Naive / OLS / RF) + Record-High Audit"),
            ("Disclosure", "Outcome published post-Phase 4B regardless of result (no hindsight)"),
        ]
        y_row = 0.66
        for key, val in lock_rows:
            ax_d.text(
                0.05,
                y_row,
                f"{key}:",
                transform=ax_d.transAxes,
                fontsize=8.4,
                fontweight="bold",
                color=ACCENT_CYAN,
                ha="left",
                va="center",
            )
            ax_d.text(
                0.22,
                y_row,
                val,
                transform=ax_d.transAxes,
                fontsize=8.2,
                color=TEXT_SECONDARY,
                ha="left",
                va="center",
            )
            y_row -= 0.135

        # Footer
        fig.text(
            0.035,
            0.022,
            (
                "Project Apex: Quant Edition  |  Phase 1 Synthetic Exhibit 0 Template  |  "
                "50 Paths × 1,500 Sessions (Synthetic GBM Random Walk, seed=42)"
            ),
            fontsize=8.2,
            color=TEXT_MUTED,
            ha="left",
            va="bottom",
        )
        fig.text(
            0.965,
            0.022,
            f"EXHIBIT0_SAMPLE_ONLY = {result.spec.sample_only}  |  REAL_NVDA_ALLOWED_FROM = Phase {result.spec.real_nvda_allowed_from_phase}",
            fontsize=8.2,
            color=TEXT_MUTED,
            ha="right",
            va="bottom",
        )

        # Keep unused import references clean
        _ = (Line2D, Patch)

        fig.savefig(png_out, dpi=dpi, facecolor=DARK_BG)
        fig.savefig(pdf_out, facecolor=DARK_BG)
    finally:
        plt.close(fig)

    return png_out, pdf_out


def file_sha256(path: str | Path) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Exhibit 0 synthetic walk-forward protocol and render Panel 01."
    )
    parser.add_argument(
        "--png",
        type=Path,
        default=Path("outputs/phase1/panel_01_template_synthetic.png"),
        help="Output PNG path",
    )
    parser.add_argument(
        "--pdf",
        type=Path,
        default=Path("outputs/phase1/panel_01_template_synthetic.pdf"),
        help="Output PDF path",
    )
    parser.add_argument("--refit-every", type=int, default=DEFAULT_REFIT_EVERY)
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args(argv)

    config = WalkForwardConfig(refit_every=args.refit_every)
    result = run_exhibit0_synthetic_protocol(config=config)
    png_out, pdf_out = render_panel_01_template(
        result, png_path=args.png, pdf_path=args.pdf, dpi=args.dpi
    )

    s = result.summary
    print(f"Paths: {s['n_paths']}, OOS/path: {s['n_oos_per_path']}")
    print(
        f"Conventional R2 median [IQR]: "
        f"Naive={s['r2_naive']['median']:.4f}, "
        f"OLS={s['r2_ols']['median']:.4f}, "
        f"RF={s['r2_rf']['median']:.4f}"
    )
    print(
        f"R2 vs Last Price median: "
        f"Naive={s['r2_vs_last_naive']['median']:.6f}, "
        f"OLS={s['r2_vs_last_ols']['median']:.4f}, "
        f"RF={s['r2_vs_last_rf']['median']:.4f}"
    )
    print(
        f"Audit record highs: {s['audit']['n_record_highs']} "
        f"(reversals={s['audit']['n_reversals']}, "
        f"RF<=P_t={s['audit']['rf_non_extrapolation_rate']:.4f}, "
        f"OLS>y_max={s['audit']['ols_above_train_max_rate']:.4f})"
    )
    print(f"PNG: {png_out} ({png_out.stat().st_size} bytes, sha256={file_sha256(png_out)})")
    print(f"PDF: {pdf_out} ({pdf_out.stat().st_size} bytes, sha256={file_sha256(pdf_out)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
