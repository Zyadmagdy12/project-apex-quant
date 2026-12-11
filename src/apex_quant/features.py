"""Zero-leakage 17:00 ET feature matrix and warm-up export pipeline.

All features at session ``t`` depend strictly on information available at or before
session ``t`` 17:00 America/New_York close. ALFRED ``DTB3`` and ``T10Y2Y`` frames are
already point-in-time joined via ``NYSE(t-2)`` on both ``observation_date`` and
``vintage_date`` and are consumed as-is without any additional lag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd

from .accounting import _normalize_market_frame, build_drifting_sleeve_series
from .isolation import dev_read_parquet
from .protocol_loader import REPO_ROOT, ProtocolLock, load_protocol_lock

DEFAULT_WARMUP_DIR = REPO_ROOT / "data" / "warmup"
DEFAULT_WARMUP_FEATURES_PATH = DEFAULT_WARMUP_DIR / "features_warmup.parquet"
TRADING_DAYS_PER_YEAR = 252.0
_GK_COEFF = 2.0 * math.log(2.0) - 1.0

FEATURE_COLUMNS: tuple[str, ...] = (
    # Common 60/40 reference sleeve realized variance, semi-variance, vol, and drawdowns
    "sleeve_rv_1d",
    "sleeve_rv_5d",
    "sleeve_rv_21d",
    "sleeve_rv_63d",
    "sleeve_downside_semivar_21d",
    "sleeve_rvol_5d",
    "sleeve_rvol_21d",
    "sleeve_rvol_63d",
    "sleeve_drawdown_5d",
    "sleeve_drawdown_21d",
    "sleeve_drawdown_63d",
    # Component asset realized vol, realized variance, and Garman-Klass range variance
    "spy_rvol_5d",
    "spy_rvol_21d",
    "spy_rvol_63d",
    "tlt_rvol_5d",
    "tlt_rvol_21d",
    "tlt_rvol_63d",
    "spy_rv_5d",
    "spy_rv_21d",
    "tlt_rv_5d",
    "tlt_rv_21d",
    "spy_gk_var_5d",
    "spy_gk_var_21d",
    "tlt_gk_var_5d",
    "tlt_gk_var_21d",
    # Cross-asset SPY-TLT rolling correlation and relative momentum
    "spy_tlt_corr_21d",
    "spy_tlt_corr_63d",
    "spy_tlt_rel_mom_5d",
    "spy_tlt_rel_mom_21d",
    "spy_tlt_rel_mom_63d",
    # Market implied volatility (^VIX) and variance risk premium spread
    "vix_close",
    "vix_chg_5d",
    "vix_chg_21d",
    "vix_ratio_5d_21d",
    "vix_vrp_21d",
    # Already-PIT-joined ALFRED macro rates (consumed as-is; zero extra lag)
    "dtb3_level",
    "dtb3_chg_5d",
    "dtb3_chg_21d",
    "t10y2y_level",
    "t10y2y_chg_5d",
    "t10y2y_chg_21d",
)

LABEL_AND_META_COLUMNS: tuple[str, ...] = (
    "sleeve_ref_return_1d",
    "entry_moc_date",
    "exit_maturity_date",
    "y_t",
    "label_is_mature",
)


@dataclass(frozen=True)
class FeatureConfig:
    """Protocol-locked feature and warm-up bounds from ``protocol.lock.json``."""

    decision_timestamp_et: str
    timezone: str
    warmup_start: str
    warmup_end: str
    expected_warmup_sessions: int
    hold_sessions: int
    sleeve_weight_spy: float
    sleeve_weight_tlt: float
    macro_series: tuple[str, ...]
    pit_lag_sessions: int


def load_feature_config(lock: ProtocolLock | None = None) -> FeatureConfig:
    """Load feature cutoffs and warm-up bounds strictly via ``load_protocol_lock()``."""
    resolved = lock if lock is not None else load_protocol_lock()
    weights = resolved.get("clock_and_label.sleeve_reset_weights")
    return FeatureConfig(
        decision_timestamp_et=str(resolved.get("clock_and_label.signal_cutoff_et")),
        timezone=str(resolved.get("clock_and_label.timezone")),
        warmup_start=str(resolved.get("calendar.warmup_start")),
        warmup_end=str(resolved.get("calendar.warmup_end")),
        expected_warmup_sessions=int(resolved.get("calendar.expected_warmup_sessions")),
        hold_sessions=int(resolved.get("clock_and_label.hold_sessions")),
        sleeve_weight_spy=float(weights["SPY"]),
        sleeve_weight_tlt=float(weights["TLT"]),
        macro_series=tuple(str(s) for s in resolved.get("cash_and_macro.series")),
        pit_lag_sessions=int(resolved.get("cash_and_macro.pit_lag_sessions")),
    )


def _garman_klass_daily_var(df: pd.DataFrame, asset: str) -> pd.Series:
    """Causal same-session Garman-Klass range variance (strictly as a feature)."""
    for col in ("Open", "High", "Low", "Close"):
        if col not in df.columns:
            raise ValueError(f"{asset} missing required OHLC column {col!r}")
    o = df["Open"].astype(float)
    h = df["High"].astype(float)
    l = df["Low"].astype(float)
    c = df["Close"].astype(float)
    if (
        o.isna().any()
        or h.isna().any()
        or l.isna().any()
        or c.isna().any()
        or (o <= 0.0).any()
        or (h <= 0.0).any()
        or (l <= 0.0).any()
        or (c <= 0.0).any()
        or (h < l).any()
    ):
        raise ValueError(f"{asset} contains missing, non-positive, or inverted OHLC values")
    log_hl = np.log(h / l)
    log_co = np.log(c / o)
    gk = 0.5 * (log_hl ** 2) - _GK_COEFF * (log_co ** 2)
    return gk.clip(lower=0.0)


def _extract_macro_series(df: pd.DataFrame, name: str, expected_index: pd.Index) -> pd.Series:
    """Extract already-PIT-joined macro ``value`` aligned strictly to ``expected_index``."""
    norm = _normalize_market_frame(df, name)
    if not norm.index.equals(expected_index):
        raise ValueError(f"{name} session_date index does not match SPY/TLT index")
    col = "value" if "value" in norm.columns else (name if name in norm.columns else None)
    if col is None:
        raise ValueError(f"{name} frame missing 'value' column")
    s = norm[col].astype(float)
    if s.isna().any() or not np.all(np.isfinite(s.to_numpy(dtype=float))):
        raise ValueError(f"{name} contains missing or non-finite values")
    return s


def build_feature_matrix(
    spy_df: pd.DataFrame,
    tlt_df: pd.DataFrame,
    vix_df: pd.DataFrame,
    dtb3_df: pd.DataFrame,
    t10y2y_df: pd.DataFrame,
    *,
    include_labels: bool = True,
    drop_burnin_nans: bool = False,
    lock: ProtocolLock | None = None,
) -> pd.DataFrame:
    """Construct the strictly causal 17:00 ET feature matrix (and optional drifting labels).

    All features at session ``t`` use only market prices/returns up to session ``t`` close,
    same-day ``^VIX`` close (16:15 ET < 17:00 ET), and already-PIT-joined ``DTB3`` /
    ``T10Y2Y`` values at session ``t`` (zero additional lag).
    """
    cfg = load_feature_config(lock)
    if cfg.decision_timestamp_et != "17:00":
        raise ValueError(f"Unexpected decision_timestamp_et: {cfg.decision_timestamp_et!r}")

    spy = _normalize_market_frame(spy_df, "SPY")
    tlt = _normalize_market_frame(tlt_df, "TLT")
    vix = _normalize_market_frame(vix_df, "VIX")
    if not (spy.index.equals(tlt.index) and spy.index.equals(vix.index)):
        raise ValueError("SPY, TLT, and VIX frames must share identical sorted session_date indices")

    if "Close" not in vix.columns:
        raise ValueError("VIX frame missing required 'Close' column")
    vix_close = vix["Close"].astype(float)
    if vix_close.isna().any() or not np.all(np.isfinite(vix_close.to_numpy(dtype=float))) or (vix_close <= 0.0).any():
        raise ValueError("VIX Close contains missing, non-finite, or non-positive values (no silent ffill)")

    dtb3_val = _extract_macro_series(dtb3_df, "DTB3", spy.index)
    t10y2y_val = _extract_macro_series(t10y2y_df, "T10Y2Y", spy.index)

    sleeve = build_drifting_sleeve_series(spy, tlt, lock=lock)
    r_spy = sleeve["spy_total_return"]
    r_tlt = sleeve["tlt_total_return"]
    r_p = sleeve["sleeve_ref_return_1d"]

    log_spy = np.log1p(r_spy)
    log_tlt = np.log1p(r_tlt)
    log_p = np.log1p(r_p)

    # Strictly causal cumulative wealth index for rolling drawdowns.
    w_p = (1.0 + r_p.fillna(0.0)).cumprod()

    spy_gk = _garman_klass_daily_var(spy, "SPY")
    tlt_gk = _garman_klass_daily_var(tlt, "TLT")

    ann_scale = math.sqrt(TRADING_DAYS_PER_YEAR)
    spy_rvol_21d = np.sqrt((log_spy ** 2).rolling(21, min_periods=21).mean()) * ann_scale

    feats = pd.DataFrame(index=spy.index)
    # 60/40 reference sleeve variance, semi-variance, realized vol, drawdowns
    feats["sleeve_rv_1d"] = r_p ** 2
    feats["sleeve_rv_5d"] = (r_p ** 2).rolling(5, min_periods=5).mean()
    feats["sleeve_rv_21d"] = (r_p ** 2).rolling(21, min_periods=21).mean()
    feats["sleeve_rv_63d"] = (r_p ** 2).rolling(63, min_periods=63).mean()
    feats["sleeve_downside_semivar_21d"] = (r_p.clip(upper=0.0) ** 2).rolling(21, min_periods=21).mean()
    feats["sleeve_rvol_5d"] = np.sqrt((log_p ** 2).rolling(5, min_periods=5).mean()) * ann_scale
    feats["sleeve_rvol_21d"] = np.sqrt((log_p ** 2).rolling(21, min_periods=21).mean()) * ann_scale
    feats["sleeve_rvol_63d"] = np.sqrt((log_p ** 2).rolling(63, min_periods=63).mean()) * ann_scale
    feats["sleeve_drawdown_5d"] = w_p / w_p.rolling(5, min_periods=5).max() - 1.0
    feats["sleeve_drawdown_21d"] = w_p / w_p.rolling(21, min_periods=21).max() - 1.0
    feats["sleeve_drawdown_63d"] = w_p / w_p.rolling(63, min_periods=63).max() - 1.0

    # Component realized vol, realized variance, Garman-Klass range variance
    feats["spy_rvol_5d"] = np.sqrt((log_spy ** 2).rolling(5, min_periods=5).mean()) * ann_scale
    feats["spy_rvol_21d"] = spy_rvol_21d
    feats["spy_rvol_63d"] = np.sqrt((log_spy ** 2).rolling(63, min_periods=63).mean()) * ann_scale
    feats["tlt_rvol_5d"] = np.sqrt((log_tlt ** 2).rolling(5, min_periods=5).mean()) * ann_scale
    feats["tlt_rvol_21d"] = np.sqrt((log_tlt ** 2).rolling(21, min_periods=21).mean()) * ann_scale
    feats["tlt_rvol_63d"] = np.sqrt((log_tlt ** 2).rolling(63, min_periods=63).mean()) * ann_scale
    feats["spy_rv_5d"] = (r_spy ** 2).rolling(5, min_periods=5).mean()
    feats["spy_rv_21d"] = (r_spy ** 2).rolling(21, min_periods=21).mean()
    feats["tlt_rv_5d"] = (r_tlt ** 2).rolling(5, min_periods=5).mean()
    feats["tlt_rv_21d"] = (r_tlt ** 2).rolling(21, min_periods=21).mean()
    feats["spy_gk_var_5d"] = spy_gk.rolling(5, min_periods=5).mean()
    feats["spy_gk_var_21d"] = spy_gk.rolling(21, min_periods=21).mean()
    feats["tlt_gk_var_5d"] = tlt_gk.rolling(5, min_periods=5).mean()
    feats["tlt_gk_var_21d"] = tlt_gk.rolling(21, min_periods=21).mean()

    # Cross-asset correlation and relative momentum (SPY minus TLT cumulative total return)
    feats["spy_tlt_corr_21d"] = r_spy.rolling(21, min_periods=21).corr(r_tlt)
    feats["spy_tlt_corr_63d"] = r_spy.rolling(63, min_periods=63).corr(r_tlt)
    feats["spy_tlt_rel_mom_5d"] = np.expm1(log_spy.rolling(5, min_periods=5).sum()) - np.expm1(
        log_tlt.rolling(5, min_periods=5).sum()
    )
    feats["spy_tlt_rel_mom_21d"] = np.expm1(log_spy.rolling(21, min_periods=21).sum()) - np.expm1(
        log_tlt.rolling(21, min_periods=21).sum()
    )
    feats["spy_tlt_rel_mom_63d"] = np.expm1(log_spy.rolling(63, min_periods=63).sum()) - np.expm1(
        log_tlt.rolling(63, min_periods=63).sum()
    )

    # VIX level, changes, term ratio, and annualized variance risk premium spread
    feats["vix_close"] = vix_close
    feats["vix_chg_5d"] = vix_close - vix_close.shift(5)
    feats["vix_chg_21d"] = vix_close - vix_close.shift(21)
    feats["vix_ratio_5d_21d"] = (
        vix_close.rolling(5, min_periods=5).mean() / vix_close.rolling(21, min_periods=21).mean()
    )
    feats["vix_vrp_21d"] = (vix_close / 100.0) - spy_rvol_21d

    # Already-PIT-joined ALFRED macro rates (ZERO extra shift/lag)
    feats["dtb3_level"] = dtb3_val
    feats["dtb3_chg_5d"] = dtb3_val - dtb3_val.shift(5)
    feats["dtb3_chg_21d"] = dtb3_val - dtb3_val.shift(21)
    feats["t10y2y_level"] = t10y2y_val
    feats["t10y2y_chg_5d"] = t10y2y_val - t10y2y_val.shift(5)
    feats["t10y2y_chg_21d"] = t10y2y_val - t10y2y_val.shift(21)

    feats = feats.loc[:, list(FEATURE_COLUMNS)]
    if include_labels:
        for col in LABEL_AND_META_COLUMNS:
            feats[col] = sleeve[col]

    if drop_burnin_nans:
        feats = feats.dropna(subset=list(FEATURE_COLUMNS))

    return feats


def load_warmup_inputs(
    warmup_dir: str | Path = DEFAULT_WARMUP_DIR,
    *,
    env: str | Mapping[str, str] | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    """Load the 5 warm-up parquet inputs strictly via ``dev_read_parquet``."""
    base = Path(warmup_dir)
    files = {
        "SPY": base / "SPY_warmup.parquet",
        "TLT": base / "TLT_warmup.parquet",
        "VIX": base / "VIX_warmup.parquet",
        "DTB3": base / "DTB3_warmup.parquet",
        "T10Y2Y": base / "T10Y2Y_warmup.parquet",
    }
    return {k: dev_read_parquet(p, env=env, repo_root=repo_root) for k, p in files.items()}


def export_warmup_features(
    output_path: str | Path = DEFAULT_WARMUP_FEATURES_PATH,
    *,
    warmup_dir: str | Path = DEFAULT_WARMUP_DIR,
    env: str | Mapping[str, str] | None = None,
    repo_root: str | Path | None = None,
    lock: ProtocolLock | None = None,
) -> pd.DataFrame:
    """Build and export the 755-session warm-up feature + label matrix to Parquet.

    Reads strictly from ``data/warmup/*.parquet`` via ``dev_read_parquet``, drops initial
    burn-in buffer rows cleanly while preserving all 755 core warm-up sessions
    (``2015-01-02..2017-12-29``), enforces ``max_date <= warmup_end`` and zero NaNs
    across all feature columns, and writes ``data/warmup/features_warmup.parquet``.
    """
    cfg = load_feature_config(lock)
    inputs = load_warmup_inputs(warmup_dir=warmup_dir, env=env, repo_root=repo_root)
    full = build_feature_matrix(
        spy_df=inputs["SPY"],
        tlt_df=inputs["TLT"],
        vix_df=inputs["VIX"],
        dtb3_df=inputs["DTB3"],
        t10y2y_df=inputs["T10Y2Y"],
        include_labels=True,
        drop_burnin_nans=True,
        lock=lock,
    )

    core = full.loc[(full.index >= cfg.warmup_start) & (full.index <= cfg.warmup_end)].copy()
    if len(core) != cfg.expected_warmup_sessions:
        raise RuntimeError(
            f"Core warm-up row count {len(core)} != expected {cfg.expected_warmup_sessions} "
            f"({cfg.warmup_start}..{cfg.warmup_end})"
        )
    if core.index.min() != cfg.warmup_start or core.index.max() != cfg.warmup_end:
        raise RuntimeError(
            f"Core warm-up date span {core.index.min()}..{core.index.max()} != {cfg.warmup_start}..{cfg.warmup_end}"
        )

    feat_nans = int(core.loc[:, list(FEATURE_COLUMNS)].isna().sum().sum())
    if feat_nans != 0:
        raise RuntimeError(f"Core warm-up features contain {feat_nans} unexpected NaNs")

    mature = core.loc[core["label_is_mature"]]
    if mature["y_t"].isna().any() or (mature["y_t"] < 0.0).any():
        raise RuntimeError("Mature warm-up labels contain NaN or negative values")
    if mature["exit_maturity_date"].max() > cfg.warmup_end:
        raise RuntimeError("Mature warm-up label exit_maturity_date exceeded warmup_end")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    core.to_parquet(out, compression="snappy")
    return core
