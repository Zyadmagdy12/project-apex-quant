"""Isolated market data acquisition, corporate-action audit, and vault freeze.

Downloads full sample histories (download_buffer_start through sample_end) for
SPY, TLT, NVDA, and ^VIX from Yahoo Finance using ``auto_adjust=False`` and
``actions=True``, enforces XNYS calendar completeness and corporate-action
reconciliation against ``protocol.lock.json``, stores full raw histories
exclusively inside ``vault_heldout/raw/``, exports warm-up slices
(<= warmup_end) for SPY, TLT, and ^VIX (never NVDA) to ``data/warmup/``,
writes metadata-only ``data/data_manifest.json``, and emits Split Gate
Artifact #1 ``reports/phase1/DATA_FREEZE_REPORT.md``.

Zero-peeking guarantee:
- Real NVDA prices/returns and 2018-2026 price/return values are never printed,
  logged, summarized, or plotted. Only file metadata, calendar/audit status,
  and corporate-action discrepancy magnitudes are emitted.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import yfinance as yf

from apex_quant.calendar_utils import xnys_sessions
from apex_quant.manifest import (
    MANIFEST_SCHEMA_VERSION,
    content_sha256,
    sha256_file,
    validate_data_manifest,
)
from apex_quant.protocol_loader import REPO_ROOT, ProtocolLock, load_protocol_lock

TICKERS: tuple[tuple[str, str, bool], ...] = (
    # (vendor_symbol, file_stem, export_to_warmup)
    ("SPY", "SPY", True),
    ("TLT", "TLT", True),
    ("NVDA", "NVDA", False),
    ("^VIX", "VIX", True),
)

PRICE_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Close", "Adj Close")
BASE_COLUMNS: tuple[str, ...] = (
    "Open",
    "High",
    "Low",
    "Close",
    "Adj Close",
    "Volume",
    "Dividends",
    "Stock Splits",
)


class DataFreezeError(RuntimeError):
    """Raised when market data fails XNYS completeness or corporate-action audit."""


@dataclass(frozen=True)
class CorpActionAuditResult:
    ticker: str
    sessions_checked: int
    dividend_events: int
    capital_gains_events: int
    split_events: int
    close_is_split_adjusted: bool
    max_abs_discrepancy: float
    max_discrepancy_date: str
    max_split_day_discrepancy: float | None
    tolerance: float
    passed: bool


@dataclass(frozen=True)
class MissingDataAuditResult:
    ticker: str
    expected_sessions: int
    raw_sessions: int
    aligned_sessions: int
    missing_sessions: tuple[str, ...]
    excluded_non_xnys_sessions: tuple[str, ...]
    nan_cells: int
    passed: bool
    exception_code: str


@dataclass(frozen=True)
class ArtifactMeta:
    path: str
    sha256: str
    bytes: int
    partition: str
    ticker: str
    row_count: int
    date_start: str
    date_end: str
    exception_code: str


def _fetch_single_ticker(
    symbol: str,
    start_date: str,
    end_exclusive: str,
    *,
    max_attempts: int = 5,
    timeout_sec: int = 30,
) -> pd.DataFrame:
    """Download one ticker from yfinance with deterministic retry backoff."""
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            df = yf.download(
                symbol,
                start=start_date,
                end=end_exclusive,
                auto_adjust=False,
                actions=True,
                progress=False,
                multi_level_index=False,
                threads=False,
                timeout=timeout_sec,
            )
            if df is not None and not df.empty:
                return df
            last_exc = DataFreezeError(f"{symbol}: yfinance returned empty DataFrame")
        except Exception as exc:  # pragma: no cover - network path
            last_exc = exc
        if attempt < max_attempts:
            time.sleep(2.0 * attempt)
    raise DataFreezeError(f"{symbol}: failed after {max_attempts} attempts: {last_exc}")


def _normalize_frame(
    raw_df: pd.DataFrame,
    symbol: str,
    start_date: date,
    end_date: date,
) -> pd.DataFrame:
    """Normalize index to tz-naive Date, filter [start_date, end_date], and order columns."""
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        if symbol in df.columns.get_level_values(-1):
            df = df.xs(symbol, axis=1, level=-1)
        else:
            df.columns = [str(c[0]) for c in df.columns]

    idx = pd.to_datetime(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    idx = idx.normalize()
    df.index = pd.DatetimeIndex(idx, name="Date")

    mask = (df.index.date >= start_date) & (df.index.date <= end_date)
    df = df.loc[mask].sort_index()

    if df.index.has_duplicates:
        dup_dates = sorted({d.date().isoformat() for d in df.index[df.index.duplicated()]})
        raise DataFreezeError(f"{symbol}: duplicate session dates returned: {dup_dates[:5]}")

    missing_cols = [c for c in BASE_COLUMNS if c not in df.columns]
    if missing_cols:
        raise DataFreezeError(f"{symbol}: missing required columns {missing_cols}")

    ordered_cols = list(BASE_COLUMNS)
    if "Capital Gains" in df.columns:
        ordered_cols.append("Capital Gains")
    df = df.loc[:, ordered_cols].copy()

    for col in ordered_cols:
        if col == "Volume":
            if df[col].isna().any():
                raise DataFreezeError(f"{symbol}: NaN detected in Volume column")
            df[col] = df[col].astype("int64")
        else:
            df[col] = df[col].astype("float64")
    return df


def _audit_and_align_missing_data(
    df: pd.DataFrame,
    symbol: str,
    expected_sessions: Sequence[date],
    *,
    allow_drop_non_xnys: bool = False,
) -> tuple[pd.DataFrame, MissingDataAuditResult]:
    """Enforce strict alignment to XNYS sessions and finite non-missing values."""
    raw_count = len(df)
    actual_dates = [ts.date() for ts in df.index]
    expected_set = set(expected_sessions)
    actual_set = set(actual_dates)

    missing = tuple(d.isoformat() for d in sorted(expected_set - actual_set))
    extra = tuple(d.isoformat() for d in sorted(actual_set - expected_set))

    if missing:
        raise DataFreezeError(
            f"MISSING_DATA_POLICY HARD_FAIL for {symbol}: "
            f"missing_xnys={len(missing)} sample={missing[:5]}"
        )

    if extra and not allow_drop_non_xnys:
        raise DataFreezeError(
            f"MISSING_DATA_POLICY HARD_FAIL for {symbol}: "
            f"extra_non_xnys={len(extra)} sample={extra[:5]}"
        )

    aligned_df = df.loc[[ts.date() in expected_set for ts in df.index]].copy()
    aligned_dates = [ts.date() for ts in aligned_df.index]
    if aligned_dates != list(expected_sessions):
        raise DataFreezeError(
            f"MISSING_DATA_POLICY HARD_FAIL for {symbol}: "
            f"post-alignment index does not match official XNYS schedule"
        )

    nan_cells = int(aligned_df.isna().sum().sum())
    invalid_price = False
    for col in PRICE_COLUMNS:
        vals = aligned_df[col].to_numpy(dtype=np.float64)
        if not np.all(np.isfinite(vals)) or np.any(vals <= 0.0):
            invalid_price = True
            break

    nonfinite_actions = not np.all(
        np.isfinite(aligned_df[["Dividends", "Stock Splits"]].to_numpy(dtype=np.float64))
    )
    negative_volume = bool((aligned_df["Volume"] < 0).any())

    passed = (
        not missing
        and nan_cells == 0
        and not invalid_price
        and not nonfinite_actions
        and not negative_volume
    )
    exception_code = (
        f"NON_XNYS_HOLIDAY_ROWS_EXCLUDED_{len(extra)}" if extra else "NONE"
    )
    result = MissingDataAuditResult(
        ticker=symbol,
        expected_sessions=len(expected_sessions),
        raw_sessions=raw_count,
        aligned_sessions=len(aligned_df),
        missing_sessions=missing,
        excluded_non_xnys_sessions=extra,
        nan_cells=nan_cells,
        passed=passed,
        exception_code=exception_code,
    )
    if not passed:
        raise DataFreezeError(
            f"MISSING_DATA_POLICY HARD_FAIL for {symbol}: "
            f"nan_cells={nan_cells}, invalid_price={invalid_price}, "
            f"nonfinite_actions={nonfinite_actions}, negative_volume={negative_volume}"
        )
    return aligned_df, result


def _audit_corporate_actions(
    df: pd.DataFrame,
    symbol: str,
    tol: float,
) -> CorpActionAuditResult:
    """Audit vendor split basis and reconcile Adj Close total-return relatives.

    In ``yfinance(auto_adjust=False, actions=True)``, Yahoo Finance returns
    ``Open``, ``High``, ``Low``, ``Close``, and ``Dividends`` ALREADY backward
    split-adjusted to current shares, while ``Stock Splits`` records the split
    factor on the ex-split session and ``Adj Close`` additionally applies the
    backward multiplicative dividend (and capital-gain) factor:
        f_t = 1 - (Dividends_t + Capital_Gains_t) / Close_{t-1}.
    Consequently, consecutive total-return relatives satisfy:
        Adj Close_t / Adj Close_{t-1} == Close_t / (Close_{t-1} - Dividends_t - Capital_Gains_t)
    without multiplying by ``Stock Splits``. Any failure of ``Close`` to be
    already split-adjusted would produce O(1) discrepancies on split ex-dates.
    """
    close = df["Close"].to_numpy(dtype=np.float64)
    adj_close = df["Adj Close"].to_numpy(dtype=np.float64)
    div = df["Dividends"].to_numpy(dtype=np.float64)
    splits = df["Stock Splits"].to_numpy(dtype=np.float64)
    cap_gains = (
        df["Capital Gains"].to_numpy(dtype=np.float64)
        if "Capital Gains" in df.columns
        else np.zeros(len(df), dtype=np.float64)
    )
    dates = [ts.date().isoformat() for ts in df.index]

    adj_rel = adj_close[1:] / adj_close[:-1]
    denom = close[:-1] - div[1:] - cap_gains[1:]
    if np.any(denom <= 0.0):
        bad_idx = int(np.where(denom <= 0.0)[0][0]) + 1
        raise DataFreezeError(
            f"CORP_ACTION HARD_FAIL for {symbol} on {dates[bad_idx]}: "
            f"non-positive adjusted prior close denominator"
        )
    reconstructed_rel = close[1:] / denom
    discrepancy = np.abs(adj_rel - reconstructed_rel)

    max_pos = int(np.argmax(discrepancy))
    max_disc = float(discrepancy[max_pos])
    max_date = dates[max_pos + 1]

    split_mask = splits[1:] != 0.0
    split_events = int(np.sum(splits != 0.0))
    max_split_disc = float(np.max(discrepancy[split_mask])) if np.any(split_mask) else None

    # Verify explicitly that Close is already split-adjusted: on split dates,
    # Close_t / Close_{t-1} (after div/cap-gain) matches Adj Close_t / Adj Close_{t-1}
    # without multiplying by Stock Splits (raw unadjusted Close would diverge by ~|1 - 1/split|).
    close_is_split_adjusted = max_disc <= tol and (
        max_split_disc is None or max_split_disc <= tol
    )

    div_events = int(np.sum(div != 0.0))
    cg_events = int(np.sum(cap_gains != 0.0))
    passed = max_disc <= tol

    if not passed:
        if split_mask[max_pos]:
            root_cause = "split-basis or split-ex-date mismatch against Adj Close relative"
        elif div[max_pos + 1] != 0.0 or cap_gains[max_pos + 1] != 0.0:
            root_cause = "dividend/capital-gain adjustment mismatch against Adj Close relative"
        else:
            root_cause = "unexpected Adj Close relative divergence on non-action session"
        raise DataFreezeError(
            f"CORP_ACTION HARD_FAIL for {symbol} on {max_date}: "
            f"max_abs_discrepancy={max_disc:.6e} exceeds tolerance={tol:.1e}; "
            f"root_cause={root_cause}"
        )

    return CorpActionAuditResult(
        ticker=symbol,
        sessions_checked=len(df) - 1,
        dividend_events=div_events,
        capital_gains_events=cg_events,
        split_events=split_events,
        close_is_split_adjusted=close_is_split_adjusted,
        max_abs_discrepancy=max_disc,
        max_discrepancy_date=max_date,
        max_split_day_discrepancy=max_split_disc,
        tolerance=tol,
        passed=passed,
    )


def _write_parquet_and_meta(
    df: pd.DataFrame,
    rel_path: str,
    partition: str,
    ticker: str,
    repo_root: Path,
    exception_code: str = "NONE",
) -> ArtifactMeta:
    full_path = repo_root / rel_path
    full_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(full_path, engine="pyarrow", compression="snappy", index=True)
    return ArtifactMeta(
        path=rel_path,
        sha256=sha256_file(full_path),
        bytes=full_path.stat().st_size,
        partition=partition,
        ticker=ticker,
        row_count=int(len(df)),
        date_start=df.index.min().date().isoformat(),
        date_end=df.index.max().date().isoformat(),
        exception_code=exception_code,
    )


def _render_freeze_report(
    *,
    lock: ProtocolLock,
    req_lock_sha256: str,
    retrieved_at_utc: str,
    manifest_content_sha256: str,
    manifest_file_sha256: str,
    adjustment_settings: str,
    price_provenance: str,
    expected_session_count: int,
    expected_warmup_count: int,
    missing_audits: Sequence[MissingDataAuditResult],
    corp_audits: Sequence[CorpActionAuditResult],
    artifacts: Sequence[ArtifactMeta],
) -> str:
    """Build Split Gate Artifact #1 (metadata & audit report only; zero leaks)."""
    lines: list[str] = [
        "# Phase 1 Split Gate Artifact #1 — Data Freeze & Corporate-Action Audit Report",
        "",
        "Generated by `scripts/fetch_and_vault_isolated.py`. Contains **only** freeze metadata, SHA-256 checksums, calendar alignment counts, and corporate-action discrepancy magnitudes.",
        "Zero real NVDA metrics/plots and zero 2018-2026 price/return values or previews appear in this report.",
        "",
        "## 1. Freeze Metadata & Reproducibility Anchors",
        "",
        f"- **Project:** {lock.get('project')}",
        f"- **Protocol Lock (`protocol.lock.json`) SHA-256:** `{lock.sha256}`",
        f"- **Requirements Lock (`requirements.lock`) SHA-256:** `{req_lock_sha256}`",
        f"- **Manifest (`data/data_manifest.json`) Content SHA-256 (runtime timestamps excluded):** `{manifest_content_sha256}`",
        f"- **Manifest (`data/data_manifest.json`) File Bytes SHA-256:** `{manifest_file_sha256}`",
        f"- **Retrieval UTC Timestamp:** `{retrieved_at_utc}`",
        f"- **Exchange Calendar:** `{lock.get('calendar.exchange')}` (`{lock.get('calendar.download_buffer_start')}` through `{lock.get('calendar.sample_end')}` inclusive = `{expected_session_count}` official sessions)",
        f"- **Warm-Up Cutoff (`calendar.warmup_end`):** `{lock.get('calendar.warmup_end')}` (core warm-up `2015-01-02..2017-12-29` = `{expected_warmup_count}` sessions; with 63-session feature buffer from `2014-09-01` = `840` sessions)",
        f"- **Exceptional Mourning Closures Verified Absent:** `{', '.join(lock.get('calendar.exceptional_closures'))}`",
        "",
        "## 2. Vendor Provenance & Split-Basis Verification",
        "",
        f"- **Price Provenance Classification:** `{price_provenance}` (NOT `vendor_vintage`)",
        f"- **Adjustment Settings:** `{adjustment_settings}`",
        "- **Provenance Distinction (`reconstructed_adj_close` vs `vendor_vintage`):**",
        "  - Yahoo Finance (`yfinance`) equity/ETF series are **`reconstructed_adj_close`**: retroactively back-adjusted price and action series reconstructed as of the retrieval timestamp above rather than immutable historical point-in-time vendor snapshots (`vendor_vintage`).",
        "  - True historical point-in-time vintage handling (`vendor_vintage`) applies separately to ALFRED macro releases (`DTB3`, `T10Y2Y`) in Phase 1C.",
        "- **Vendor Split Basis in `yfinance(auto_adjust=False, actions=True)`:**",
        "  - **`Close` (along with `Open`, `High`, `Low`, and `Dividends`) is ALREADY backward split-adjusted** to current share units across the full history; `Stock Splits` records the split factor on each ex-split session without leaving an unadjusted price jump in `Close`.",
        "  - **`Adj Close`** applies Yahoo Finance's backward multiplicative dividend (and capital-gain) factor `f_t = 1 - (Dividends_t + CapitalGains_t) / Close_{t-1}` to sessions strictly before ex-date `t`.",
        "  - Therefore, consecutive total-return relatives satisfy `Adj Close_t / Adj Close_{t-1} == Close_t / (Close_{t-1} - Dividends_t - CapitalGains_t)` without multiplying by `Stock Splits`.",
        "  - *Phase 2 Accounting Note:* Downstream share-count audits using `Close` operate on split-adjusted share units unless converted back to as-traded historical shares via forward cumulative split factors.",
        "",
        "## 3. Missing-Data Policy Audit (`XNYS`, No Silent Imputation)",
        "",
        f"- **ETF Policy (`missing_data_policy.etf_ohlcv_missing_on_xnys`):** `{lock.get('missing_data_policy.etf_ohlcv_missing_on_xnys')}`",
        f"- **VIX Policy (`missing_data_policy.vix_missing_on_xnys`):** `{lock.get('missing_data_policy.vix_missing_on_xnys')}`",
        "",
        "| Ticker | Expected XNYS Sessions | Raw Vendor Rows | Aligned XNYS Sessions | Missing XNYS | Non-XNYS Excluded | NaN Cells | Exception Code | Status |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |",
    ]

    for m in missing_audits:
        lines.append(
            f"| `{m.ticker}` | {m.expected_sessions} | {m.raw_sessions} | "
            f"{m.aligned_sessions} | {len(m.missing_sessions)} | "
            f"{len(m.excluded_non_xnys_sessions)} | {m.nan_cells} | "
            f"`{m.exception_code}` | {'PASS' if m.passed else 'FAIL'} |"
        )
    for m in missing_audits:
        if m.excluded_non_xnys_sessions:
            excluded_str = ", ".join(f"`{d}`" for d in m.excluded_non_xnys_sessions)
            lines.append("")
            lines.append(
                f"- **{m.ticker} Non-XNYS Exclusion Detail:** Vendor returned {len(m.excluded_non_xnys_sessions)} quote(s) on official XNYS market holidays ({excluded_str}); zero XNYS sessions were missing (zero forward-fill), and non-XNYS rows were excluded to maintain strict 1:1 XNYS calendar alignment (`exception_code={m.exception_code}`)."
            )

    lines.extend(
        [
            "",
            "## 4. Corporate-Action Reconciliation Audit (`SPY`, `TLT`, `NVDA`)",
            "",
            f"- **Tolerance (`missing_data_policy.corporate_action_mismatch_tol`):** `{lock.get('missing_data_policy.corporate_action_mismatch_tol')}` (`{lock.get('missing_data_policy.corporate_action_exceed_tol')}` if exceeded)",
            "- **Reconciliation Check:** `|Adj_Rel_t - Close_t / (Close_{t-1} - Dividends_t - CapitalGains_t)|` across every consecutive XNYS session `2014-09-02..2026-11-30`.",
            "",
            "| Ticker | Transitions Audited | Dividend Events | Split Events | Close Already Split-Adjusted | Max Abs Discrepancy | Max Discrepancy Session | Split-Day Max Discrepancy | Status |",
            "| :--- | ---: | ---: | ---: | :---: | ---: | :--- | ---: | :--- |",
        ]
    )

    for c in corp_audits:
        split_disc_str = (
            f"{c.max_split_day_discrepancy:.3e}"
            if c.max_split_day_discrepancy is not None
            else "N/A (0 splits)"
        )
        lines.append(
            f"| `{c.ticker}` | {c.sessions_checked} | {c.dividend_events} | {c.split_events} | "
            f"{'YES' if c.close_is_split_adjusted else 'NO'} | {c.max_abs_discrepancy:.3e} | "
            f"`{c.max_discrepancy_date}` | {split_disc_str} | "
            f"{'PASS' if c.passed else 'FAIL'} |"
        )

    lines.extend(
        [
            "",
            "## 5. Frozen Artifacts Inventory (`vault_heldout/raw/` & `data/warmup/`)",
            "",
            "| Partition | Ticker | Path | Rows | Date Start | Date End | Bytes | SHA-256 | Exception |",
            "| :--- | :--- | :--- | ---: | :--- | :--- | ---: | :--- | :--- |",
        ]
    )

    for a in artifacts:
        lines.append(
            f"| `{a.partition}` | `{a.ticker}` | `{a.path}` | {a.row_count} | "
            f"`{a.date_start}` | `{a.date_end}` | {a.bytes} | `{a.sha256}` | `{a.exception_code}` |"
        )

    lines.extend(
        [
            "",
            "## 6. Isolation & Zero-Peeking Attestation",
            "",
            "- All `2018-2026` market histories (`SPY`, `TLT`, `NVDA`, `^VIX`) reside exclusively inside `vault_heldout/raw/` (gitignored except `vault_heldout/README_VAULT_POLICY.md`).",
            "- Only warm-up slices (`<= 2017-12-29`) for `SPY`, `TLT`, and `^VIX` were exported to `data/warmup/` (`VIX_warmup.parquet` for `^VIX`).",
            "- Real `NVDA` was **not** exported to `data/warmup/`; zero real NVDA metrics, plots, or 2018-2026 price/return statistics were computed, logged, or stored outside `vault_heldout/`.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> int:
    lock = load_protocol_lock()
    req_lock_path = REPO_ROOT / "requirements.lock"
    if not req_lock_path.is_file():
        raise DataFreezeError(f"requirements.lock not found at {req_lock_path}")
    req_lock_sha256 = sha256_file(req_lock_path)

    buf_start_str = str(lock.get("calendar.download_buffer_start"))
    sample_end_str = str(lock.get("calendar.sample_end"))
    warmup_start_str = str(lock.get("calendar.warmup_start"))
    warmup_end_str = str(lock.get("calendar.warmup_end"))
    expected_warmup_count = int(lock.get("calendar.expected_warmup_sessions"))
    vault_dir_rel = str(lock.get("isolation_and_audit.heldout_vault_dir"))
    corp_tol = float(lock.get("missing_data_policy.corporate_action_mismatch_tol"))

    buf_start_dt = date.fromisoformat(buf_start_str)
    sample_end_dt = date.fromisoformat(sample_end_str)
    warmup_end_dt = date.fromisoformat(warmup_end_str)
    yf_end_exclusive = (sample_end_dt + timedelta(days=1)).isoformat()

    expected_sessions = xnys_sessions(buf_start_str, sample_end_str)
    closures = {date.fromisoformat(d) for d in lock.get("calendar.exceptional_closures")}
    if any(c in expected_sessions for c in closures):
        raise DataFreezeError("Exceptional closure date unexpectedly present in XNYS schedule")

    warmup_core_count = sum(
        1 for d in expected_sessions if warmup_start_str <= d.isoformat() <= warmup_end_str
    )
    if warmup_core_count != expected_warmup_count:
        raise DataFreezeError(
            f"XNYS warmup count mismatch: got {warmup_core_count}, expected {expected_warmup_count}"
        )

    retrieved_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    frames: dict[str, pd.DataFrame] = {}
    missing_audits: list[MissingDataAuditResult] = []
    missing_audit_by_symbol: dict[str, MissingDataAuditResult] = {}
    corp_audits: list[CorpActionAuditResult] = []

    for symbol, _stem, _export_wu in TICKERS:
        raw_df = _fetch_single_ticker(symbol, buf_start_str, yf_end_exclusive)
        norm_df = _normalize_frame(raw_df, symbol, buf_start_dt, sample_end_dt)
        aligned_df, m_audit = _audit_and_align_missing_data(
            norm_df,
            symbol,
            expected_sessions,
            allow_drop_non_xnys=(symbol == "^VIX"),
        )
        missing_audits.append(m_audit)
        missing_audit_by_symbol[symbol] = m_audit
        if symbol != "^VIX":
            c_audit = _audit_corporate_actions(aligned_df, symbol, corp_tol)
            corp_audits.append(c_audit)
        frames[symbol] = aligned_df

    artifacts: list[ArtifactMeta] = []
    for symbol, stem, export_wu in TICKERS:
        full_df = frames[symbol]
        m_audit = missing_audit_by_symbol[symbol]
        vault_rel = f"{vault_dir_rel}/raw/{stem}.parquet"
        artifacts.append(
            _write_parquet_and_meta(
                full_df,
                vault_rel,
                "vault_heldout",
                symbol,
                REPO_ROOT,
                exception_code=m_audit.exception_code,
            )
        )
        if export_wu:
            wu_df = full_df.loc[full_df.index.date <= warmup_end_dt].copy()
            if wu_df.empty or wu_df.index.max().date() > warmup_end_dt:
                raise DataFreezeError(f"{symbol}: invalid warm-up slice bounds")
            wu_rel = f"data/warmup/{stem}_warmup.parquet"
            wu_excluded = [
                d for d in m_audit.excluded_non_xnys_sessions if d <= warmup_end_str
            ]
            wu_exc_code = (
                f"NON_XNYS_HOLIDAY_ROWS_EXCLUDED_{len(wu_excluded)}"
                if wu_excluded
                else "NONE"
            )
            artifacts.append(
                _write_parquet_and_meta(
                    wu_df,
                    wu_rel,
                    "warmup",
                    symbol,
                    REPO_ROOT,
                    exception_code=wu_exc_code,
                )
            )

    artifacts_sorted = sorted(artifacts, key=lambda a: (a.partition, a.path))
    adjustment_settings = (
        "yfinance(auto_adjust=False, actions=True); "
        "Close/Open/High/Low/Dividends vendor split-adjusted; "
        "Adj Close backward split + multiplicative dividend factor (1 - Div_t / Close_{t-1})"
    )
    price_provenance = "reconstructed_adj_close"

    manifest_obj = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "project": lock.get("project"),
        "protocol_lock_sha256": lock.sha256,
        "requirements_lock_sha256": req_lock_sha256,
        "adjustment_settings": adjustment_settings,
        "price_provenance": price_provenance,
        "retrieved_at_utc": retrieved_at_utc,
        "files": [
            {
                "path": a.path,
                "sha256": a.sha256,
                "bytes": a.bytes,
                "partition": a.partition,
                "ticker": a.ticker,
                "row_count": a.row_count,
                "date_start": a.date_start,
                "date_end": a.date_end,
                "exception_code": a.exception_code,
            }
            for a in artifacts_sorted
        ],
    }
    validate_data_manifest(manifest_obj)

    manifest_path = REPO_ROOT / "data" / "data_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_text = json.dumps(manifest_obj, indent=2, ensure_ascii=True) + "\n"
    manifest_path.write_bytes(manifest_text.encode("utf-8"))

    reloaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_data_manifest(reloaded_manifest)
    manifest_content_digest = content_sha256(reloaded_manifest)
    manifest_file_digest = sha256_file(manifest_path)

    report_md = _render_freeze_report(
        lock=lock,
        req_lock_sha256=req_lock_sha256,
        retrieved_at_utc=retrieved_at_utc,
        manifest_content_sha256=manifest_content_digest,
        manifest_file_sha256=manifest_file_digest,
        adjustment_settings=adjustment_settings,
        price_provenance=price_provenance,
        expected_session_count=len(expected_sessions),
        expected_warmup_count=expected_warmup_count,
        missing_audits=missing_audits,
        corp_audits=corp_audits,
        artifacts=artifacts_sorted,
    )
    report_path = REPO_ROOT / "reports" / "phase1" / "DATA_FREEZE_REPORT.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_bytes(report_md.encode("utf-8"))

    print(f"retrieved_at_utc={retrieved_at_utc}")
    print(f"xnys_expected_sessions={len(expected_sessions)}")
    print(f"manifest_content_sha256={manifest_content_digest}")
    print(f"manifest_file_sha256={manifest_file_digest}")
    for m in missing_audits:
        print(
            f"missing_data_audit ticker={m.ticker} status={'PASS' if m.passed else 'FAIL'} "
            f"raw_rows={m.raw_sessions} aligned_xnys={m.aligned_sessions} "
            f"missing={len(m.missing_sessions)} excluded_non_xnys={list(m.excluded_non_xnys_sessions)} "
            f"exception={m.exception_code}"
        )
    for c in corp_audits:
        print(
            f"corp_action_audit ticker={c.ticker} status={'PASS' if c.passed else 'FAIL'} "
            f"split_adjusted_close={c.close_is_split_adjusted} "
            f"max_abs_discrepancy={c.max_abs_discrepancy:.3e} date={c.max_discrepancy_date}"
        )
    for a in artifacts_sorted:
        print(
            f"artifact partition={a.partition} ticker={a.ticker} path={a.path} "
            f"rows={a.row_count} range={a.date_start}..{a.date_end} "
            f"bytes={a.bytes} sha256={a.sha256} exception={a.exception_code}"
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except DataFreezeError as exc:
        print(f"HARD_FAIL: {exc}", file=sys.stderr)
        raise SystemExit(1)
