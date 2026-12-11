"""Genuine point-in-time ALFRED vintage ingestion and XNYS t-2 as-of join.

All series names, lag units, lag session counts, and date boundaries are loaded
strictly from ``protocol.lock.json`` via :func:`load_protocol_lock`.

Protocol rule:
    For every official XNYS session ``t``, let ``cutoff = NYSE(t - 2)`` (two
    prior NYSE trading sessions, never calendar days). Select the latest finite
    observation satisfying BOTH ``observation_date <= cutoff`` AND
    ``vintage_date <= cutoff`` (using the vintage active as of ``cutoff``),
    carrying forward over missing releases (``"."`` / ``NaN``).

Naive shifting of latest-revised FRED data is forbidden.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import requests

from .calendar_utils import shift_sessions
from .protocol_loader import ProtocolLock, load_protocol_lock

FRED_OBSERVATIONS_URL = "https://api.stlouisfed.org/fred/series/observations"
DEFAULT_REALTIME_END = "9999-12-31"

RAW_VINTAGE_COLUMNS: tuple[str, ...] = (
    "series_id",
    "observation_date",
    "vintage_date",
    "realtime_end",
    "value",
    "is_missing_release",
)

ALIGNED_PIT_COLUMNS: tuple[str, ...] = (
    "session_date",
    "cutoff_date",
    "observation_date",
    "vintage_date",
    "value",
    "carried_forward",
    "missing_release_on_cutoff",
)


class AlfredVintageError(RuntimeError):
    """Raised when ALFRED vintage retrieval or point-in-time join fails."""


@dataclass(frozen=True)
class AlfredContract:
    """ALFRED point-in-time macro rules loaded strictly from ``protocol.lock.json``."""

    series: tuple[str, ...]
    pit_lag_unit: str
    pit_lag_sessions: int
    naive_fred_shift_allowed: bool
    missing_release_policy: str
    download_buffer_start: str
    sample_start: str
    sample_end: str
    warmup_end: str


def load_alfred_contract(lock: ProtocolLock | None = None) -> AlfredContract:
    """Load and validate ALFRED PIT contract parameters from ``protocol.lock.json``."""
    resolved = lock if lock is not None else load_protocol_lock()
    pit_lag_unit = str(resolved.get("cash_and_macro.pit_lag_unit"))
    pit_lag_sessions = int(resolved.get("cash_and_macro.pit_lag_sessions"))
    naive_allowed = bool(resolved.get("cash_and_macro.naive_fred_shift_allowed"))
    missing_policy = str(resolved.get("missing_data_policy.alfred_missing_release"))

    if pit_lag_unit != "NYSE_TRADING_SESSIONS":
        raise AlfredVintageError(f"Unsupported pit_lag_unit: {pit_lag_unit!r}")
    if pit_lag_sessions <= 0:
        raise AlfredVintageError(f"pit_lag_sessions must be positive, got {pit_lag_sessions}")
    if naive_allowed:
        raise AlfredVintageError("Protocol lock must forbid naive FRED shifting")

    return AlfredContract(
        series=tuple(str(s) for s in resolved.get("cash_and_macro.series")),
        pit_lag_unit=pit_lag_unit,
        pit_lag_sessions=pit_lag_sessions,
        naive_fred_shift_allowed=naive_allowed,
        missing_release_policy=missing_policy,
        download_buffer_start=str(resolved.get("calendar.download_buffer_start")),
        sample_start=str(resolved.get("calendar.sample_start")),
        sample_end=str(resolved.get("calendar.sample_end")),
        warmup_end=str(resolved.get("calendar.warmup_end")),
    )


def pit_cutoff_for_session(
    session_day: date | str,
    *,
    lag_sessions: int | None = None,
    lock: ProtocolLock | None = None,
) -> date:
    """Return ``NYSE(t - lag_sessions)`` for an official XNYS session ``t``."""
    contract = load_alfred_contract(lock)
    lag = contract.pit_lag_sessions if lag_sessions is None else lag_sessions
    if isinstance(lag, bool) or not isinstance(lag, int) or lag <= 0:
        raise ValueError(f"lag_sessions must be a positive integer, got {lag!r}")
    return shift_sessions(session_day, -lag, lock=lock)


def _to_iso_date(val: Any, field_name: str) -> str:
    if isinstance(val, date) and not hasattr(val, "hour"):
        return val.isoformat()
    if isinstance(val, pd.Timestamp):
        if pd.isna(val):
            raise AlfredVintageError(f"Missing date in {field_name}")
        return val.date().isoformat()
    if isinstance(val, str):
        text = val.strip()[:10]
        try:
            return date.fromisoformat(text).isoformat()
        except ValueError as exc:
            raise AlfredVintageError(f"Invalid ISO date in {field_name}: {val!r}") from exc
    raise AlfredVintageError(f"Unsupported date type in {field_name}: {type(val).__name__}")


def _parse_numeric_value(raw: Any) -> tuple[float, bool]:
    if raw is None:
        return float("nan"), True
    if isinstance(raw, (int, float, np.floating, np.integer)) and not isinstance(raw, bool):
        fval = float(raw)
        if np.isnan(fval):
            return float("nan"), True
        if not np.isfinite(fval):
            raise AlfredVintageError(f"Non-finite observation value: {raw!r}")
        return fval, False
    text = str(raw).strip()
    if text in {"", ".", "NaN", "nan", "None", "null"}:
        return float("nan"), True
    try:
        fval = float(text)
    except ValueError as exc:
        raise AlfredVintageError(f"Unparseable ALFRED value: {raw!r}") from exc
    if not np.isfinite(fval):
        raise AlfredVintageError(f"Non-finite ALFRED value: {raw!r}")
    return fval, False


def parse_alfred_observations(
    observations: Sequence[Mapping[str, Any]],
    series_id: str,
) -> pd.DataFrame:
    """Normalize raw ALFRED JSON observation records into a typed vintage DataFrame."""
    if not observations:
        raise AlfredVintageError(f"{series_id}: ALFRED returned zero observations")

    rows: list[dict[str, Any]] = []
    for rec in observations:
        if "date" not in rec or "realtime_start" not in rec:
            raise AlfredVintageError(
                f"{series_id}: observation record missing required vintage fields "
                f"(expected 'date' and 'realtime_start')"
            )
        obs_dt = _to_iso_date(rec["date"], "date")
        vint_dt = _to_iso_date(rec["realtime_start"], "realtime_start")
        rt_end_raw = rec.get("realtime_end")
        rt_end = DEFAULT_REALTIME_END if rt_end_raw in (None, "") else _to_iso_date(rt_end_raw, "realtime_end")
        if rt_end < vint_dt:
            raise AlfredVintageError(
                f"{series_id}: realtime_end ({rt_end}) precedes realtime_start ({vint_dt}) for {obs_dt}"
            )
        fval, is_missing = _parse_numeric_value(rec.get("value"))
        rows.append(
            {
                "series_id": series_id,
                "observation_date": obs_dt,
                "vintage_date": vint_dt,
                "realtime_end": rt_end,
                "value": fval,
                "is_missing_release": is_missing,
            }
        )

    df = pd.DataFrame(rows, columns=list(RAW_VINTAGE_COLUMNS))
    df["value"] = df["value"].astype("float64")
    df["is_missing_release"] = df["is_missing_release"].astype("bool")
    df = df.sort_values(
        ["observation_date", "vintage_date", "realtime_end"],
        kind="mergesort",
    ).reset_index(drop=True)
    return df


def _split_realtime_windows(
    realtime_start: str,
    realtime_end: str,
    max_chunk_days: int = 1460,
) -> list[tuple[str, str]]:
    """Split [realtime_start, realtime_end] into contiguous <=4-year chunks.

    FRED/ALFRED caps ``output_type=1`` JSON responses at 2,000 vintage dates
    per request (~7.5 years of daily releases). 1,460 calendar days (~1,000
    trading-day vintages) stays safely under the cap while preserving every
    vintage revision across the full span.
    """
    start_dt = date.fromisoformat(realtime_start)
    end_dt = date.fromisoformat(realtime_end)
    if end_dt < start_dt:
        raise AlfredVintageError(f"realtime_end ({realtime_end}) precedes realtime_start ({realtime_start})")

    windows: list[tuple[str, str]] = []
    cur = start_dt
    step = timedelta(days=max_chunk_days - 1)
    while cur <= end_dt:
        win_end = min(cur + step, end_dt)
        windows.append((cur.isoformat(), win_end.isoformat()))
        cur = win_end + timedelta(days=1)
    return windows


def coalesce_vintage_chunks(df: pd.DataFrame) -> pd.DataFrame:
    """Coalesce contiguous/overlapping identical-value vintage intervals from chunked queries."""
    if df.empty:
        return df

    ordered = df.sort_values(
        ["series_id", "observation_date", "vintage_date", "realtime_end"],
        kind="mergesort",
    ).reset_index(drop=True)

    merged: list[dict[str, Any]] = []
    for rec in ordered.to_dict(orient="records"):
        if merged:
            prev = merged[-1]
            same_key = (
                prev["series_id"] == rec["series_id"]
                and prev["observation_date"] == rec["observation_date"]
            )
            prev_missing = bool(prev["is_missing_release"])
            cur_missing = bool(rec["is_missing_release"])
            same_val = (
                (prev_missing and cur_missing)
                or (not prev_missing and not cur_missing and float(prev["value"]) == float(rec["value"]))
            )
            if same_key and same_val:
                prev_end_plus_1 = (date.fromisoformat(prev["realtime_end"]) + timedelta(days=1)).isoformat()
                if rec["vintage_date"] <= prev_end_plus_1:
                    if rec["realtime_end"] > prev["realtime_end"]:
                        prev["realtime_end"] = rec["realtime_end"]
                    continue
        merged.append(rec)

    out = pd.DataFrame(merged, columns=list(RAW_VINTAGE_COLUMNS))
    out["value"] = out["value"].astype("float64")
    out["is_missing_release"] = out["is_missing_release"].astype("bool")
    return out


def _fetch_single_realtime_window(
    series_id: str,
    api_key: str,
    *,
    observation_start: str,
    observation_end: str,
    realtime_start: str,
    realtime_end: str,
    http: requests.Session,
    timeout_sec: int,
    max_attempts: int,
    page_limit: int,
) -> list[dict[str, Any]]:
    all_obs: list[dict[str, Any]] = []
    offset = 0
    total_count: int | None = None

    while True:
        params = {
            "series_id": series_id,
            "api_key": api_key.strip(),
            "file_type": "json",
            "output_type": 1,
            "observation_start": observation_start,
            "observation_end": observation_end,
            "realtime_start": realtime_start,
            "realtime_end": realtime_end,
            "sort_order": "asc",
            "limit": page_limit,
            "offset": offset,
        }

        payload: dict[str, Any] | None = None
        last_err: str | None = None
        for attempt in range(1, max_attempts + 1):
            try:
                resp = http.get(FRED_OBSERVATIONS_URL, params=params, timeout=timeout_sec)
            except requests.RequestException as exc:
                # Never include request URL/params containing api_key
                last_err = f"network error ({type(exc).__name__})"
                if attempt < max_attempts:
                    time.sleep(1.5 * attempt)
                continue

            if resp.status_code == 200:
                try:
                    payload = resp.json()
                except ValueError as exc:
                    raise AlfredVintageError(f"{series_id}: invalid JSON from ALFRED API") from exc
                break

            if resp.status_code in {429, 500, 502, 503, 504} and attempt < max_attempts:
                last_err = f"HTTP {resp.status_code}"
                time.sleep(2.0 * attempt)
                continue

            # Extract API error message safely without echoing URL/params
            err_msg = ""
            try:
                err_body = resp.json()
                if isinstance(err_body, dict) and "error_message" in err_body:
                    err_msg = f": {err_body['error_message']}"
            except ValueError:
                pass
            raise AlfredVintageError(f"{series_id}: ALFRED API HTTP {resp.status_code}{err_msg}")

        if payload is None:
            raise AlfredVintageError(
                f"{series_id}: ALFRED API failed after {max_attempts} attempts ({last_err})"
            )

        batch = payload.get("observations")
        if not isinstance(batch, list):
            raise AlfredVintageError(f"{series_id}: ALFRED response missing 'observations' list")

        if total_count is None:
            raw_count = payload.get("count")
            total_count = int(raw_count) if raw_count is not None else len(batch)

        all_obs.extend(batch)
        if not batch or len(all_obs) >= total_count or len(batch) < page_limit:
            break
        offset += len(batch)

    if total_count is not None and len(all_obs) < total_count:
        raise AlfredVintageError(
            f"{series_id}: truncated ALFRED download ({len(all_obs)} < expected {total_count})"
        )
    return all_obs


def fetch_alfred_series_vintages(
    series_id: str,
    api_key: str,
    *,
    observation_start: str,
    observation_end: str,
    realtime_start: str,
    realtime_end: str,
    session: requests.Session | None = None,
    timeout_sec: int = 30,
    max_attempts: int = 4,
    page_limit: int = 100000,
    max_chunk_days: int = 1460,
) -> pd.DataFrame:
    """Fetch complete historical ALFRED vintages (``output_type=1``) via FRED API.

    Chunks long real-time windows under FRED's 2,000-vintage-date JSON limit and
    coalesces identical contiguous chunk-boundary intervals. Fails closed on API,
    HTTP, rate-limit, or schema errors. Never logs ``api_key`` and never falls
    back to latest-revised FRED data.
    """
    if not api_key or not api_key.strip():
        raise AlfredVintageError("FRED_API_KEY is missing or empty")

    http = session if session is not None else requests.Session()
    windows = _split_realtime_windows(realtime_start, realtime_end, max_chunk_days=max_chunk_days)

    chunk_frames: list[pd.DataFrame] = []
    for win_start, win_end in windows:
        obs_end_chunk = min(observation_end, win_end)
        if obs_end_chunk < observation_start:
            continue
        raw_obs = _fetch_single_realtime_window(
            series_id,
            api_key,
            observation_start=observation_start,
            observation_end=obs_end_chunk,
            realtime_start=win_start,
            realtime_end=win_end,
            http=http,
            timeout_sec=timeout_sec,
            max_attempts=max_attempts,
            page_limit=page_limit,
        )
        chunk_frames.append(parse_alfred_observations(raw_obs, series_id=series_id))

    if not chunk_frames:
        raise AlfredVintageError(f"{series_id}: ALFRED returned zero observations across all chunks")

    combined = pd.concat(chunk_frames, ignore_index=True)
    return coalesce_vintage_chunks(combined)


def _normalize_vintage_frame(vintages: pd.DataFrame) -> pd.DataFrame:
    if vintages is None or vintages.empty:
        raise AlfredVintageError("Vintage table is empty")

    df = vintages.copy()
    if "vintage_date" not in df.columns:
        if "realtime_start" in df.columns:
            df = df.rename(columns={"realtime_start": "vintage_date"})
        else:
            raise AlfredVintageError(
                "Vintage table missing required 'vintage_date' (or 'realtime_start') column; "
                "naive FRED tables without vintage dates are forbidden"
            )
    if "observation_date" not in df.columns:
        if "date" in df.columns:
            df = df.rename(columns={"date": "observation_date"})
        else:
            raise AlfredVintageError("Vintage table missing required 'observation_date' column")
    if "value" not in df.columns:
        raise AlfredVintageError("Vintage table missing required 'value' column")

    obs_iso = [_to_iso_date(v, "observation_date") for v in df["observation_date"]]
    vint_iso = [_to_iso_date(v, "vintage_date") for v in df["vintage_date"]]
    if "realtime_end" in df.columns:
        end_iso = [
            DEFAULT_REALTIME_END if (v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "")
            else _to_iso_date(v, "realtime_end")
            for v in df["realtime_end"]
        ]
    else:
        end_iso = [DEFAULT_REALTIME_END] * len(df)

    parsed_vals = [_parse_numeric_value(v) for v in df["value"]]
    vals = np.array([p[0] for p in parsed_vals], dtype=np.float64)
    is_missing = np.array([p[1] for p in parsed_vals], dtype=bool)

    out = pd.DataFrame(
        {
            "observation_date": obs_iso,
            "vintage_date": vint_iso,
            "realtime_end": end_iso,
            "value": vals,
            "is_missing_release": is_missing,
        }
    )
    bad_window = out["realtime_end"] < out["vintage_date"]
    if bad_window.any():
        bad_row = out.loc[bad_window].iloc[0]
        raise AlfredVintageError(
            f"Invalid vintage interval: realtime_end ({bad_row['realtime_end']}) "
            f"< vintage_date ({bad_row['vintage_date']}) for {bad_row['observation_date']}"
        )
    return out


def join_alfred_pit(
    vintages: pd.DataFrame,
    sessions: Sequence[date | str],
    *,
    lag_sessions: int | None = None,
    lock: ProtocolLock | None = None,
) -> pd.DataFrame:
    """Align an ALFRED vintage history to XNYS sessions with strict ``NYSE(t-2)`` PIT lag.

    For each official XNYS session ``t``:
    1. Computes ``cutoff = NYSE(t - lag_sessions)`` using the exchange calendar.
    2. Filters to rows with ``observation_date <= cutoff``, ``vintage_date <= cutoff``,
       and ``realtime_end >= cutoff``.
    3. Resolves the latest active vintage (maximum ``vintage_date``) per
       ``observation_date`` as of ``cutoff`` so revised values (including revisions
       to missing) supersede earlier vintages cleanly.
    4. Selects the finite observation with maximum ``observation_date <= cutoff``,
       carrying forward over missing releases (``"."`` / ``NaN``).
    """
    contract = load_alfred_contract(lock)
    lag = contract.pit_lag_sessions if lag_sessions is None else lag_sessions
    if isinstance(lag, bool) or not isinstance(lag, int) or lag <= 0:
        raise ValueError(f"lag_sessions must be a positive integer, got {lag!r}")
    if not sessions:
        raise ValueError("sessions must be non-empty")

    norm = _normalize_vintage_frame(vintages)

    # Sort deterministically by (observation_date ASC, vintage_date ASC) so the last
    # matching row for each observation_date is always its latest active vintage.
    norm = norm.sort_values(
        ["observation_date", "vintage_date", "realtime_end"],
        kind="mergesort",
    ).reset_index(drop=True)

    obs_str = norm["observation_date"].to_numpy(dtype=object)
    vint_str = norm["vintage_date"].to_numpy(dtype=object)
    obs_ord = np.fromiter((date.fromisoformat(s).toordinal() for s in obs_str), dtype=np.int64, count=len(norm))
    vint_ord = np.fromiter((date.fromisoformat(s).toordinal() for s in vint_str), dtype=np.int64, count=len(norm))
    end_ord = np.fromiter(
        (date.fromisoformat(s).toordinal() for s in norm["realtime_end"].to_numpy(dtype=object)),
        dtype=np.int64,
        count=len(norm),
    )
    vals = norm["value"].to_numpy(dtype=np.float64)
    finite_mask = np.isfinite(vals)

    records: list[dict[str, Any]] = []
    for raw_session in sessions:
        sess_iso = _to_iso_date(raw_session, "session_date")
        cutoff_dt = pit_cutoff_for_session(sess_iso, lag_sessions=lag, lock=lock)
        cutoff_iso = cutoff_dt.isoformat()
        cutoff_ord = cutoff_dt.toordinal()

        eligible = (obs_ord <= cutoff_ord) & (vint_ord <= cutoff_ord) & (end_ord >= cutoff_ord)
        elig_idx = np.flatnonzero(eligible)
        if elig_idx.size == 0:
            raise AlfredVintageError(
                f"No eligible ALFRED vintage row for session {sess_iso} (cutoff {cutoff_iso})"
            )

        # Because norm is sorted by (observation_date ASC, vintage_date ASC),
        # scanning elig_idx in reverse visits observation_dates from newest to oldest,
        # encountering the latest active vintage for each observation_date first.
        seen_obs: set[int] = set()
        chosen_idx: int | None = None
        missing_on_cutoff = False

        for pos in range(elig_idx.size - 1, -1, -1):
            idx = int(elig_idx[pos])
            o_ord = int(obs_ord[idx])
            if o_ord in seen_obs:
                continue
            seen_obs.add(o_ord)
            if finite_mask[idx]:
                chosen_idx = idx
                break
            if o_ord == cutoff_ord:
                missing_on_cutoff = True

        if chosen_idx is None:
            raise AlfredVintageError(
                f"All eligible ALFRED observations are missing for session {sess_iso} (cutoff {cutoff_iso})"
            )

        sel_obs = str(obs_str[chosen_idx])
        sel_vint = str(vint_str[chosen_idx])
        sel_val = float(vals[chosen_idx])

        # Hard invariant guards: never allow lookahead in observation_date or vintage_date
        if sel_obs > cutoff_iso or sel_vint > cutoff_iso:  # pragma: no cover - defensive invariant
            raise AlfredVintageError(
                f"PIT invariant violated for {sess_iso} (cutoff {cutoff_iso}): "
                f"obs={sel_obs}, vintage={sel_vint}"
            )

        records.append(
            {
                "session_date": sess_iso,
                "cutoff_date": cutoff_iso,
                "observation_date": sel_obs,
                "vintage_date": sel_vint,
                "value": sel_val,
                "carried_forward": bool(sel_obs < cutoff_iso),
                "missing_release_on_cutoff": bool(missing_on_cutoff),
            }
        )

    out = pd.DataFrame(records, columns=list(ALIGNED_PIT_COLUMNS))
    out["value"] = out["value"].astype("float64")
    out["carried_forward"] = out["carried_forward"].astype("bool")
    out["missing_release_on_cutoff"] = out["missing_release_on_cutoff"].astype("bool")
    return out
