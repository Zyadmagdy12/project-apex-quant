"""XNYS session helpers, schedule inspection, and 5-phase trade schedule generation.

Only calendar arithmetic lives here. No prices, returns, or vintages are read.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, time
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .protocol_loader import REPO_ROOT, ProtocolLock, load_protocol_lock

DEFAULT_SCHEDULES_PATH = REPO_ROOT / "data" / "warmup" / "schedules.parquet"
REGULAR_CLOSE_ET = time(16, 0)

SCHEDULE_ARROW_SCHEMA = pa.schema(
    [
        pa.field("phase_k", pa.int64(), nullable=False),
        pa.field("trade_num", pa.int64(), nullable=False),
        pa.field("freeze_date", pa.string(), nullable=False),
        pa.field("entry_moc_date", pa.string(), nullable=False),
        pa.field("exit_maturity_date", pa.string(), nullable=False),
        pa.field("return_end_dates", pa.list_(pa.string()), nullable=False),
        pa.field("is_defensive_scheduled", pa.bool_(), nullable=False),
    ]
)


@dataclass(frozen=True)
class CalendarContract:
    """Calendar and schedule constants loaded strictly from ``protocol.lock.json``."""

    exchange: str
    sample_start: str
    sample_end: str
    warmup_start: str
    warmup_end: str
    expected_warmup_sessions: int
    exceptional_closures: tuple[str, ...]
    primary_phase_k: int
    all_phases: tuple[int, ...]
    expected_primary_trades: int
    expected_primary_daily_returns: int
    expected_defensive_trades: int
    milestones_k0: Mapping[str, Mapping[str, Any]]
    hold_sessions: int
    canonical_trade_1_example: Mapping[str, Any]
    start_trade_k0: int
    timezone: str


def load_calendar_contract(lock: ProtocolLock | None = None) -> CalendarContract:
    """Load all calendar and schedule parameters strictly via ``load_protocol_lock()``."""
    resolved = lock if lock is not None else load_protocol_lock()
    return CalendarContract(
        exchange=resolved.get("calendar.exchange"),
        sample_start=resolved.get("calendar.sample_start"),
        sample_end=resolved.get("calendar.sample_end"),
        warmup_start=resolved.get("calendar.warmup_start"),
        warmup_end=resolved.get("calendar.warmup_end"),
        expected_warmup_sessions=resolved.get("calendar.expected_warmup_sessions"),
        exceptional_closures=tuple(resolved.get("calendar.exceptional_closures")),
        primary_phase_k=resolved.get("calendar.primary_phase_k"),
        all_phases=tuple(resolved.get("calendar.all_phases")),
        expected_primary_trades=resolved.get("calendar.expected_primary_trades"),
        expected_primary_daily_returns=resolved.get("calendar.expected_primary_daily_returns"),
        expected_defensive_trades=resolved.get("calendar.expected_defensive_trades"),
        milestones_k0=resolved.get("calendar.milestones_k0"),
        hold_sessions=resolved.get("clock_and_label.hold_sessions"),
        canonical_trade_1_example=resolved.get("clock_and_label.canonical_trade_1_example"),
        start_trade_k0=resolved.get("conformal_defensive.start_trade_k0"),
        timezone=resolved.get("clock_and_label.timezone"),
    )


@lru_cache(maxsize=1)
def _default_exchange() -> str:
    return load_calendar_contract().exchange


EXCHANGE = _default_exchange()


@lru_cache(maxsize=4)
def _calendar(exchange: str | None = None):
    import pandas_market_calendars as mcal

    return mcal.get_calendar(exchange or _default_exchange())


def _normalize_day(day: date | str | pd.Timestamp) -> pd.Timestamp:
    """Normalize a date-like input to a tz-naive midnight ``pd.Timestamp``."""
    ts = pd.Timestamp(str(day))
    if pd.isna(ts):
        raise ValueError(f"invalid date input: {day!r}")
    if ts.tzinfo is not None:
        ts = ts.tz_localize(None)
    return ts.normalize()


def _clean_valid_days(
    start: pd.Timestamp,
    end: pd.Timestamp,
    exchange: str | None = None,
) -> pd.DatetimeIndex:
    """Return tz-naive midnight ``DatetimeIndex`` of exchange sessions in ``[start, end]``."""
    sessions = _calendar(exchange).valid_days(start_date=start, end_date=end)
    if sessions.tz is not None:
        sessions = sessions.tz_localize(None)
    return sessions.normalize()


def xnys_sessions(
    start: date | str,
    end: date | str,
    *,
    lock: ProtocolLock | None = None,
) -> list[date]:
    """Return XNYS trading sessions in ``[start, end]`` (inclusive)."""
    exchange = load_calendar_contract(lock).exchange if lock is not None else None
    start_ts = _normalize_day(start)
    end_ts = _normalize_day(end)
    if end_ts < start_ts:
        return []
    schedule = _calendar(exchange).schedule(
        start_date=start_ts.strftime("%Y-%m-%d"),
        end_date=end_ts.strftime("%Y-%m-%d"),
    )
    return [ts.date() for ts in schedule.index]


def count_xnys_sessions(
    start: date | str,
    end: date | str,
    *,
    lock: ProtocolLock | None = None,
) -> int:
    """Count XNYS trading sessions in ``[start, end]`` (inclusive)."""
    return len(xnys_sessions(start, end, lock=lock))


def is_xnys_session(
    day: date | str,
    *,
    lock: ProtocolLock | None = None,
) -> bool:
    """Return True if ``day`` is a valid XNYS trading session."""
    exchange = load_calendar_contract(lock).exchange if lock is not None else None
    d = _normalize_day(day)
    sessions = _clean_valid_days(d, d, exchange=exchange)
    return len(sessions) == 1 and sessions.get_loc(d) == 0


def shift_sessions(
    day: date | str,
    n: int,
    *,
    lock: ProtocolLock | None = None,
) -> date:
    """Return the XNYS session ``n`` sessions after ``day`` (``n`` may be negative).

    ``day`` must itself be a session.
    """
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError(f"n must be an integer, got {type(n).__name__}")
    exchange = load_calendar_contract(lock).exchange if lock is not None else None
    d = _normalize_day(day)
    if not is_xnys_session(d.date(), lock=lock):
        raise ValueError(f"{d.date()} is not an XNYS session")
    if n == 0:
        return d.date()
    for multiplier, base_pad in ((3, 40), (5, 180)):
        pad_days = max(base_pad, multiplier * abs(n) + base_pad)
        horizon_start = d - pd.Timedelta(days=pad_days)
        horizon_end = d + pd.Timedelta(days=pad_days)
        sessions = _clean_valid_days(horizon_start, horizon_end, exchange=exchange)
        idx = int(sessions.get_loc(d))
        target = idx + n
        if 0 <= target < len(sessions):
            return sessions[target].date()
    raise ValueError(f"cannot shift {d.date()} by {n} XNYS sessions within calendar range")


def xnys_schedule(
    start: date | str | None = None,
    end: date | str | None = None,
    *,
    lock: ProtocolLock | None = None,
) -> pd.DataFrame:
    """Return the XNYS market schedule with ET market open/close and early-close flags."""
    contract = load_calendar_contract(lock)
    start_ts = _normalize_day(start if start is not None else contract.sample_start)
    end_ts = _normalize_day(end if end is not None else contract.sample_end)
    if end_ts < start_ts:
        raise ValueError(f"end {end_ts.date()} precedes start {start_ts.date()}")

    raw = _calendar(contract.exchange).schedule(
        start_date=start_ts.strftime("%Y-%m-%d"),
        end_date=end_ts.strftime("%Y-%m-%d"),
    )
    out = raw.copy()
    out["session_date"] = [ts.date().isoformat() for ts in out.index]
    out["market_open_et"] = out["market_open"].dt.tz_convert(contract.timezone)
    out["market_close_et"] = out["market_close"].dt.tz_convert(contract.timezone)
    out["is_early_close"] = out["market_close_et"].dt.time < REGULAR_CLOSE_ET
    return out


def xnys_early_closes(
    start: date | str | None = None,
    end: date | str | None = None,
    *,
    lock: ProtocolLock | None = None,
) -> pd.DataFrame:
    """Return XNYS sessions closing before 16:00 ``America/New_York``, cross-checked with mcal."""
    contract = load_calendar_contract(lock)
    sched = xnys_schedule(start=start, end=end, lock=lock)
    cal = _calendar(contract.exchange)
    mcal_early = cal.early_closes(sched[["market_open", "market_close"]])
    by_time = sched.loc[sched["is_early_close"]].copy()
    if not by_time.index.equals(mcal_early.index):
        raise ValueError("early-close mismatch between ET close < 16:00 and mcal.early_closes")
    return by_time


def inspect_xnys_calendar(lock: ProtocolLock | None = None) -> dict[str, Any]:
    """Verify XNYS sessions, warm-up count, early closes, closures, and k=0 milestones."""
    contract = load_calendar_contract(lock)
    sched = xnys_schedule(contract.sample_start, contract.sample_end, lock=lock)
    session_set = set(sched["session_date"])

    warmup_count = count_xnys_sessions(contract.warmup_start, contract.warmup_end, lock=lock)
    if warmup_count != contract.expected_warmup_sessions:
        raise ValueError(
            f"warm-up session count mismatch: {warmup_count} != {contract.expected_warmup_sessions}"
        )

    closures_absent: dict[str, bool] = {}
    for closure in contract.exceptional_closures:
        absent = (closure not in session_set) and (not is_xnys_session(closure, lock=lock))
        if not absent:
            raise ValueError(f"exceptional closure {closure} unexpectedly present in XNYS calendar")
        closures_absent[closure] = True

    early = xnys_early_closes(contract.sample_start, contract.sample_end, lock=lock)
    if early.empty:
        raise ValueError("expected non-empty XNYS early closes across sample span")
    early_dates = early["session_date"].tolist()
    eval_start = contract.milestones_k0["trade_1"]["freeze"]
    eval_early_dates = [d for d in early_dates if d >= eval_start]
    if not eval_early_dates:
        raise ValueError("expected non-empty XNYS early closes in 2018-2026 evaluation window")

    for name, row in contract.milestones_k0.items():
        if shift_sessions(row["freeze"], 1, lock=lock).isoformat() != row["entry_moc"]:
            raise ValueError(f"milestone {name} entry_moc mismatch")
        if shift_sessions(row["entry_moc"], contract.hold_sessions, lock=lock).isoformat() != row["exit_maturity"]:
            raise ValueError(f"milestone {name} exit_maturity mismatch")

    c1 = contract.canonical_trade_1_example
    c1_entry = c1["moc_entry_date"]
    c1_returns = [
        shift_sessions(c1_entry, offset, lock=lock).isoformat()
        for offset in range(1, contract.hold_sessions + 1)
    ]
    if c1_returns != list(c1["included_return_end_dates"]):
        raise ValueError(f"canonical trade #1 return_end_dates mismatch: {c1_returns}")

    return {
        "exchange": contract.exchange,
        "sample_start": contract.sample_start,
        "sample_end": contract.sample_end,
        "warmup_start": contract.warmup_start,
        "warmup_end": contract.warmup_end,
        "warmup_sessions": warmup_count,
        "total_sample_sessions": len(sched),
        "exceptional_closures_absent": closures_absent,
        "early_close_count": len(early_dates),
        "early_close_dates": early_dates,
        "eval_early_close_dates": eval_early_dates,
        "early_close_times_et": sorted(early["market_close_et"].dt.strftime("%H:%M %Z").unique().tolist()),
    }


def _build_phase_rows(
    sessions: list[date],
    anchor_0_idx: int,
    phase_k: int,
    contract: CalendarContract,
) -> list[dict[str, Any]]:
    hold = contract.hold_sessions
    sample_end_date = date.fromisoformat(contract.sample_end)
    rows: list[dict[str, Any]] = []
    idx = anchor_0_idx + phase_k
    trade_num = 1
    while idx + 1 + hold < len(sessions):
        freeze = sessions[idx]
        entry_moc = sessions[idx + 1]
        exit_mat = sessions[idx + 1 + hold]
        if exit_mat > sample_end_date:  # pragma: no cover - sessions already bounded by sample_end
            break
        ret_dates = [d.isoformat() for d in sessions[idx + 2 : idx + 2 + hold]]
        rows.append(
            {
                "phase_k": int(phase_k),
                "trade_num": int(trade_num),
                "freeze_date": freeze.isoformat(),
                "entry_moc_date": entry_moc.isoformat(),
                "exit_maturity_date": exit_mat.isoformat(),
                "return_end_dates": ret_dates,
                "is_defensive_scheduled": bool(trade_num >= contract.start_trade_k0),
            }
        )
        idx += hold
        trade_num += 1
    return rows


def _validate_generated_schedules(
    df: pd.DataFrame,
    sessions: list[date],
    target_phases: tuple[int, ...],
    contract: CalendarContract,
) -> None:
    for k in target_phases:
        sub = df.loc[df["phase_k"] == k].reset_index(drop=True)
        if sub.empty:
            raise ValueError(f"phase k={k} produced zero trades")
        # Non-overlapping tiling: entry_i == exit_{i-1} and return_end_dates tile consecutive sessions
        for i in range(1, len(sub)):
            if sub.loc[i, "entry_moc_date"] != sub.loc[i - 1, "exit_maturity_date"]:
                raise ValueError(f"phase k={k} trade #{i + 1} entry != prior exit")
        flat_returns = [d for row in sub["return_end_dates"] for d in row]
        if len(set(flat_returns)) != len(flat_returns):
            raise ValueError(f"phase k={k} has duplicate return_end_dates")
        first_ret = date.fromisoformat(flat_returns[0])
        last_ret = date.fromisoformat(flat_returns[-1])
        expected_slice = [d.isoformat() for d in sessions if first_ret <= d <= last_ret]
        if flat_returns != expected_slice:
            raise ValueError(f"phase k={k} return_end_dates do not tile XNYS sessions without gaps")

    if contract.primary_phase_k in target_phases:
        primary = df.loc[df["phase_k"] == contract.primary_phase_k].reset_index(drop=True)
        if len(primary) != contract.expected_primary_trades:
            raise ValueError(
                f"primary phase trade count {len(primary)} != {contract.expected_primary_trades}"
            )
        if int(primary["is_defensive_scheduled"].sum()) != contract.expected_defensive_trades:
            raise ValueError(
                f"primary defensive count {int(primary['is_defensive_scheduled'].sum())} != {contract.expected_defensive_trades}"
            )
        primary_ret_count = sum(len(r) for r in primary["return_end_dates"])
        if primary_ret_count != contract.expected_primary_daily_returns:
            raise ValueError(
                f"primary daily return count {primary_ret_count} != {contract.expected_primary_daily_returns}"
            )

        milestone_indices = {
            "trade_1": 1,
            "trade_104": contract.start_trade_k0 - 2,
            "trade_105": contract.start_trade_k0 - 1,
            "trade_106_first_defensive": contract.start_trade_k0,
            "trade_447_last_complete": contract.expected_primary_trades,
        }
        for key, tnum in milestone_indices.items():
            expected = contract.milestones_k0[key]
            row = primary.loc[primary["trade_num"] == tnum].iloc[0]
            if (
                row["freeze_date"] != expected["freeze"]
                or row["entry_moc_date"] != expected["entry_moc"]
                or row["exit_maturity_date"] != expected["exit_maturity"]
            ):
                raise ValueError(f"generated k=0 milestone {key} does not match protocol.lock.json")
            if "mature_scores_at_freeze" in expected:
                mature_count = int((primary["exit_maturity_date"] <= row["freeze_date"]).sum())
                if mature_count != expected["mature_scores_at_freeze"]:
                    raise ValueError(
                        f"milestone {key} mature scores {mature_count} != {expected['mature_scores_at_freeze']}"
                    )


def generate_phase_schedules(
    phases: tuple[int, ...] | list[int] | None = None,
    *,
    lock: ProtocolLock | None = None,
) -> pd.DataFrame:
    """Generate the non-overlapping 5-session trade schedule across requested phases."""
    contract = load_calendar_contract(lock)
    inspect_xnys_calendar(lock=lock)

    target_phases = tuple(contract.all_phases) if phases is None else tuple(phases)
    invalid = set(target_phases) - set(contract.all_phases)
    if invalid:
        raise ValueError(f"unsupported phase(s) {sorted(invalid)}; expected subset of {contract.all_phases}")

    sessions = xnys_sessions(contract.sample_start, contract.sample_end, lock=lock)
    anchor_0 = date.fromisoformat(contract.milestones_k0["trade_1"]["freeze"])
    if anchor_0 not in sessions:
        raise ValueError(f"primary anchor freeze {anchor_0} not found in XNYS sessions")
    anchor_0_idx = sessions.index(anchor_0)

    all_rows: list[dict[str, Any]] = []
    for k in target_phases:
        all_rows.extend(_build_phase_rows(sessions, anchor_0_idx, k, contract))

    df = pd.DataFrame(all_rows)
    _validate_generated_schedules(df, sessions, target_phases, contract)
    return df


def write_schedules_parquet(
    output_path: str | Path = DEFAULT_SCHEDULES_PATH,
    *,
    lock: ProtocolLock | None = None,
) -> Path:
    """Generate all 5 phase schedules and write them deterministically to Parquet."""
    df = generate_phase_schedules(lock=lock)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(df.to_dict(orient="records"), schema=SCHEDULE_ARROW_SCHEMA)
    pq.write_table(table, out, compression="snappy")
    return out


def read_schedules_parquet(path: str | Path = DEFAULT_SCHEDULES_PATH) -> pd.DataFrame:
    """Read ``schedules.parquet`` and normalize ``return_end_dates`` entries to Python lists."""
    df = pd.read_parquet(path)
    df["return_end_dates"] = [list(x) for x in df["return_end_dates"]]
    return df
