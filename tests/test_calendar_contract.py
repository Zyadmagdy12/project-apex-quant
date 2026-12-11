"""XNYS calendar contract: warm-up count, closures, early closes, and 5-phase schedules."""

from __future__ import annotations

import re
from datetime import date, datetime, time

import pandas as pd
import pytest

from apex_quant.calendar_utils import (
    DEFAULT_SCHEDULES_PATH,
    count_xnys_sessions,
    generate_phase_schedules,
    inspect_xnys_calendar,
    is_xnys_session,
    load_calendar_contract,
    read_schedules_parquet,
    shift_sessions,
    xnys_early_closes,
    xnys_schedule,
    xnys_sessions,
)
from apex_quant.protocol_loader import load_protocol_lock

LOCK = load_protocol_lock()
ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def test_warmup_session_count_matches_lock():
    n = count_xnys_sessions(LOCK.get("calendar.warmup_start"), LOCK.get("calendar.warmup_end"))
    assert n == LOCK.get("calendar.expected_warmup_sessions") == 755


@pytest.mark.parametrize("closure", ["2018-12-05", "2025-01-09"])
def test_exceptional_closures_are_not_sessions(closure):
    assert not is_xnys_session(closure)


def test_closures_absent_from_schedule():
    sessions = set(xnys_sessions("2018-12-01", "2018-12-10"))
    assert date(2018, 12, 5) not in sessions


def test_closures_listed_in_lock_are_exact():
    assert list(LOCK.get("calendar.exceptional_closures")) == ["2018-12-05", "2025-01-09"]


def test_weekend_is_not_session():
    assert not is_xnys_session("2018-01-06")


@pytest.mark.parametrize(
    "freeze,entry,maturity",
    [
        ("2018-01-02", "2018-01-03", "2018-01-10"),
        ("2020-01-21", "2020-01-22", "2020-01-29"),
        ("2020-01-28", "2020-01-29", "2020-02-05"),
        ("2020-02-04", "2020-02-05", "2020-02-12"),
        ("2026-11-16", "2026-11-17", "2026-11-24"),
    ],
)
def test_milestone_entry_is_next_session_and_exit_is_six_after_freeze(freeze, entry, maturity):
    # Entry = MOC on the session after freeze; exit = five sessions after entry.
    assert shift_sessions(freeze, 1).isoformat() == entry
    assert shift_sessions(entry, 5).isoformat() == maturity
    assert shift_sessions(freeze, 6).isoformat() == maturity


def test_lock_milestones_agree_with_calendar_arithmetic():
    for name, row in LOCK.get("calendar.milestones_k0").items():
        assert shift_sessions(row["freeze"], 1).isoformat() == row["entry_moc"], name
        assert shift_sessions(row["entry_moc"], 5).isoformat() == row["exit_maturity"], name


def test_shift_rejects_non_session_anchor():
    with pytest.raises(ValueError):
        shift_sessions("2018-01-06", 1)


def test_calendar_contract_loaded_from_protocol_lock():
    contract = load_calendar_contract(LOCK)
    assert contract.exchange == LOCK.get("calendar.exchange")
    assert contract.sample_start == LOCK.get("calendar.sample_start") == "2015-01-02"
    assert contract.sample_end == LOCK.get("calendar.sample_end") == "2026-11-30"
    assert contract.warmup_start == LOCK.get("calendar.warmup_start") == "2015-01-02"
    assert contract.warmup_end == LOCK.get("calendar.warmup_end") == "2017-12-29"
    assert contract.expected_warmup_sessions == LOCK.get("calendar.expected_warmup_sessions") == 755
    assert list(contract.exceptional_closures) == list(LOCK.get("calendar.exceptional_closures"))
    assert contract.primary_phase_k == LOCK.get("calendar.primary_phase_k") == 0
    assert list(contract.all_phases) == list(LOCK.get("calendar.all_phases")) == [0, 1, 2, 3, 4]
    assert contract.expected_primary_trades == LOCK.get("calendar.expected_primary_trades") == 447
    assert contract.expected_primary_daily_returns == LOCK.get("calendar.expected_primary_daily_returns") == 2235
    assert contract.expected_defensive_trades == LOCK.get("calendar.expected_defensive_trades") == 342
    assert contract.hold_sessions == LOCK.get("clock_and_label.hold_sessions") == 5
    assert contract.start_trade_k0 == LOCK.get("conformal_defensive.start_trade_k0") == 106


def test_shift_sessions_normalizes_time_and_strips_timezone():
    assert shift_sessions("2018-01-02", 0) == date(2018, 1, 2)
    assert shift_sessions(datetime(2018, 1, 2, 17, 0), 1) == date(2018, 1, 3)
    assert shift_sessions(pd.Timestamp("2018-01-02 15:30:00", tz="UTC"), 6) == date(2018, 1, 10)
    assert shift_sessions(pd.Timestamp("2018-01-02 12:00:00", tz="America/New_York"), 1) == date(2018, 1, 3)
    assert shift_sessions("2018-01-10", -6) == date(2018, 1, 2)
    assert shift_sessions("2018-01-02", 2230) == date(2026, 11, 16)
    with pytest.raises(ValueError):
        shift_sessions("2025-01-09", 1)
    with pytest.raises(TypeError):
        shift_sessions("2018-01-02", True)  # type: ignore[arg-type]


def test_early_closes_and_mourning_closures_through_2026_11_30():
    sched = xnys_schedule("2018-01-02", "2026-11-30")
    assert "2026-11-30" in set(sched["session_date"])
    assert "2018-12-05" not in set(sched["session_date"])
    assert "2025-01-09" not in set(sched["session_date"])

    early = xnys_early_closes("2018-01-02", "2026-11-30")
    assert not early.empty
    assert (early["market_close_et"].dt.time < time(16, 0)).all()
    early_dates = set(early["session_date"])
    for expected_early in ("2018-07-03", "2018-12-24", "2020-12-24", "2025-12-24", "2026-11-27"):
        assert expected_early in early_dates

    summary = inspect_xnys_calendar(LOCK)
    assert summary["warmup_sessions"] == 755
    assert summary["exceptional_closures_absent"] == {"2018-12-05": True, "2025-01-09": True}
    assert summary["early_close_count"] >= len(early_dates)
    assert "2026-11-27" in summary["eval_early_close_dates"]


def test_primary_k0_milestones_mature_counts_and_defensive_window():
    df = generate_phase_schedules(lock=LOCK)
    primary = df.loc[df["phase_k"] == 0].reset_index(drop=True)
    assert len(primary) == 447

    expected_milestones = {
        1: ("2018-01-02", "2018-01-03", "2018-01-10", None),
        104: ("2020-01-21", "2020-01-22", "2020-01-29", None),
        105: ("2020-01-28", "2020-01-29", "2020-02-05", 103),
        106: ("2020-02-04", "2020-02-05", "2020-02-12", 104),
        447: ("2026-11-16", "2026-11-17", "2026-11-24", None),
    }
    for tnum, (freeze, entry, exit_mat, mature_expected) in expected_milestones.items():
        row = primary.loc[primary["trade_num"] == tnum].iloc[0]
        assert (row["freeze_date"], row["entry_moc_date"], row["exit_maturity_date"]) == (
            freeze,
            entry,
            exit_mat,
        )
        if mature_expected is not None:
            mature_at_freeze = int((primary["exit_maturity_date"] <= row["freeze_date"]).sum())
            assert mature_at_freeze == mature_expected

    defensive = primary.loc[primary["is_defensive_scheduled"]]
    assert len(defensive) == 342
    assert defensive["trade_num"].tolist() == list(range(106, 448))
    assert not primary.loc[primary["trade_num"] < 106, "is_defensive_scheduled"].any()


def test_canonical_trade_1_return_end_dates_exclude_execution_gap():
    df = generate_phase_schedules(lock=LOCK)
    t1 = df.loc[(df["phase_k"] == 0) & (df["trade_num"] == 1)].iloc[0]
    assert t1["freeze_date"] == "2018-01-02"
    assert t1["entry_moc_date"] == "2018-01-03"
    assert t1["exit_maturity_date"] == "2018-01-10"
    assert t1["return_end_dates"] == [
        "2018-01-04",
        "2018-01-05",
        "2018-01-08",
        "2018-01-09",
        "2018-01-10",
    ]
    assert "2018-01-03" not in t1["return_end_dates"]
    assert "2018-01-02" not in t1["return_end_dates"]


def test_primary_k0_tiling_invariant_2235_sessions_no_gaps_no_dupes():
    df = generate_phase_schedules(lock=LOCK)
    primary = df.loc[df["phase_k"] == 0].sort_values("trade_num").reset_index(drop=True)
    for i in range(1, len(primary)):
        assert primary.loc[i, "entry_moc_date"] == primary.loc[i - 1, "exit_maturity_date"]

    concatenated = [d for dates in primary["return_end_dates"] for d in dates]
    expected_sessions = [d.isoformat() for d in xnys_sessions("2018-01-04", "2026-11-24")]
    assert len(concatenated) == 2235
    assert len(set(concatenated)) == 2235
    assert concatenated == expected_sessions


def test_all_five_phases_anchor_shift_and_completeness_boundary():
    df = generate_phase_schedules(lock=LOCK)
    assert sorted(df["phase_k"].unique().tolist()) == [0, 1, 2, 3, 4]
    expected_counts = {0: 447, 1: 447, 2: 447, 3: 447, 4: 446}
    sample_end = LOCK.get("calendar.sample_end")
    anchor_0 = LOCK.get("calendar.milestones_k0.trade_1.freeze")

    for k, expected_n in expected_counts.items():
        sub = df.loc[df["phase_k"] == k].sort_values("trade_num").reset_index(drop=True)
        assert len(sub) == expected_n
        assert sub.loc[0, "freeze_date"] == shift_sessions(anchor_0, k).isoformat()
        assert (sub["exit_maturity_date"] <= sample_end).all()
        # Next trade in phase k would mature strictly after sample_end (2026-11-30).
        next_freeze = shift_sessions(sub.iloc[-1]["freeze_date"], 5)
        next_exit = shift_sessions(next_freeze, 6)
        assert next_exit.isoformat() > sample_end


def test_schedules_parquet_exists_and_matches_generated():
    assert DEFAULT_SCHEDULES_PATH.is_file()
    expected_cols = [
        "phase_k",
        "trade_num",
        "freeze_date",
        "entry_moc_date",
        "exit_maturity_date",
        "return_end_dates",
        "is_defensive_scheduled",
    ]
    raw_disk = pd.read_parquet(DEFAULT_SCHEDULES_PATH)
    assert list(raw_disk.columns) == expected_cols
    disk = read_schedules_parquet(DEFAULT_SCHEDULES_PATH)
    generated = generate_phase_schedules(lock=LOCK)

    assert len(disk) == len(generated) == 2234
    for col in ("phase_k", "trade_num", "freeze_date", "entry_moc_date", "exit_maturity_date", "is_defensive_scheduled"):
        assert disk[col].tolist() == generated[col].tolist(), col
    assert disk["return_end_dates"].tolist() == generated["return_end_dates"].tolist()

    for col in ("freeze_date", "entry_moc_date", "exit_maturity_date"):
        assert all(ISO_DATE_RE.match(val) for val in disk[col])
    assert all(len(lst) == 5 and all(ISO_DATE_RE.match(d) for d in lst) for lst in disk["return_end_dates"])
