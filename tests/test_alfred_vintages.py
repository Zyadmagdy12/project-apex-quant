"""Mandatory point-in-time ALFRED vintage unit and regression tests.

Verifies:
1. Protocol contract loading from ``protocol.lock.json``.
2. Two-NYSE-session lag (``NYSE(t-2)``) vs. calendar days (Monday -> Thursday).
3. Boundary accuracy across Good Friday, Thanksgiving, Christmas, Dec 5, 2018,
   and Jan 9, 2025 mourning closures.
4. Missing release (``"."`` / ``NaN``) carry-forward without lookahead.
5. Later historical revision anti-leakage proof, including an explicit negative
   assertion proving a naive 2-row shift of latest-revised FRED data FAILS.
6. Live warm-up ALFRED parquet invariants (strictly ``<= 2017-12-29``, no vault reads).
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex_quant.alfred_vintages import (
    AlfredVintageError,
    coalesce_vintage_chunks,
    join_alfred_pit,
    load_alfred_contract,
    parse_alfred_observations,
    pit_cutoff_for_session,
)
from apex_quant.calendar_utils import shift_sessions, xnys_sessions
from apex_quant.protocol_loader import REPO_ROOT, load_protocol_lock

LOCK = load_protocol_lock()


def _naive_latest_revised_2row_shift(
    vintages: pd.DataFrame,
    sessions: list[str],
    shift_rows: int = 2,
) -> dict[str, float]:
    """Forbidden baseline: collapse to latest-revised FRED value per obs date and shift 2 rows."""
    latest = (
        vintages.sort_values(["observation_date", "vintage_date"])
        .groupby("observation_date", as_index=False)
        .last()
        .set_index("observation_date")["value"]
    )
    # Build a daily session series covering sessions + lookback, forward-fill, then shift by 2 rows
    start_pad = shift_sessions(sessions[0], -10)
    all_sess = [d.isoformat() for d in xnys_sessions(start_pad, sessions[-1])]
    s = pd.Series(index=all_sess, dtype="float64")
    for obs_dt, val in latest.items():
        if obs_dt in s.index and pd.notna(val):
            s.loc[obs_dt] = float(val)
    shifted = s.ffill().shift(shift_rows)
    return {sess: float(shifted.loc[sess]) for sess in sessions}


def test_alfred_contract_matches_protocol_lock():
    contract = load_alfred_contract()
    assert contract.series == ("DTB3", "T10Y2Y")
    assert contract.pit_lag_unit == "NYSE_TRADING_SESSIONS"
    assert contract.pit_lag_sessions == 2
    assert contract.naive_fred_shift_allowed is False
    assert contract.missing_release_policy == "CARRY_FORWARD_LATEST_PIT_VINTAGE"
    assert contract.warmup_end == "2017-12-29"


def test_two_nyse_session_lag_monday_maps_to_prior_thursday():
    # Monday 2018-01-08: 2 calendar days back is Saturday 2018-01-06,
    # while 2 NYSE sessions back is Thursday 2018-01-04.
    assert pit_cutoff_for_session("2018-01-08") == date(2018, 1, 4)
    assert pit_cutoff_for_session("2018-01-09") == date(2018, 1, 5)

    vintages = pd.DataFrame(
        [
            {"observation_date": "2018-01-03", "vintage_date": "2018-01-04", "realtime_end": "9999-12-31", "value": 1.37},
            {"observation_date": "2018-01-04", "vintage_date": "2018-01-04", "realtime_end": "9999-12-31", "value": 1.39},
            # Published Friday 2018-01-05: must NOT be visible at Monday 2018-01-08 cutoff (2018-01-04)
            {"observation_date": "2018-01-05", "vintage_date": "2018-01-05", "realtime_end": "9999-12-31", "value": 1.44},
            # Hypothetical Saturday 2018-01-06 release: would leak under calendar-day lag, blocked under NYSE(t-2)
            {"observation_date": "2018-01-05", "vintage_date": "2018-01-06", "realtime_end": "9999-12-31", "value": 9.99},
        ]
    )
    joined = join_alfred_pit(vintages, ["2018-01-08", "2018-01-09"])
    row_mon = joined.iloc[0]
    row_tue = joined.iloc[1]

    assert row_mon["cutoff_date"] == "2018-01-04"
    assert row_mon["observation_date"] == "2018-01-04"
    assert row_mon["value"] == pytest.approx(1.39)

    assert row_tue["cutoff_date"] == "2018-01-05"
    assert row_tue["observation_date"] == "2018-01-05"
    assert row_tue["value"] == pytest.approx(1.44)


@pytest.mark.parametrize(
    "label,session_date,expected_cutoff",
    [
        # Good Friday (2019-04-19 closed): Mon 2019-04-22 -> Wed 2019-04-17; Tue 2019-04-23 -> Thu 2019-04-18
        ("good_friday_mon", "2019-04-22", "2019-04-17"),
        ("good_friday_tue", "2019-04-23", "2019-04-18"),
        # Thanksgiving (2019-11-28 closed; 2019-11-29 early close open)
        ("thanksgiving_fri", "2019-11-29", "2019-11-26"),
        ("thanksgiving_mon", "2019-12-02", "2019-11-27"),
        ("thanksgiving_2026_mon", "2026-11-30", "2026-11-25"),
        # Christmas (2019-12-25 closed; 2019-12-24 early close open)
        ("christmas_thu", "2019-12-26", "2019-12-23"),
        ("christmas_fri", "2019-12-27", "2019-12-24"),
        # Exceptional mourning closure: Dec 5, 2018 (George H.W. Bush)
        ("mourning_2018_thu", "2018-12-06", "2018-12-03"),
        ("mourning_2018_fri", "2018-12-07", "2018-12-04"),
        # Exceptional mourning closure: Jan 9, 2025 (Jimmy Carter)
        ("mourning_2025_fri", "2025-01-10", "2025-01-07"),
        ("mourning_2025_mon", "2025-01-13", "2025-01-08"),
    ],
)
def test_holidays_and_exceptional_mourning_closures(label, session_date, expected_cutoff):
    assert pit_cutoff_for_session(session_date).isoformat() == expected_cutoff, label

    # Place one value at expected_cutoff and a decoy value on the very next session;
    # the PIT join must strictly pick expected_cutoff and reject the decoy.
    next_session = shift_sessions(expected_cutoff, 1).isoformat()
    vintages = pd.DataFrame(
        [
            {"observation_date": expected_cutoff, "vintage_date": expected_cutoff, "value": 2.10},
            {"observation_date": next_session, "vintage_date": next_session, "value": 8.88},
        ]
    )
    joined = join_alfred_pit(vintages, [session_date])
    assert joined.iloc[0]["cutoff_date"] == expected_cutoff
    assert joined.iloc[0]["observation_date"] == expected_cutoff
    assert joined.iloc[0]["value"] == pytest.approx(2.10)


@pytest.mark.parametrize("closure_day", ["2019-04-19", "2019-11-28", "2019-12-25", "2018-12-05", "2025-01-09"])
def test_non_xnys_holidays_and_mourning_days_rejected(closure_day):
    with pytest.raises(ValueError, match="not an XNYS session"):
        pit_cutoff_for_session(closure_day)


def test_missing_release_carries_forward_without_lookahead():
    # Columbus Day (2016-10-10): NYSE open, federal bond/H.15 release missing (".").
    raw_obs = [
        {"date": "2016-10-07", "realtime_start": "2016-10-07", "realtime_end": "9999-12-31", "value": "0.32"},
        {"date": "2016-10-10", "realtime_start": "2016-10-10", "realtime_end": "9999-12-31", "value": "."},
        {"date": "2016-10-11", "realtime_start": "2016-10-11", "realtime_end": "9999-12-31", "value": "0.35"},
    ]
    vintages = parse_alfred_observations(raw_obs, series_id="DTB3")
    assert bool(vintages.loc[vintages["observation_date"] == "2016-10-10", "is_missing_release"].iloc[0])

    # Session 2016-10-12 -> cutoff NYSE(t-2) = 2016-10-10 (missing ".");
    # must carry forward 2016-10-07 (0.32) and NOT peek ahead to 2016-10-11 (0.35).
    # Session 2016-10-13 -> cutoff NYSE(t-2) = 2016-10-11 -> selects 0.35.
    joined = join_alfred_pit(vintages, ["2016-10-12", "2016-10-13"])

    row_cf = joined.iloc[0]
    assert row_cf["cutoff_date"] == "2016-10-10"
    assert row_cf["observation_date"] == "2016-10-07"
    assert row_cf["value"] == pytest.approx(0.32)
    assert bool(row_cf["carried_forward"]) is True
    assert bool(row_cf["missing_release_on_cutoff"]) is True

    row_next = joined.iloc[1]
    assert row_next["cutoff_date"] == "2016-10-11"
    assert row_next["observation_date"] == "2016-10-11"
    assert row_next["value"] == pytest.approx(0.35)
    assert bool(row_next["carried_forward"]) is False
    assert bool(row_next["missing_release_on_cutoff"]) is False


def test_revision_to_missing_carries_forward_prior_date_not_superseded_value():
    # Observation 2016-10-07 first prints 0.32 on 2016-10-07, then is retracted to "." on 2016-10-10.
    vintages = pd.DataFrame(
        [
            {"observation_date": "2016-10-06", "vintage_date": "2016-10-06", "realtime_end": "9999-12-31", "value": 0.30},
            {"observation_date": "2016-10-07", "vintage_date": "2016-10-07", "realtime_end": "2016-10-09", "value": 0.32},
            {"observation_date": "2016-10-07", "vintage_date": "2016-10-10", "realtime_end": "9999-12-31", "value": np.nan},
        ]
    )
    # 2016-10-11 -> cutoff 2016-10-07 (sees 0.32); 2016-10-12 -> cutoff 2016-10-10 (retracted -> carries forward 0.30)
    joined = join_alfred_pit(vintages, ["2016-10-11", "2016-10-12"])
    assert joined.iloc[0]["value"] == pytest.approx(0.32)
    assert joined.iloc[1]["observation_date"] == "2016-10-06"
    assert joined.iloc[1]["value"] == pytest.approx(0.30)


def test_later_historical_revision_anti_leakage_and_naive_shift_failure():
    """CRITICAL: Prove V1 returned before revision vintage v2, V2 only at/after v2,
    and prove a naive 2-row shift of latest-revised FRED data FAILS this test.
    """
    # Observation date d = 2016-05-03 initially published as V1 = 0.25 on v1 = 2016-05-04,
    # then revised to V2 = 0.31 on v2 = 2016-05-12.
    # No newer finite observations occur between 2016-05-04 and 2016-05-12 (missing releases)
    # so observation date d remains the latest eligible observation across the revision boundary.
    v1_val = 0.25
    v2_val = 0.31
    vintages = pd.DataFrame(
        [
            {"observation_date": "2016-05-02", "vintage_date": "2016-05-03", "realtime_end": "9999-12-31", "value": 0.22},
            # Initial release V1 on v1 = 2016-05-04 (active through 2016-05-11)
            {"observation_date": "2016-05-03", "vintage_date": "2016-05-04", "realtime_end": "2016-05-11", "value": v1_val},
            # Later historical revision V2 published on v2 = 2016-05-12
            {"observation_date": "2016-05-03", "vintage_date": "2016-05-12", "realtime_end": "9999-12-31", "value": v2_val},
        ]
    )

    # Map sessions -> NYSE(t-2) cutoffs:
    # - 2016-05-05 -> cutoff 2016-05-03 (< v1=2016-05-04 -> sees 2016-05-02 = 0.22)
    # - 2016-05-06 -> cutoff 2016-05-04 (v1 <= cutoff < v2 -> MUST return V1 = 0.25)
    # - 2016-05-13 -> cutoff 2016-05-11 (v1 <= cutoff < v2 -> MUST still return V1 = 0.25)
    # - 2016-05-16 -> cutoff 2016-05-12 (cutoff >= v2 -> MUST now return V2 = 0.31)
    test_sessions = ["2016-05-05", "2016-05-06", "2016-05-13", "2016-05-16"]
    joined = join_alfred_pit(vintages, test_sessions)

    # Pre-v1: 2016-05-03 observation not yet published as of 2016-05-03
    assert joined.iloc[0]["cutoff_date"] == "2016-05-03"
    assert joined.iloc[0]["observation_date"] == "2016-05-02"
    assert joined.iloc[0]["value"] == pytest.approx(0.22)

    # Window v1 <= NYSE(t-2) < v2: MUST return pre-revision V1
    assert joined.iloc[1]["cutoff_date"] == "2016-05-04"
    assert joined.iloc[1]["vintage_date"] == "2016-05-04"
    assert joined.iloc[1]["value"] == pytest.approx(v1_val)

    assert joined.iloc[2]["cutoff_date"] == "2016-05-11"
    assert joined.iloc[2]["vintage_date"] == "2016-05-04"
    assert joined.iloc[2]["value"] == pytest.approx(v1_val)

    # At/after v2: MUST return revised V2
    assert joined.iloc[3]["cutoff_date"] == "2016-05-12"
    assert joined.iloc[3]["vintage_date"] == "2016-05-12"
    assert joined.iloc[3]["value"] == pytest.approx(v2_val)

    # Explicit negative assertion: naive 2-row shift of latest-revised FRED FAILS anti-leakage!
    naive_out = _naive_latest_revised_2row_shift(vintages, test_sessions, shift_rows=2)
    # Naive shift sees the revised V2 = 0.31 as early as 2016-05-05, 2016-05-06, and 2016-05-13!
    assert naive_out["2016-05-06"] == pytest.approx(v2_val)
    assert naive_out["2016-05-13"] == pytest.approx(v2_val)
    with pytest.raises(AssertionError):
        assert naive_out["2016-05-06"] == pytest.approx(v1_val)


def test_join_rejects_naive_table_without_vintage_date_and_empty_history():
    naive_df = pd.DataFrame({"observation_date": ["2016-05-02"], "value": [0.22]})
    with pytest.raises(AlfredVintageError, match="vintage_date"):
        join_alfred_pit(naive_df, ["2016-05-05"])

    future_only = pd.DataFrame(
        [{"observation_date": "2016-05-10", "vintage_date": "2016-05-11", "value": 0.25}]
    )
    with pytest.raises(AlfredVintageError, match="No eligible ALFRED vintage"):
        join_alfred_pit(future_only, ["2016-05-05"])


def test_coalesce_vintage_chunks_merges_unchanged_and_preserves_revisions():
    chunked = parse_alfred_observations(
        [
            {"date": "2017-12-28", "realtime_start": "2017-12-29", "realtime_end": "2017-12-31", "value": "1.38"},
            {"date": "2017-12-28", "realtime_start": "2018-01-01", "realtime_end": "2018-01-02", "value": "1.38"},
            {"date": "2017-12-28", "realtime_start": "2018-01-03", "realtime_end": "2021-12-31", "value": "1.40"},
            {"date": "2017-12-28", "realtime_start": "2022-01-01", "realtime_end": "2026-11-30", "value": "1.40"},
        ],
        series_id="DTB3",
    )
    merged = coalesce_vintage_chunks(chunked)
    assert len(merged) == 2
    assert merged.iloc[0]["vintage_date"] == "2017-12-29"
    assert merged.iloc[0]["realtime_end"] == "2018-01-02"
    assert merged.iloc[0]["value"] == pytest.approx(1.38)
    assert merged.iloc[1]["vintage_date"] == "2018-01-03"
    assert merged.iloc[1]["realtime_end"] == "2026-11-30"
    assert merged.iloc[1]["value"] == pytest.approx(1.40)


@pytest.mark.parametrize("series_id", ["DTB3", "T10Y2Y"])
def test_live_warmup_alfred_parquets_satisfy_pit_and_isolation_bounds(series_id):
    warm_path = REPO_ROOT / "data" / "warmup" / f"{series_id}_warmup.parquet"
    assert warm_path.is_file(), f"Missing warm-up ALFRED artifact: {warm_path}"
    df = pd.read_parquet(warm_path)

    expected_sessions = [
        d.isoformat()
        for d in xnys_sessions(
            LOCK.get("calendar.download_buffer_start"),
            LOCK.get("calendar.warmup_end"),
        )
    ]
    assert len(df) == len(expected_sessions) == 840
    assert df["session_date"].tolist() == expected_sessions
    assert not df["value"].isna().any()
    assert np.all(np.isfinite(df["value"].to_numpy(dtype=np.float64)))

    # Strict PIT & warm-up isolation bounds across every row
    warmup_end = LOCK.get("calendar.warmup_end")
    for col in ("session_date", "cutoff_date", "observation_date", "vintage_date"):
        assert str(df[col].max()) <= warmup_end
    assert "realtime_end" not in df.columns
    assert (df["observation_date"] <= df["cutoff_date"]).all()
    assert (df["vintage_date"] <= df["cutoff_date"]).all()

    # Spot-check NYSE(t-2) exactness on sample warmup boundaries (including Mondays & post-holiday)
    sample_check = df.iloc[[0, 1, 10, 100, -1]]
    for _, row in sample_check.iterrows():
        assert row["cutoff_date"] == shift_sessions(row["session_date"], -2).isoformat()
