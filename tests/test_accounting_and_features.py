"""Comprehensive tests for production accounting ledger, fixed-point solver, and 17:00 ET features."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from apex_quant.accounting import (
    NEXT_OPEN_EXECUTION_MODE,
    build_drifting_sleeve_series,
    compute_drifting_sleeve_label,
    compute_dtb3_session_growth,
    load_accounting_config,
    simulate_fixed_share_moc,
    simulate_phase_portfolio,
    solve_post_cost_nav_rebalance,
)
from apex_quant.features import (
    DEFAULT_WARMUP_FEATURES_PATH,
    FEATURE_COLUMNS,
    build_feature_matrix,
    export_warmup_features,
    load_feature_config,
    load_warmup_inputs,
)
from apex_quant.isolation import VaultIsolationError, dev_read_parquet
from apex_quant.protocol_loader import REPO_ROOT

VECTOR_DIR = REPO_ROOT / "data" / "test_vectors"


def _build_warmup_phase_schedule(dates: list[str], phase_k: int, n_trades: int = 8) -> pd.DataFrame:
    """Build a valid non-overlapping 5-session trade schedule inside warm-up dates only."""
    hold = 5
    start_idx = 20 + phase_k
    rows = []
    for t_num in range(1, n_trades + 1):
        freeze_i = start_idx + (t_num - 1) * hold
        entry_i = freeze_i + 1
        exit_i = entry_i + hold
        rows.append(
            {
                "phase_k": phase_k,
                "trade_num": t_num,
                "freeze_date": dates[freeze_i],
                "entry_moc_date": dates[entry_i],
                "exit_maturity_date": dates[exit_i],
                "return_end_dates": dates[entry_i + 1 : exit_i + 1],
                "is_defensive_scheduled": False,
            }
        )
    return pd.DataFrame(rows)


def _synthetic_market_slice(n_days: int = 40) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build synthetic XNYS-like sessions with weekend/holiday gaps, dividends, and known prices."""
    # Calendar dates including Mon-Fri plus a 4-day holiday gap and 2-day holiday gap.
    raw_dates: list[str] = []
    d = dt.date(2017, 1, 3)
    holidays = {dt.date(2017, 1, 16), dt.date(2017, 2, 20), dt.date(2017, 2, 2)}
    while len(raw_dates) < n_days:
        if d.weekday() < 5 and d not in holidays:
            raw_dates.append(d.isoformat())
        d += dt.timedelta(days=1)

    idx = pd.Index(raw_dates, name="session_date")
    t = np.arange(n_days, dtype=float)
    spy_close = 220.0 + 0.4 * t + 1.5 * np.sin(t / 3.0)
    tlt_close = 120.0 - 0.1 * t + 0.9 * np.cos(t / 4.0)
    spy_open = spy_close * (1.0 - 0.002 * np.cos(t))
    tlt_open = tlt_close * (1.0 + 0.0015 * np.sin(t))

    spy_div = np.zeros(n_days)
    tlt_div = np.zeros(n_days)
    spy_div[12] = 1.15
    tlt_div[18] = 0.28

    spy_df = pd.DataFrame(
        {
            "Open": spy_open,
            "High": np.maximum(spy_open, spy_close) * 1.005,
            "Low": np.minimum(spy_open, spy_close) * 0.995,
            "Close": spy_close,
            "Dividends": spy_div,
            "Capital Gains": np.zeros(n_days),
        },
        index=idx,
    )
    tlt_df = pd.DataFrame(
        {
            "Open": tlt_open,
            "High": np.maximum(tlt_open, tlt_close) * 1.004,
            "Low": np.minimum(tlt_open, tlt_close) * 0.996,
            "Close": tlt_close,
            "Dividends": tlt_div,
            "Capital Gains": np.zeros(n_days),
        },
        index=idx,
    )
    dtb3_df = pd.DataFrame(
        {"session_date": raw_dates, "value": 4.50 + 0.02 * np.sin(t / 5.0)},
    )
    sched = _build_warmup_phase_schedule(raw_dates, phase_k=0, n_trades=3)
    # Use start_idx=2 for shorter synthetic fixture
    rows = []
    for t_num in range(1, 5):
        f_i = 2 + (t_num - 1) * 5
        e_i = f_i + 1
        x_i = e_i + 5
        rows.append(
            {
                "phase_k": 0,
                "trade_num": t_num,
                "freeze_date": raw_dates[f_i],
                "entry_moc_date": raw_dates[e_i],
                "exit_maturity_date": raw_dates[x_i],
                "return_end_dates": raw_dates[e_i + 1 : x_i + 1],
                "is_defensive_scheduled": False,
            }
        )
    sched = pd.DataFrame(rows)
    return spy_df, tlt_df, dtb3_df, sched


# ------------------------------------------- accounting primitives & guards

def test_drifting_sleeve_label_rejects_all_signed_mutation_guards():
    payload = json.loads((VECTOR_DIR / "label_drifting_sleeve_vector.json").read_text(encoding="utf-8"))
    y = compute_drifting_sleeve_label(
        payload["sessions"], initial_sleeve_value=payload["conventions"]["initial_sleeve_value_V0"]
    )
    assert y == pytest.approx(payload["expected"]["y_t"], rel=1e-13)
    for guard_name, bad_y in payload["mutation_guards_must_not_match"].items():
        assert abs(y - bad_y) > 1e-6, f"Matched wrong convention {guard_name}"


def test_post_cost_solver_exact_kink_and_boundary_validation():
    # Exact kink: initial holdings already match target weights at c=5 bps -> zero turnover & cost
    res = solve_post_cost_nav_rebalance(
        N_pre=100_000.0,
        x0_spy=45_000.0,
        x0_tlt=30_000.0,
        cash0=25_000.0,
        a_t=0.75,
        w_spy=0.45,
        w_tlt=0.30,
        c=0.0005,
    )
    assert res["N_post"] == pytest.approx(100_000.0, rel=1e-15)
    assert res["total_turnover_dollars"] == pytest.approx(0.0, abs=1e-11)
    assert res["total_cost_dollars"] == pytest.approx(0.0, abs=1e-14)
    assert res["funding_breach"] is False
    assert res["funding_deficit_dollars"] == 0.0

    # Trust-boundary rejections
    with pytest.raises(ValueError, match="Pre-rebalance accounting mismatch"):
        solve_post_cost_nav_rebalance(100_000.0, 50_000.0, 40_000.0, 0.0, 1.0, 0.6, 0.4, 0.0005)
    with pytest.raises(ValueError, match="must equal a_t"):
        solve_post_cost_nav_rebalance(100_000.0, 0.0, 0.0, 100_000.0, 0.75, 0.6, 0.4, 0.0005)
    with pytest.raises(ValueError, match="must lie in"):
        solve_post_cost_nav_rebalance(100_000.0, 0.0, 0.0, 100_000.0, 1.2, 0.72, 0.48, 0.0005)


def test_drifting_sleeve_series_matches_label_function_on_warmup_data():
    inputs = load_warmup_inputs()
    dates = [ts.strftime("%Y-%m-%d") for ts in inputs["SPY"].index]
    sched = _build_warmup_phase_schedule(dates, phase_k=0, n_trades=10)

    daily = build_drifting_sleeve_series(inputs["SPY"], inputs["TLT"])
    by_trade = build_drifting_sleeve_series(inputs["SPY"], inputs["TLT"], schedule_df=sched)

    for row in by_trade.itertuples(index=False):
        assert row.y_t == pytest.approx(daily.loc[row.freeze_date, "y_t"], rel=1e-13)
        assert row.y_t > 0.0


# ------------------------------------ multi-phase portfolio ledger identities

@pytest.mark.parametrize("phase_k", [0, 1, 2, 3, 4])
def test_multiphase_ledger_identities_and_cost_schedules_on_warmup(phase_k):
    inputs = load_warmup_inputs()
    dates = [ts.strftime("%Y-%m-%d") for ts in inputs["SPY"].index]
    sched = _build_warmup_phase_schedule(dates, phase_k=phase_k, n_trades=12)

    # Varying allocations across [0.0, 1.0] to exercise buys, sells, sign flips, and full cash
    pattern = [0.85, 0.50, 1.00, 0.65, 0.00, 0.75, 0.90, 0.40, 1.00, 0.30, 0.80, 0.60]
    allocs = {d: pattern[i] for i, d in enumerate(sched["freeze_date"].tolist())}

    final_navs: dict[float, float] = {}
    for bps in (0.0, 5.0, 10.0, 20.0):
        res = simulate_phase_portfolio(
            sched,
            inputs["SPY"],
            inputs["TLT"],
            inputs["DTB3"],
            allocs,
            phase_k=phase_k,
            cost_bps=bps,
            initial_nav=100_000.0,
        )
        ledger = res["daily_ledger"]
        tlog = res["trade_log"]
        summary = res["summary"]

        # Exact row count & zero-time return prohibition
        assert len(tlog) == 12
        assert len(ledger) == 12 * 5
        assert ledger["session_date"].is_unique
        assert ledger["session_date"].is_monotonic_increasing

        # Shares_Value + Cash == NAV within 1e-12 on every single day
        lhs = ledger["spy_value"] + ledger["tlt_value"] + ledger["cash"]
        diff = (lhs - ledger["nav"]).abs()
        assert (diff <= 1e-12 * ledger["nav"].abs().clip(lower=1.0)).all()
        assert summary["max_accounting_residual"] <= 1e-12 * ledger["nav"].max()

        # Exact net return compounding with zero artificial zero-time returns
        compounded = float(np.prod(1.0 + ledger["net_return"].to_numpy(dtype=float)))
        assert compounded == pytest.approx(summary["final_nav"] / summary["initial_nav"], rel=1e-12)

        # Turnover and cost parity
        c = bps / 10_000.0
        assert (tlog["cost_dollars"] - c * tlog["turnover_dollars"]).abs().max() <= 1e-11
        assert summary["total_cost_dollars"] == pytest.approx(c * summary["total_turnover_dollars"], rel=1e-12, abs=1e-12)
        if bps == 0.0:
            assert summary["total_cost_dollars"] == 0.0
            assert np.allclose(ledger["gross_return"], ledger["net_return"], rtol=0.0, atol=1e-15)
        else:
            # On rebalance day 1, net return is strictly lower than gross return when turnover > 0
            rebal_days = ledger.loc[ledger["rebalance_occurred"]]
            assert (rebal_days["net_return"] < rebal_days["gross_return"]).all()
            non_rebal = ledger.loc[~ledger["rebalance_occurred"]]
            assert np.allclose(non_rebal["gross_return"], non_rebal["net_return"], rtol=0.0, atol=1e-15)

        final_navs[bps] = summary["final_nav"]

    # Monotonic cost impact: 0 bps > 5 bps > 10 bps > 20 bps
    assert final_navs[0.0] > final_navs[5.0] > final_navs[10.0] > final_navs[20.0]


def test_ledger_dtb3_weekend_and_holiday_compounding_without_double_lag():
    spy_df, tlt_df, dtb3_df, sched = _synthetic_market_slice()
    # 100% cash portfolio isolates exact DTB3 compounding across 1-, 2-, 3-, and 4-day calendar gaps.
    allocs = {d: 0.0 for d in sched["freeze_date"].tolist()}
    res = simulate_phase_portfolio(
        sched,
        spy_df,
        tlt_df,
        dtb3_df,
        allocs,
        phase_k=0,
        cost_bps=5.0,
        initial_nav=100_000.0,
    )
    ledger = res["daily_ledger"]
    dtb3_map = dict(zip(dtb3_df["session_date"], dtb3_df["value"]))

    assert res["summary"]["total_turnover_dollars"] == 0.0
    assert res["summary"]["total_cost_dollars"] == 0.0

    # Verify every single day's cash accrual uses dtb3[s] as-is (no extra shift) and exact calendar gap.
    prev_d = sched.iloc[0]["entry_moc_date"]
    gaps_seen: set[int] = set()
    for row in ledger.itertuples(index=False):
        gap = (dt.date.fromisoformat(row.session_date) - dt.date.fromisoformat(prev_d)).days
        gaps_seen.add(gap)
        expected_g = compute_dtb3_session_growth(dtb3_map[row.session_date], gap)
        assert row.cash_growth == pytest.approx(expected_g, rel=1e-14, abs=1e-16)
        assert row.net_return == pytest.approx(expected_g, rel=1e-11, abs=1e-15)
        prev_d = row.session_date
    # Synthetic calendar covers weekday (1), midweek holiday (2), weekend (3), and Monday holiday (4).
    assert {1, 2, 3, 4}.issubset(gaps_seen)


def test_fixed_share_mode_logs_funding_breach_without_silent_resizing():
    spy_df, tlt_df, dtb3_df, sched = _synthetic_market_slice()
    # Engineer a +5% overnight gap up from Trade 1 freeze -> entry_moc to force a cash deficit at a_t = 1.0.
    f1 = sched.iloc[0]["freeze_date"]
    e1 = sched.iloc[0]["entry_moc_date"]
    spy_df = spy_df.copy()
    tlt_df = tlt_df.copy()
    spy_df.loc[e1, "Close"] = spy_df.loc[f1, "Close"] * 1.05
    tlt_df.loc[e1, "Close"] = tlt_df.loc[f1, "Close"] * 1.02

    allocs = {d: (1.0 if i == 0 else 0.5) for i, d in enumerate(sched["freeze_date"].tolist())}
    cfg = load_accounting_config()
    res = simulate_phase_portfolio(
        sched,
        spy_df,
        tlt_df,
        dtb3_df,
        allocs,
        phase_k=0,
        cost_bps=5.0,
        execution_mode=cfg.sensitivity_execution,
        initial_nav=100_000.0,
    )
    t1 = res["trade_log"].iloc[0]
    ledger = res["daily_ledger"]

    # Cross-check Trade 1 exactly against standalone simulate_fixed_share_moc
    dtb3_map = dict(zip(dtb3_df["session_date"], dtb3_df["value"]))
    gap_on = (dt.date.fromisoformat(e1) - dt.date.fromisoformat(f1)).days
    g_on = compute_dtb3_session_growth(dtb3_map[e1], gap_on)
    expected = simulate_fixed_share_moc(
        cash_t=100_000.0,
        x0_spy=0.0,
        x0_tlt=0.0,
        a_t=1.0,
        c=0.0005,
        spy_close_t=float(spy_df.loc[f1, "Close"]),
        tlt_close_t=float(tlt_df.loc[f1, "Close"]),
        spy_close_t1=float(spy_df.loc[e1, "Close"]),
        tlt_close_t1=float(tlt_df.loc[e1, "Close"]),
        overnight_cash_growth_t_to_t1=g_on,
    )
    assert expected["funding_breach"] is True
    assert expected["funding_deficit_dollars"] > 1_000.0
    assert bool(t1["funding_breach"]) is True
    assert t1["funding_deficit_dollars"] == pytest.approx(expected["funding_deficit_dollars"], rel=1e-13)
    assert t1["N_post"] == pytest.approx(expected["N_post"], rel=1e-13)
    # Frozen share quantities must match unresized orders on Day 1 (before any later ex-div)
    day1 = ledger.iloc[0]
    assert day1["spy_shares"] == pytest.approx(expected["frozen_shares"]["SPY"], rel=1e-14)
    assert day1["tlt_shares"] == pytest.approx(expected["frozen_shares"]["TLT"], rel=1e-14)
    # Accounting identity Shares_Value + Cash == NAV still holds on every day
    diff = ((ledger["spy_value"] + ledger["tlt_value"] + ledger["cash"]) - ledger["nav"]).abs()
    assert (diff <= 1e-12 * ledger["nav"].abs().clip(lower=1.0)).all()


def test_next_open_execution_captures_exact_open_to_close_segment():
    spy_df, tlt_df, dtb3_df, sched = _synthetic_market_slice()
    allocs = {d: 0.8 if i % 2 == 0 else 0.4 for i, d in enumerate(sched["freeze_date"].tolist())}
    res = simulate_phase_portfolio(
        sched,
        spy_df,
        tlt_df,
        dtb3_df,
        allocs,
        phase_k=0,
        cost_bps=5.0,
        execution_mode=NEXT_OPEN_EXECUTION_MODE,
        initial_nav=100_000.0,
    )
    ledger = res["daily_ledger"]
    tlog = res["trade_log"]
    # Books entry_1 open-to-close plus every close-to-close session through final exit_maturity_date.
    assert len(ledger) == len(tlog) * 5 + 1
    assert ledger["session_date"].iloc[0] == sched.iloc[0]["entry_moc_date"]
    assert ledger["session_date"].iloc[-1] == sched.iloc[-1]["exit_maturity_date"]
    assert ledger["session_date"].is_unique
    assert ledger["session_date"].is_monotonic_increasing

    # Verify Trade 1 exact open-to-close segment
    e1 = sched.iloc[0]["entry_moc_date"]
    a1 = allocs[sched.iloc[0]["freeze_date"]]
    rebal1 = solve_post_cost_nav_rebalance(
        100_000.0, 0.0, 0.0, 100_000.0, a1, 0.6 * a1, 0.4 * a1, 0.0005
    )
    q_spy = rebal1["post_spy_dollars"] / float(spy_df.loc[e1, "Open"])
    q_tlt = rebal1["post_tlt_dollars"] / float(tlt_df.loc[e1, "Open"])
    nav_e1_close = q_spy * float(spy_df.loc[e1, "Close"]) + q_tlt * float(tlt_df.loc[e1, "Close"]) + rebal1["post_cash"]
    expected_otc = nav_e1_close / rebal1["N_post"] - 1.0
    assert tlog.iloc[0]["open_to_close_return"] == pytest.approx(expected_otc, rel=1e-13)
    assert ledger.iloc[0]["nav"] == pytest.approx(nav_e1_close, rel=1e-13)

    # Exact compounding and daily accounting identity
    compounded = float(np.prod(1.0 + ledger["net_return"].to_numpy(dtype=float)))
    assert compounded == pytest.approx(res["summary"]["final_nav"] / 100_000.0, rel=1e-12)
    diff = ((ledger["spy_value"] + ledger["tlt_value"] + ledger["cash"]) - ledger["nav"]).abs()
    assert (diff <= 1e-12 * ledger["nav"].abs().clip(lower=1.0)).all()


def test_next_open_books_final_trade_terminal_session_close_to_close():
    """Regression for Phase 2 Gate Note §9.2: final trade's ret_dates[-1] is booked cleanly."""
    spy_df, tlt_df, dtb3_df, sched = _synthetic_market_slice()
    # Add a dividend on the very last session to verify terminal dividend + DTB3 booking too.
    last_exit = sched.iloc[-1]["exit_maturity_date"]
    prev_last = sched.iloc[-1]["return_end_dates"][-2]
    spy_df = spy_df.copy()
    spy_df.loc[last_exit, "Dividends"] = 0.75

    allocs = {d: 0.75 for d in sched["freeze_date"].tolist()}
    res = simulate_phase_portfolio(
        sched,
        spy_df,
        tlt_df,
        dtb3_df,
        allocs,
        phase_k=0,
        cost_bps=5.0,
        execution_mode=NEXT_OPEN_EXECUTION_MODE,
        initial_nav=100_000.0,
    )
    ledger = res["daily_ledger"]
    penult = ledger.iloc[-2]
    term = ledger.iloc[-1]

    assert penult["session_date"] == prev_last
    assert term["session_date"] == last_exit
    assert term["rebalance_occurred"] is False or bool(term["rebalance_occurred"]) is False
    assert term["turnover_dollars"] == 0.0
    assert term["cost_dollars"] == 0.0

    # Independently compute terminal close-to-close holdings, DTB3 accrual, and NAV.
    prev_spy_c = float(spy_df.loc[prev_last, "Close"])
    term_spy_c = float(spy_df.loc[last_exit, "Close"])
    term_tlt_c = float(tlt_df.loc[last_exit, "Close"])
    expected_q_spy = float(penult["spy_shares"]) * (prev_spy_c / (prev_spy_c - 0.75))
    expected_q_tlt = float(penult["tlt_shares"])
    dtb3_map = dict(zip(dtb3_df["session_date"], dtb3_df["value"]))
    gap = (dt.date.fromisoformat(last_exit) - dt.date.fromisoformat(prev_last)).days
    g_cash = compute_dtb3_session_growth(dtb3_map[last_exit], gap)
    expected_cash = float(penult["cash"]) * (1.0 + g_cash)
    expected_nav = expected_q_spy * term_spy_c + expected_q_tlt * term_tlt_c + expected_cash
    expected_ret = expected_nav / float(penult["nav"]) - 1.0

    assert term["spy_shares"] == pytest.approx(expected_q_spy, rel=1e-14)
    assert term["tlt_shares"] == pytest.approx(expected_q_tlt, rel=1e-14)
    assert term["cash"] == pytest.approx(expected_cash, rel=1e-14)
    assert term["nav"] == pytest.approx(expected_nav, rel=1e-14)
    assert term["gross_return"] == pytest.approx(expected_ret, rel=1e-14)
    assert term["net_return"] == pytest.approx(expected_ret, rel=1e-14)
    assert res["summary"]["final_nav"] == pytest.approx(expected_nav, rel=1e-14)
    assert res["summary"]["n_daily_rows"] == len(sched) * 5 + 1


# ------------------------------------ feature causality & warm-up matrix proof

@pytest.mark.parametrize("cutoff_date", ["2015-03-16", "2016-06-24", "2017-10-16"])
def test_strict_feature_causality_perturbing_future_leaves_history_identical(cutoff_date):
    """Perturbing ANY price, VIX, DTB3, or T10Y2Y at > t leaves all features <= t bit-for-bit identical."""
    inputs = load_warmup_inputs()
    base = build_feature_matrix(
        inputs["SPY"],
        inputs["TLT"],
        inputs["VIX"],
        inputs["DTB3"],
        inputs["T10Y2Y"],
        include_labels=False,
    )

    spy_p = inputs["SPY"].copy()
    tlt_p = inputs["TLT"].copy()
    vix_p = inputs["VIX"].copy()
    dtb3_p = inputs["DTB3"].copy()
    t10_p = inputs["T10Y2Y"].copy()

    cutoff_ts = pd.Timestamp(cutoff_date)
    # Apply large shocks strictly after cutoff_date (t+1 and later)
    for frame, mult in ((spy_p, 1.35), (tlt_p, 0.72)):
        mask = frame.index > cutoff_ts
        assert mask.any()
        for col in ("Open", "High", "Low", "Close", "Adj Close"):
            frame.loc[mask, col] = frame.loc[mask, col] * mult
        # Zero future dividends on the perturbed tail and drop Adj Close so raw Close/Div path is tested
        frame.loc[mask, "Dividends"] = 0.0
    spy_p = spy_p.drop(columns=["Adj Close"])
    tlt_p = tlt_p.drop(columns=["Adj Close"])

    vix_p.loc[vix_p.index > cutoff_ts, "Close"] *= 2.5
    dtb3_p.loc[dtb3_p["session_date"] > cutoff_date, "value"] += 3.25
    t10_p.loc[t10_p["session_date"] > cutoff_date, "value"] -= 1.75

    perturbed = build_feature_matrix(
        spy_p,
        tlt_p,
        vix_p,
        dtb3_p,
        t10_p,
        include_labels=False,
    )

    # Every single feature row <= cutoff_date must be bit-for-bit identical
    pd.testing.assert_frame_equal(
        base.loc[:cutoff_date],
        perturbed.loc[:cutoff_date],
        check_exact=True,
    )
    # Sanity check: post-cutoff rows actually changed so the perturbation was non-trivial
    assert not base.loc[cutoff_date:].equals(perturbed.loc[cutoff_date:])


def test_features_consume_pit_macro_as_is_without_double_lag_and_reject_missing_vix():
    inputs = load_warmup_inputs()
    feats = build_feature_matrix(
        inputs["SPY"],
        inputs["TLT"],
        inputs["VIX"],
        inputs["DTB3"],
        inputs["T10Y2Y"],
        include_labels=False,
    )
    dtb3_expected = pd.Series(
        inputs["DTB3"]["value"].to_numpy(dtype=float),
        index=pd.Index(inputs["DTB3"]["session_date"].astype(str), name="session_date"),
        name="dtb3_level",
    )
    t10_expected = pd.Series(
        inputs["T10Y2Y"]["value"].to_numpy(dtype=float),
        index=pd.Index(inputs["T10Y2Y"]["session_date"].astype(str), name="session_date"),
        name="t10y2y_level",
    )
    pd.testing.assert_series_equal(feats["dtb3_level"], dtb3_expected, check_exact=True)
    pd.testing.assert_series_equal(feats["t10y2y_level"], t10_expected, check_exact=True)

    # Missing VIX must hard-fail (never silent ffill)
    vix_bad = inputs["VIX"].copy()
    vix_bad.iloc[100, vix_bad.columns.get_loc("Close")] = math.nan
    with pytest.raises(ValueError, match="VIX Close"):
        build_feature_matrix(inputs["SPY"], inputs["TLT"], vix_bad, inputs["DTB3"], inputs["T10Y2Y"])


def test_warmup_loader_blocks_vault_heldout_in_dev_mode(monkeypatch):
    monkeypatch.delenv("APEX_ENV", raising=False)
    with pytest.raises(VaultIsolationError):
        load_warmup_inputs(warmup_dir=REPO_ROOT / "vault_heldout" / "raw")


def test_warmup_features_parquet_bounds_rows_and_zero_nans(tmp_path):
    cfg = load_feature_config()
    assert DEFAULT_WARMUP_FEATURES_PATH.is_file()

    disk_df = dev_read_parquet(DEFAULT_WARMUP_FEATURES_PATH)
    # Exact 755 core warm-up sessions 2015-01-02..2017-12-29
    assert len(disk_df) == cfg.expected_warmup_sessions == 755
    assert disk_df.index.min() == cfg.warmup_start == "2015-01-02"
    assert disk_df.index.max() == cfg.warmup_end == "2017-12-29"
    assert disk_df.index.is_unique and disk_df.index.is_monotonic_increasing

    # Zero NaNs across all 41 causal features on all 755 core warm-up sessions
    assert list(FEATURE_COLUMNS) == [c for c in FEATURE_COLUMNS if c in disk_df.columns]
    assert int(disk_df.loc[:, list(FEATURE_COLUMNS)].isna().sum().sum()) == 0
    assert np.all(np.isfinite(disk_df.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=float)))

    # Mature labels end strictly <= warmup_end; final 6 sessions have NaN y_t (no 2018 leakage)
    mature = disk_df.loc[disk_df["label_is_mature"]]
    immature = disk_df.loc[~disk_df["label_is_mature"]]
    assert len(mature) == 755 - (cfg.hold_sessions + 1) == 749
    assert len(immature) == cfg.hold_sessions + 1 == 6
    assert int(mature["y_t"].isna().sum()) == 0
    assert (mature["y_t"] >= 0.0).all()
    assert mature["exit_maturity_date"].max() <= cfg.warmup_end
    assert mature["entry_moc_date"].max() <= cfg.warmup_end
    assert immature["y_t"].isna().all()
    assert immature["exit_maturity_date"].isna().all()

    # Re-exporting to a temp path matches the persisted artifact identically
    rebuilt = export_warmup_features(output_path=tmp_path / "features_check.parquet")
    pd.testing.assert_frame_equal(disk_df, rebuilt, check_exact=True)
