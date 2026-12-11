"""Signed Phase 2 accounting vectors: hash integrity, tamper detection, invariants.

Vectors live in ``data/test_vectors/*_vector.json`` (Step 1, signed, read-only).

* Canonical ``vector_sha256`` check for every vector file.
* Negative tamper tests: every numeric leaf perturbed by +1e-4 (1 bp) and +1.0
  (1 share / 1 dollar), and every date perturbed by one day, must change the
  canonical hash.
* Self-contained invariants that re-derive expected values from each vector's
  own inputs (always active, no production code needed).
* ``TestProductionAccountingAgainstSignedVectors`` compares production
  ``apex_quant.accounting`` against the signed values. It skips until Step 3
  creates that module. Assumed API (to align with Step 3):

  - ``compute_drifting_sleeve_label(sessions, initial_sleeve_value) -> float``
  - ``solve_post_cost_nav_rebalance(N_pre, x0_spy, x0_tlt, cash0, a_t, w_spy, w_tlt, c) -> dict``
  - ``simulate_fixed_share_moc(cash_t, x0_spy, x0_tlt, a_t, c, spy_close_t, tlt_close_t,
    spy_close_t1, tlt_close_t1, overnight_cash_growth_t_to_t1) -> dict``
  - ``compute_dtb3_session_growth(d_pct, delta_calendar_days) -> float``
"""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import re
from pathlib import Path

import pytest

from apex_quant.manifest import content_sha256

ROOT = Path(__file__).resolve().parents[1]
VECTOR_DIR = ROOT / "data" / "test_vectors"
HASH_KEY = "vector_sha256"
NAMES = ("label_drifting_sleeve", "post_cost_nav", "cash_accrual_dtb3")
ASSETS = ("SPY", "TLT")
LABEL_WEIGHTS = {"SPY": 0.6, "TLT": 0.4}
LABEL_SESSIONS = ("t2", "t3", "t4", "t5", "t6")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

# Tolerances for values re-derived in float64 from the vector's own inputs.
# Declared file tolerances are used for direct comparisons where noted.
REL_TIGHT = 1e-12
REL_SHARES = 1e-14
RET_ABS = 1e-14  # float64 chain of returns; declared returns_abs 1e-15 is vs exact rationals
DTB3_REL = 1e-11
DTB3_ABS = 1e-16


# ---------------------------------------------------------------- helpers

def _load(name: str) -> dict:
    with open(VECTOR_DIR / f"{name}_vector.json", "r", encoding="utf-8") as fh:
        return json.load(fh)


def _canonical_sha256(payload: dict) -> str:
    """Task-spec rule. Identical to manifest.content_sha256 for ASCII-only files."""
    body = {k: v for k, v in payload.items() if k != HASH_KEY}
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _leaves(obj, path=()):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from _leaves(v, path + (k,))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _leaves(v, path + (i,))
    else:
        yield path, obj


def _body_leaves(payload):
    return [(p, v) for p, v in _leaves(payload) if not (p and p[0] == HASH_KEY)]


def _set_leaf(obj, path, value):
    for p in path[:-1]:
        obj = obj[p]
    obj[path[-1]] = value


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_date(v) -> bool:
    return isinstance(v, str) and DATE_RE.fullmatch(v) is not None


def _shift_date(v: str, days: int) -> str:
    return (dt.date.fromisoformat(v) + dt.timedelta(days=days)).isoformat()


def _gap_days(prev: str, cur: str) -> int:
    return (dt.date.fromisoformat(cur) - dt.date.fromisoformat(prev)).days


def _by_label(payload) -> dict:
    return {s["label"]: s for s in payload["sessions"]}


def _dtb3_growth(d_pct: float, delta: int):
    d = d_pct / 100.0
    P = 100.0 * (1.0 - d * 91.0 / 360.0)
    r = (100.0 / P) ** (1.0 / 91.0) - 1.0
    return P, r, (1.0 + r) ** delta - 1.0


def _post_cost_cases():
    return _load("post_cost_nav")["cases"]


def _post_cost_case(case_id: str) -> dict:
    return next(c for c in _post_cost_cases() if c["case_id"] == case_id)


def _is_idealized(case) -> bool:
    return case["execution"].startswith("idealized")


def _post_cost_pre_nav(case) -> float:
    return case["inputs"].get("N_pre", case["expected"].get("N_pre_t1"))


def _post_cost_cash0(case) -> float:
    inp = case["inputs"]
    if "cash0" in inp:
        return inp["cash0"]
    # prior-close fixed-share cases carry no cash0: cash is NAV less marked holdings
    return _post_cost_pre_nav(case) - inp.get("x0_spy", 0.0) - inp.get("x0_tlt", 0.0)


def _post_cost_idealized_ids():
    return [c["case_id"] for c in _post_cost_cases() if _is_idealized(c)]


def _post_cost_fixed_share_ids():
    return [c["case_id"] for c in _post_cost_cases() if not _is_idealized(c)]


def _dtb3_single_case_ids():
    return [c["case_id"] for c in _load("cash_accrual_dtb3")["cases"] if "d_pct" in c["inputs"]]


def _derive_label_path(p: dict) -> dict:
    """Re-derive shares, sleeve values, returns and y_t from ``sessions`` and conventions."""
    by = _by_label(p)
    V0 = p["conventions"]["initial_sleeve_value_V0"]
    shares = {a: LABEL_WEIGHTS[a] * V0 / by["t1"][f"{a}_close"] for a in ASSETS}
    out = {"shares": {"t1": dict(shares)}, "value": {"t1": V0}, "returns": {}}
    prev = "t1"
    for s in LABEL_SESSIONS:
        for a in ASSETS:
            div = by[s][f"{a}_dividends"]
            if div:
                close_prev = by[prev][f"{a}_close"]
                shares[a] *= close_prev / (close_prev - div)
        value = sum(shares[a] * by[s][f"{a}_close"] for a in ASSETS)
        out["shares"][s] = dict(shares)
        out["value"][s] = value
        out["returns"][s] = value / out["value"][prev] - 1.0
        prev = s
    out["y"] = sum(r * r for r in out["returns"].values())
    return out


# ----------------------------------------------------- canonical hash check

@pytest.mark.parametrize("name", NAMES)
def test_vector_sha256_matches_canonical_content(name):
    payload = _load(name)
    stored = payload[HASH_KEY]
    assert re.fullmatch(r"[0-9a-f]{64}", stored)
    assert payload["status"] == "SIGNED_READ_ONLY_DO_NOT_EDIT_EXPECTED_VALUES"
    assert _canonical_sha256(payload) == stored
    # Step 1 handoff / manifest.py convention must agree for these ASCII files.
    body = {k: v for k, v in payload.items() if k != HASH_KEY}
    assert content_sha256(body) == stored


# ------------------------------------------------------ negative tamper tests

@pytest.mark.parametrize("name", NAMES)
def test_every_numeric_and_date_leaf_tamper_breaks_canonical_hash(name):
    """+1e-4 (1 bp) and +1.0 (1 share/dollar) on every number, +1 day on every date."""
    payload = _load(name)
    stored = payload[HASH_KEY]

    survivors, checked = [], 0
    for path, value in _body_leaves(payload):
        mutations = []
        if _is_number(value):
            mutations = [("+1bp", value + 1e-4), ("+1share", value + 1.0)]
        elif _is_date(value):
            mutations = [("+1day", _shift_date(value, 1))]
        for label, new_value in mutations:
            mutated = copy.deepcopy(payload)
            _set_leaf(mutated, path, new_value)
            checked += 1
            if _canonical_sha256(mutated) == stored:
                survivors.append((path, label))

    assert checked > 0
    assert not survivors, f"tamper not detected at: {survivors}"


def test_label_y_t_one_bp_tamper_is_detected():
    payload = _load("label_drifting_sleeve")
    mutated = copy.deepcopy(payload)
    mutated["expected"]["y_t"] += 1e-4
    assert _canonical_sha256(mutated) != payload[HASH_KEY]


def test_post_cost_one_share_tamper_is_detected():
    payload = _load("post_cost_nav")
    mutated = copy.deepcopy(payload)
    mutated["cases"][0]["expected"]["N_post"] += 1.0
    assert _canonical_sha256(mutated) != payload[HASH_KEY]


def test_dtb3_one_date_tamper_is_detected():
    payload = _load("cash_accrual_dtb3")
    mutated = copy.deepcopy(payload)
    case = mutated["cases"][0]
    assert case["case_id"] == "standard_1_calendar_day"
    case["inputs"]["session"] = _shift_date(case["inputs"]["session"], 1)
    assert _canonical_sha256(mutated) != payload[HASH_KEY]


# ------------------------------------------------ label: drifting 60/40 sleeve

def test_label_initial_allocation_is_60_40_of_v0():
    p = _load("label_drifting_sleeve")
    e = p["expected"]
    V0 = p["conventions"]["initial_sleeve_value_V0"]
    by = _by_label(p)
    assert e["initial_dollars_t1"]["SPY"] == pytest.approx(0.6 * V0, rel=REL_TIGHT)
    assert e["initial_dollars_t1"]["TLT"] == pytest.approx(0.4 * V0, rel=REL_TIGHT)
    for a in ASSETS:
        assert e["initial_shares_t1"][a] * by["t1"][f"{a}_close"] == pytest.approx(
            e["initial_dollars_t1"][a], rel=REL_TIGHT
        )


def test_label_derivation_from_sessions_matches_signed_expected():
    """Re-derive the full drifting sleeve (dividend reinvestment, values, returns, y_t)."""
    p = _load("label_drifting_sleeve")
    e = p["expected"]
    d = _derive_label_path(p)

    for a in ASSETS:
        assert d["shares"]["t1"][a] == pytest.approx(e["initial_shares_t1"][a], rel=REL_SHARES)
    for s in LABEL_SESSIONS:
        for a in ASSETS:
            assert d["shares"][s][a] == pytest.approx(
                e["shares_end_of_session_after_dividend_reinvestment"][s][a], rel=REL_SHARES
            )
        assert d["value"][s] == pytest.approx(e["sleeve_value"][s], rel=REL_TIGHT)
        assert d["returns"][s] == pytest.approx(e["sleeve_returns"][f"r_p_{s}"], rel=0, abs=RET_ABS)

    prev = "t1"
    for s in LABEL_SESSIONS:
        for a in ASSETS:
            w = d["shares"][prev][a] * _by_label(p)[prev][f"{a}_close"] / d["value"][prev]
            assert w == pytest.approx(e["beginning_of_session_weights"][s][a], rel=REL_TIGHT)
        prev = s

    assert d["y"] == pytest.approx(e["y_t"], rel=REL_TIGHT)


def test_label_y_t_is_sum_of_squared_declared_five_session_returns():
    e = _load("label_drifting_sleeve")["expected"]
    rets = [e["sleeve_returns"][f"r_p_{s}"] for s in LABEL_SESSIONS]
    assert e["y_t"] == pytest.approx(sum(r * r for r in rets), rel=REL_TIGHT)
    assert e["y_t"] > 0


def test_label_window_is_t2_to_t6_excluding_gap_and_post_maturity():
    p = _load("label_drifting_sleeve")
    by = _by_label(p)
    dates = [by[s]["date"] for s in LABEL_SESSIONS]
    assert p["expected"]["sleeve_return_end_dates"] == dates
    assert "t1" not in LABEL_SESSIONS and "t7" not in LABEL_SESSIONS


# ------------------------------------------- post-cost NAV fixed-point rebalance

@pytest.mark.parametrize("case_id", [c["case_id"] for c in _post_cost_cases()])
def test_post_cost_accounting_identities(case_id):
    p = _load("post_cost_nav")
    tol = p["tolerances"]
    case = _post_cost_case(case_id)
    inp, e = case["inputs"], case["expected"]
    N_pre = _post_cost_pre_nav(case)
    cash0 = _post_cost_cash0(case)
    x0_spy = inp.get("x0_spy", 0.0)
    x0_tlt = inp.get("x0_tlt", 0.0)
    c = inp["c"]

    turnover = abs(e["spy_trade_dollars"]) + abs(e["tlt_trade_dollars"])
    assert e["total_turnover_dollars"] == pytest.approx(turnover, rel=REL_TIGHT, abs=1e-9)
    assert e["total_cost_dollars"] == pytest.approx(c * turnover, rel=REL_TIGHT, abs=1e-9)
    assert e["N_post"] == pytest.approx(N_pre - e["total_cost_dollars"], rel=tol["N_post_rel"] * 100)

    assert e["spy_trade_dollars"] == pytest.approx(e["post_spy_dollars"] - x0_spy, rel=REL_TIGHT, abs=1e-9)
    assert e["tlt_trade_dollars"] == pytest.approx(e["post_tlt_dollars"] - x0_tlt, rel=REL_TIGHT, abs=1e-9)
    assert e["post_cash"] == pytest.approx(
        cash0 - e["spy_trade_dollars"] - e["tlt_trade_dollars"] - e["total_cost_dollars"],
        rel=REL_TIGHT,
        abs=1e-9,
    )
    holdings = e["post_spy_dollars"] + e["post_tlt_dollars"] + e["post_cash"]
    assert holdings == pytest.approx(e["N_post"], rel=0, abs=tol["invariant_rel_to_N_pre"] * N_pre)

    if "trade_signs" in e:
        for a, key in (("SPY", "spy_trade_dollars"), ("TLT", "tlt_trade_dollars")):
            assert e["trade_signs"][a] == ("BUY" if e[key] > 0 else "SELL")

    breach = e["post_cash"] < 0
    assert e["funding_breach"] is breach
    assert e["funding_deficit_dollars"] == pytest.approx(max(0.0, -e["post_cash"]), rel=REL_TIGHT, abs=1e-9)

    if _is_idealized(case):
        a_t, w_spy, w_tlt = inp["a_t"], inp["w_spy"], inp["w_tlt"]
        N_post = e["N_post"]
        assert e["post_spy_dollars"] == pytest.approx(w_spy * N_post, rel=REL_TIGHT, abs=1e-9)
        assert e["post_tlt_dollars"] == pytest.approx(w_tlt * N_post, rel=REL_TIGHT, abs=1e-9)
        assert e["post_cash"] == pytest.approx((1.0 - a_t) * N_post, rel=REL_TIGHT, abs=1e-9)
        # fixed point: N_post = N_pre - c * sum_i |w_i N_post - x0_i|
        assert N_post == pytest.approx(
            N_pre - c * (abs(w_spy * N_post - x0_spy) + abs(w_tlt * N_post - x0_tlt)),
            rel=tol["N_post_rel"] * 100,
        )
        assert breach is False

        if "first_day_nav" in e:
            r = p["conventions"]["day1_inputs"]
            nav = (
                e["post_spy_dollars"] * (1.0 + r["r_spy_day1"])
                + e["post_tlt_dollars"] * (1.0 + r["r_tlt_day1"])
                + e["post_cash"] * (1.0 + r["cash_growth_day1"])
            )
            assert nav == pytest.approx(e["first_day_nav"], rel=REL_TIGHT)
            assert e["first_day_net_return_with_embedded_cost"] == pytest.approx(
                nav / N_pre - 1.0, rel=0, abs=tol["returns_abs"]
            )


def test_post_cost_day1_cash_growth_matches_dtb3_vector():
    p = _load("post_cost_nav")
    dtb3 = _load("cash_accrual_dtb3")
    ref = next(c for c in dtb3["cases"] if c["case_id"] == "standard_1_calendar_day")
    assert p["conventions"]["day1_inputs"]["cash_growth_day1"] == pytest.approx(
        ref["expected"]["session_growth"], rel=DTB3_REL, abs=DTB3_ABS
    )


@pytest.mark.parametrize(
    "case_id",
    ["case5a_prior_close_fixed_share_gap_up_breach", "case5b_prior_close_fixed_share_gap_down_no_breach"],
)
def test_fixed_share_orders_are_frozen_at_t_close_and_marked_at_t1(case_id):
    case1_n_post = _post_cost_case("case1_all_cash_to_full_risky_5bps")["expected"]["N_post"]
    case = _post_cost_case(case_id)
    inp, e = case["inputs"], case["expected"]
    # size from the same post-cost fixed point evaluated at t prices
    assert e["N_size_at_t_close"] == pytest.approx(case1_n_post, rel=REL_TIGHT)
    assert e["frozen_shares"]["SPY"] == pytest.approx(
        0.6 * e["N_size_at_t_close"] / inp["spy_close_t"], rel=REL_TIGHT
    )
    assert e["frozen_shares"]["TLT"] == pytest.approx(
        0.4 * e["N_size_at_t_close"] / inp["tlt_close_t"], rel=REL_TIGHT
    )
    # overnight cash accrual before the t+1 close
    assert e["N_pre_t1"] == pytest.approx(
        inp["cash_t"] * (1.0 + inp["overnight_cash_growth_t_to_t1"]), rel=REL_TIGHT
    )
    # orders unchanged, marked at t+1 closes
    assert e["post_spy_dollars"] == pytest.approx(e["frozen_shares"]["SPY"] * inp["spy_close_t1"], rel=REL_TIGHT)
    assert e["post_tlt_dollars"] == pytest.approx(e["frozen_shares"]["TLT"] * inp["tlt_close_t1"], rel=REL_TIGHT)


# ------------------------------------------------------------- DTB3 accrual

@pytest.mark.parametrize("case_id", _dtb3_single_case_ids())
def test_dtb3_formula_matches_signed_values(case_id):
    p = _load("cash_accrual_dtb3")
    case = next(c for c in p["cases"] if c["case_id"] == case_id)
    inp, e = case["inputs"], case["expected"]
    P, r, g = _dtb3_growth(inp["d_pct"], inp["delta_calendar_days"])
    assert P == pytest.approx(e["P"], rel=1e-15)
    assert r == pytest.approx(e["r_cash_1cal"], rel=DTB3_REL, abs=DTB3_ABS)
    assert g == pytest.approx(e["session_growth"], rel=DTB3_REL, abs=DTB3_ABS)


@pytest.mark.parametrize("case_id", _dtb3_single_case_ids())
def test_dtb3_delta_equals_actual_xnys_calendar_gap(case_id):
    p = _load("cash_accrual_dtb3")
    inp = next(c for c in p["cases"] if c["case_id"] == case_id)["inputs"]
    assert inp["delta_calendar_days"] == _gap_days(inp["prev_session"], inp["session"])


def test_dtb3_multi_session_compound_and_pit_alignment():
    p = _load("cash_accrual_dtb3")
    case = next(c for c in p["cases"] if c["case_id"] == "multi_session_5_day_hold_compound")
    inp, e = case["inputs"], case["expected"]
    table = inp["d_pct_pit_joined_by_session"]
    sessions = inp["sessions"]
    assert len(e["steps"]) == len(sessions) - 1

    prod = 1.0
    for i, step in enumerate(e["steps"]):
        assert step["prev_session"] == sessions[i]
        assert step["session"] == sessions[i + 1]
        assert step["d_pct_pit_joined_on_session"] == table[step["session"]]
        gap = _gap_days(step["prev_session"], step["session"])
        assert step["delta_calendar_days"] == gap
        _, _, g = _dtb3_growth(table[step["session"]], gap)
        assert step["session_growth"] == pytest.approx(g, rel=DTB3_REL, abs=DTB3_ABS)
        prod *= 1.0 + g
    assert prod - 1.0 == pytest.approx(e["compound_growth_5_sessions"], rel=DTB3_REL, abs=1e-14)
    assert inp["starting_cash"] * prod == pytest.approx(e["ending_cash"], rel=DTB3_REL, abs=1e-9)


# ------------------------------------------- production accounting (Step 3)

class TestProductionAccountingAgainstSignedVectors:
    """Skips until Step 3 creates ``apex_quant.accounting``.

    ``importorskip`` lives in a class-scoped fixture, not at module level, so the
    always-active hash and invariant tests above still run before Step 3.
    """

    @pytest.fixture(scope="class")
    @classmethod
    def accounting(cls):
        return pytest.importorskip("apex_quant.accounting")

    def test_compute_drifting_sleeve_label_matches_signed_y_t(self, accounting):
        p = _load("label_drifting_sleeve")
        y = accounting.compute_drifting_sleeve_label(
            p["sessions"], initial_sleeve_value=p["conventions"]["initial_sleeve_value_V0"]
        )
        assert y == pytest.approx(p["expected"]["y_t"], rel=REL_TIGHT)

    @pytest.mark.parametrize("case_id", _post_cost_idealized_ids())
    def test_solve_post_cost_nav_rebalance_matches_signed_cases(self, accounting, case_id):
        case = _post_cost_case(case_id)
        inp, e = case["inputs"], case["expected"]
        out = accounting.solve_post_cost_nav_rebalance(
            N_pre=_post_cost_pre_nav(case),
            x0_spy=inp.get("x0_spy", 0.0),
            x0_tlt=inp.get("x0_tlt", 0.0),
            cash0=_post_cost_cash0(case),
            a_t=inp["a_t"],
            w_spy=inp["w_spy"],
            w_tlt=inp["w_tlt"],
            c=inp["c"],
        )
        assert out["N_post"] == pytest.approx(e["N_post"], rel=1e-14)
        assert out["post_spy_dollars"] == pytest.approx(e["post_spy_dollars"], rel=1e-13, abs=1e-9)
        assert out["post_tlt_dollars"] == pytest.approx(e["post_tlt_dollars"], rel=1e-13, abs=1e-9)
        assert out["post_cash"] == pytest.approx(e["post_cash"], rel=1e-13, abs=1e-9)
        assert out["total_cost_dollars"] == pytest.approx(e["total_cost_dollars"], rel=1e-13, abs=1e-9)

    @pytest.mark.parametrize("case_id", _post_cost_fixed_share_ids())
    def test_simulate_fixed_share_moc_matches_signed_cases(self, accounting, case_id):
        case = _post_cost_case(case_id)
        inp, e = case["inputs"], case["expected"]
        out = accounting.simulate_fixed_share_moc(
            cash_t=inp["cash_t"],
            x0_spy=inp["x0_spy"],
            x0_tlt=inp["x0_tlt"],
            a_t=inp["a_t"],
            c=inp["c"],
            spy_close_t=inp["spy_close_t"],
            tlt_close_t=inp["tlt_close_t"],
            spy_close_t1=inp["spy_close_t1"],
            tlt_close_t1=inp["tlt_close_t1"],
            overnight_cash_growth_t_to_t1=inp["overnight_cash_growth_t_to_t1"],
        )
        assert out["N_post"] == pytest.approx(e["N_post"], rel=1e-13)
        assert out["post_cash"] == pytest.approx(e["post_cash"], rel=1e-13, abs=1e-9)
        assert out["funding_breach"] is e["funding_breach"]
        assert out["funding_deficit_dollars"] == pytest.approx(
            e["funding_deficit_dollars"], rel=1e-13, abs=1e-9
        )

    @pytest.mark.parametrize("case_id", _dtb3_single_case_ids())
    def test_compute_dtb3_session_growth_matches_signed_cases(self, accounting, case_id):
        p = _load("cash_accrual_dtb3")
        case = next(c for c in p["cases"] if c["case_id"] == case_id)
        g = accounting.compute_dtb3_session_growth(
            d_pct=case["inputs"]["d_pct"],
            delta_calendar_days=case["inputs"]["delta_calendar_days"],
        )
        assert g == pytest.approx(case["expected"]["session_growth"], rel=DTB3_REL, abs=DTB3_ABS)
