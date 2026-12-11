"""Phase 2 Step 1 test-vector oracle (Opus). NOT production code.

Derives the signed read-only vectors in data/test_vectors/ from PROJECT_SPEC.md
and protocol.lock.json only. Every number is computed twice: float64 and an
exact/high-precision path (fractions.Fraction for rational quantities,
decimal at 60 digits for the DTB3 fractional power). Asserts both agree.
Production code in src/apex_quant/ must NOT import this file.

Run: APEX_ENV=dev .venv/Scripts/python scripts/derive_phase2_test_vectors.py
"""

from __future__ import annotations

import json
import math
import sys
from decimal import Decimal, getcontext
from fractions import Fraction as F
from itertools import product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from apex_quant.calendar_utils import xnys_sessions  # noqa: E402
from apex_quant.manifest import content_sha256, sha256_file  # noqa: E402

OUT = ROOT / "data" / "test_vectors"
LOCK = json.loads((ROOT / "protocol.lock.json").read_text(encoding="utf-8"))
LOCK_SHA = sha256_file(ROOT / "protocol.lock.json")
SPEC_SHA = sha256_file(ROOT / "PROJECT_SPEC.md")
getcontext().prec = 60

COMMON = {
    "schema_version": "1.0.0",
    "phase": "2",
    "step": "1",
    "author_role": "Claude Opus 5.5 (independent first-principles derivation)",
    "status": "SIGNED_READ_ONLY_DO_NOT_EDIT_EXPECTED_VALUES",
    "data_provenance": "SYNTHETIC_HAND_CONSTRUCTED_NOT_MARKET_DATA_NO_VAULT_ACCESS",
    "protocol_lock_sha256": LOCK_SHA,
    "project_spec_sha256": SPEC_SHA,
}


def close(a: float, exact, rel: float = 1e-15, abs_: float = 0.0) -> None:
    b = float(exact)
    assert abs(a - b) <= max(rel * abs(b), abs_), (a, b)


def write(name: str, payload: dict) -> None:
    payload = {**COMMON, **payload}
    payload["vector_sha256"] = content_sha256(payload)
    (OUT / name).write_text(json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n", encoding="ascii")


# --------------------------------------------------------------------------
# 1. Drifting 60/40 sleeve and variance label
# --------------------------------------------------------------------------
def label_vector() -> dict:
    lbl = LOCK["clock_and_label"]
    assert lbl["sleeve_reset_weights"] == {"SPY": 0.6, "TLT": 0.4} and lbl["hold_sessions"] == 5
    ex = lbl["canonical_trade_1_example"]
    dates = [str(d) for d in xnys_sessions("2018-01-02", "2018-01-11")]
    assert dates[0] == ex["freeze_date"] and dates[1] == ex["moc_entry_date"]
    assert dates[2:7] == ex["included_return_end_dates"] and len(dates) == 8
    names = ["t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7"]

    # Synthetic split-adjusted Close and per-share Dividends (ex-date rows).
    close_px = {
        "SPY": ["270.00", "272.50", "275.10", "273.40", "276.80", "274.20", "277.90", "279.00"],
        "TLT": ["125.00", "124.20", "123.10", "123.65", "122.40", "122.95", "121.80", "122.10"],
    }
    divs = {
        "SPY": ["0", "0", "0", "0", "0", "1.35", "0", "0"],  # ex-date t5
        "TLT": ["0", "0", "0", "0.25", "0", "0", "0", "0"],  # ex-date t3
    }
    splits = {k: ["0"] * 8 for k in close_px}  # yfinance 'Stock Splits' column: 0 = no split
    C = {k: [F(x) for x in v] for k, v in close_px.items()}
    D = {k: [F(x) for x in v] for k, v in divs.items()}

    # Adj Close: backward multiplicative factor f_e = 1 - D_e / C_{e-1} applied to all sessions before ex-date e.
    A = {}
    for k in C:
        A[k] = []
        for t in range(8):
            fac = F(1)
            for e in range(t + 1, 8):
                fac *= 1 - D[k][e] / C[k][e - 1]
            A[k].append(C[k][t] * fac)
    # Per-asset total-return relatives, two identical routes.
    R = {k: [None] + [C[k][t] / (C[k][t - 1] - D[k][t]) for t in range(1, 8)] for k in C}
    for k in C:
        for t in range(1, 8):
            assert A[k][t] / A[k][t - 1] == R[k][t]

    # Share-based sleeve, initialized at t1 MOC close to exactly 60/40 of V0.
    V0 = F(100000)
    q0 = {"SPY": F(6, 10) * V0 / C["SPY"][1], "TLT": F(4, 10) * V0 / C["TLT"][1]}
    q = dict(q0)
    shares_path, values, weights_bod = {}, {"t1": V0}, {}
    V_prev = V0
    rp = {}
    for t in range(2, 7):
        weights_bod[names[t]] = {k: q[k] * C[k][t - 1] / V_prev for k in q}
        # dividend on ex-date t reinvested in-kind at (C_{t-1} - D_t): Adj Close convention, applied once
        q = {k: q[k] * C[k][t - 1] / (C[k][t - 1] - D[k][t]) for k in q}
        shares_path[names[t]] = dict(q)
        V = sum(q[k] * C[k][t] for k in q)
        values[names[t]] = V
        rp[names[t]] = V / V_prev - 1
        # cross-check: return = drifted-weight average of asset total returns
        assert rp[names[t]] == sum(weights_bod[names[t]][k] * (R[k][t] - 1) for k in q)
        V_prev = V
    y = sum(r * r for r in rp.values())

    # float64 independent path: weights drift via Adj Close relatives only
    w = {"SPY": 0.6, "TLT": 0.4}
    rp_f, y_f = {}, 0.0
    for t in range(2, 7):
        rel = {k: float(close_px[k][t]) / (float(close_px[k][t - 1]) - float(divs[k][t])) for k in w}
        g = sum(w[k] * rel[k] for k in w)
        rp_f[names[t]] = g - 1.0
        y_f += (g - 1.0) ** 2
        w = {k: w[k] * rel[k] / g for k in w}
    for n in rp:
        close(rp_f[n], rp[n], rel=0.0, abs_=1e-15)  # g - 1 cancellation: absolute, not relative
    close(y_f, y, rel=1e-13)

    # Mutation guards (wrong conventions; tests must NOT reproduce these).
    def sleeve_y(rel_fn, start: int, rebalance: bool = False) -> F:
        ww = {"SPY": F(6, 10), "TLT": F(4, 10)}
        tot = F(0)
        for t in range(start, start + 5):
            rel = {k: rel_fn(k, t) for k in ww}
            g = sum(ww[k] * rel[k] for k in ww)
            tot += (g - 1) ** 2
            if not rebalance:
                ww = {k: ww[k] * rel[k] / g for k in ww}
        return tot

    tr = lambda k, t: R[k][t]  # noqa: E731
    guards = {
        "y_price_only_ignoring_dividends": sleeve_y(lambda k, t: C[k][t] / C[k][t - 1], 2),
        "y_dividend_double_counted_adj_relative_plus_cash": sleeve_y(lambda k, t: R[k][t] + D[k][t] / C[k][t - 1], 2),
        "y_window_shifted_back_includes_t0_t1_gap": sleeve_y(tr, 1),
        "y_window_shifted_forward_includes_t6_t7": sleeve_y(tr, 3),
        "y_daily_rebalanced_to_60_40": sleeve_y(tr, 2, rebalance=True),
    }
    for g in guards.values():
        assert abs(float(g) - float(y)) > 1e-4 * float(y), "guard must differ from truth by > 1 bp of y"

    gap = (q0["SPY"] * C["SPY"][1] + q0["TLT"] * C["TLT"][1]) / (
        F(6, 10) * V0 / C["SPY"][1] * C["SPY"][0] + F(4, 10) * V0 / C["TLT"][1] * C["TLT"][0]
    ) - 1  # informational only: owned by OLD holdings, excluded from label

    fl = lambda d: {k: float(v) for k, v in d.items()}  # noqa: E731
    return {
        "vector_id": "label_drifting_sleeve_vector",
        "description": "Self-financing share-based drifting 60/40 SPY/TLT sleeve reset at t1 MOC close; 5-session variance label y_t.",
        "conventions": {
            "price_basis": "yfinance auto_adjust=False, actions=True: Close and Dividends already split-adjusted; Adj Close = Close * prod_{ex-dates e > t} (1 - Div_e / Close_{e-1}).",
            "asset_total_return_relative": "R_{i,s} = Close_{i,s} / (Close_{i,s-1} - Div_{i,s}) == AdjClose_{i,s} / AdjClose_{i,s-1}",
            "dividend_treatment": "Applied exactly once: in-kind reinvestment at (Close_{s-1} - Div_s) on ex-date s, i.e. shares *= Close_{s-1}/(Close_{s-1}-Div_s). No separate dividend cash.",
            "sleeve_return": "r_{p,s} = V_s / V_{s-1} - 1, V_s = sum_i q_{i,s} Close_{i,s}; equivalently sum_i w_{i,s-1} (R_{i,s} - 1) with drifting weights, no rebalance.",
            "label": LOCK["clock_and_label"]["label_formula"],
            "excluded": "t0->t1 execution-gap return (owned by old holdings) and t6->t7 post-maturity return.",
            "initial_sleeve_value_V0": 100000.0,
            "fractional_shares": "idealized, unrounded",
        },
        "sessions": [
            {
                "label": names[t],
                "date": dates[t],
                "role": ["signal_freeze_17:00ET", "moc_entry_reset_60_40", "hold_1", "hold_2", "hold_3", "hold_4", "hold_5_maturity", "post_maturity_guard"][t],
                **{f"{k}_close": float(C[k][t]) for k in C},
                **{f"{k}_dividends": float(D[k][t]) for k in C},
                **{f"{k}_stock_splits": float(splits[k][t]) for k in C},
                **{f"{k}_adj_close": float(A[k][t]) for k in C},
                **({f"{k}_total_return": float(R[k][t] - 1) for k in C} if t else {}),
            }
            for t in range(8)
        ],
        "expected": {
            "initial_shares_t1": fl(q0),
            "initial_dollars_t1": {"SPY": 60000.0, "TLT": 40000.0},
            "shares_end_of_session_after_dividend_reinvestment": {n: fl(v) for n, v in shares_path.items()},
            "beginning_of_session_weights": {n: fl(v) for n, v in weights_bod.items()},
            "sleeve_value": {n: float(v) for n, v in values.items()},
            "sleeve_returns": {f"r_p_{n}": float(rp[n]) for n in rp},
            "sleeve_return_end_dates": dates[2:7],
            "y_t": float(y),
            "y_t_exact_rational": f"{y.numerator}/{y.denominator}",
            "excluded_gap_return_t0_t1_informational": float(gap),
        },
        "mutation_guards_must_not_match": {k: float(v) for k, v in guards.items()},
        "tolerances": {"returns_abs": 1e-15, "y_rel": 1e-12, "shares_rel": 1e-14, "note": "Independent float64 path agrees with exact rational: returns to abs 1e-15, y_t to rel 1e-13. Every guard differs from y_t by > 1 bp."},
    }


# --------------------------------------------------------------------------
# 2. Post-cost NAV fixed point and prior-close fixed-share sensitivity
# --------------------------------------------------------------------------
def solve_exact(n_pre: F, x: dict, w: dict, c: F) -> F:
    """Unique root of N + c*sum|w_i N - x_i| = N_pre (LHS strictly increasing since c*a < 1)."""
    roots = set()
    for s in product((-1, 1), repeat=2):
        sg = dict(zip(("SPY", "TLT"), s))
        den = 1 + c * sum(sg[k] * w[k] for k in w)
        n = (n_pre + c * sum(sg[k] * x[k] for k in w)) / den
        if all(sg[k] * (w[k] * n - x[k]) >= 0 for k in w):
            roots.add(n)
    assert len(roots) == 1, roots
    n = roots.pop()
    assert n + c * sum(abs(w[k] * n - x[k]) for k in w) == n_pre
    return n


def solve_float(n_pre: float, x: dict, w: dict, c: float) -> float:
    """Independent float path: Banach fixed-point iteration (contraction factor c*a < 1)."""
    n = n_pre
    for _ in range(200):
        n_new = n_pre - c * sum(abs(w[k] * n - x[k]) for k in w)
        if n_new == n:
            break
        n = n_new
    return n


def nav_vector(dtb3_g1: float) -> dict:
    acc = LOCK["accounting_and_costs"]
    assert acc["post_cost_nav_equation"] == "N_post = N_pre - c * sum_i |w_i * N_post - x_{0,i}|"
    g1 = F(dtb3_g1)  # exact binary value of the float cash growth, d_pct=5.25, delta=1
    day1 = {"SPY": F("0.0095"), "TLT": F("-0.0088")}
    day1_inputs = {"r_spy_day1": 0.0095, "r_tlt_day1": -0.0088, "cash_growth_day1": dtb3_g1,
                   "cash_growth_day1_source": "cash_accrual_dtb3_vector case standard_1_calendar_day (d_pct=5.25, delta=1)"}

    def primary(case_id, note, x_spy, x_tlt, cash0, a, c_bps):
        x = {"SPY": F(x_spy), "TLT": F(x_tlt)}
        a_f, c = F(a), F(c_bps) / 10000
        w = {"SPY": F(6, 10) * a_f, "TLT": F(4, 10) * a_f}
        n_pre = x["SPY"] + x["TLT"] + F(cash0)
        n = solve_exact(n_pre, x, w, c)
        post = {k: w[k] * n for k in w}
        trade = {k: post[k] - x[k] for k in w}
        turnover = sum(abs(v) for v in trade.values())
        cost = c * turnover
        cash = F(cash0) - sum(trade.values()) - cost  # cash leg: pays buys, receives sells, cost debited once
        assert cash == n - sum(post.values()) == n * (1 - a_f) and cost == n_pre - n
        nav1 = sum(post[k] * (1 + day1[k]) for k in w) + cash * (1 + g1)
        # float cross-check
        wf = {k: float(v) for k, v in w.items()}
        xf = {k: float(v) for k, v in x.items()}
        nf = solve_float(float(n_pre), xf, wf, float(c))
        close(nf, n, rel=1e-14)
        shares_plus_cash_f = wf["SPY"] * nf + wf["TLT"] * nf + (nf - wf["SPY"] * nf - wf["TLT"] * nf)
        assert abs(shares_plus_cash_f - nf) <= 1e-12 * float(n_pre)
        naive = {k: float(w[k] * n_pre - x[k]) for k in w}  # sign at N_pre (naive) vs at N_post (truth)
        return {
            "case_id": case_id,
            "execution": acc["primary_execution"],
            "note": note,
            "inputs": {"x0_spy": float(x["SPY"]), "x0_tlt": float(x["TLT"]), "cash0": float(cash0), "N_pre": float(n_pre),
                       "a_t": float(a_f), "w_spy": float(w["SPY"]), "w_tlt": float(w["TLT"]), "c": float(c), "c_bps": float(c_bps)},
            "expected": {
                "N_post": float(n),
                "N_post_exact_rational": f"{n.numerator}/{n.denominator}",
                "post_spy_dollars": float(post["SPY"]),
                "post_tlt_dollars": float(post["TLT"]),
                "post_cash": float(cash),
                "spy_trade_dollars": float(trade["SPY"]),
                "tlt_trade_dollars": float(trade["TLT"]),
                "trade_signs": {k: ("BUY" if v > 0 else "SELL" if v < 0 else "NONE") for k, v in trade.items()},
                "naive_trade_sign_at_N_pre": {k: ("BUY" if v > 0 else "SELL" if v < 0 else "NONE") for k, v in naive.items()},
                "total_turnover_dollars": float(turnover),
                "total_cost_dollars": float(cost),
                "shares_value_plus_cash_minus_N_post_exact": 0.0,
                "first_day_nav": float(nav1),
                "first_day_net_return_with_embedded_cost": float(nav1 / n_pre - 1),
                "funding_breach": False,
                "funding_deficit_dollars": 0.0,
            },
        }

    cases = [
        primary("case1_all_cash_to_full_risky_5bps", "Buy both legs; N_post = 100000/1.0005.", 0, 0, 100000, 1, 5),
        primary("case2_full_risky_to_all_cash_5bps", "Sell both legs; N_post = 100000 - 0.0005*100000 = 99950 exactly.", 60000, 40000, 0, 0, 5),
        primary("case3a_drifted_to_a075_5bps", "As specified (a=0.75). NOTE: both legs SELL here (targets 45%/30% < 63.5%/36.5%); no sign flip.", 63500, 36500, 0, "0.75", 5),
        primary("case3b_drifted_to_a075_20bps", "As specified (a=0.75, 20 bps). Both legs SELL.", 63500, 36500, 0, "0.75", 20),
        primary("case3c_drifted_to_a1_5bps_sign_flip", "Added: genuine opposite-sign trades: SELL SPY, BUY TLT.", 63500, 36500, 0, 1, 5),
        primary("case3d_drifted_to_a1_20bps_sign_flip", "Added: opposite-sign trades at 20 bps.", 63500, 36500, 0, 1, 20),
        primary("case4_zero_cost_sanity", "c=0: N_post == N_pre and post_i == w_i * N_pre exactly.", 63500, 36500, 0, "0.75", 0),
        primary("case6_kink_trap_sign_differs_from_naive", "Added: TLT looks like a BUY at N_pre (0.4*100000 > 39990) but is a SELL at N_post. Catches solvers that fix signs at N_pre.", 0, 39990, 60010, 1, 20),
    ]
    assert cases[2]["expected"]["trade_signs"] == {"SPY": "SELL", "TLT": "SELL"}
    assert cases[4]["expected"]["trade_signs"] == {"SPY": "SELL", "TLT": "BUY"}
    k4 = cases[6]
    assert k4["expected"]["N_post"] == 100000.0 and k4["expected"]["post_spy_dollars"] == 45000.0 and k4["expected"]["post_tlt_dollars"] == 30000.0
    k6 = cases[7]["expected"]
    assert k6["naive_trade_sign_at_N_pre"]["TLT"] == "BUY" and k6["trade_signs"]["TLT"] == "SELL"

    # Case 5: prior-close fixed-share orders (sensitivity_execution).
    def sensitivity(case_id, spy_t1, tlt_t1):
        c = F(5, 10000)
        n_t = F(100000)
        p_t = {"SPY": F("270.00"), "TLT": F("125.00")}
        p_t1 = {"SPY": F(spy_t1), "TLT": F(tlt_t1)}
        w = {"SPY": F(6, 10), "TLT": F(4, 10)}
        x0 = {"SPY": F(0), "TLT": F(0)}
        n_size = solve_exact(n_t, x0, w, c)  # post-cost sizing NAV at session t close prices
        q = {k: w[k] * n_size / p_t[k] for k in w}  # shares FROZEN; never resized at t+1
        cash_t1_pre = n_t * (1 + g1)  # overnight accrual t -> t+1 on pre-trade cash
        trade = {k: q[k] * p_t1[k] for k in w}
        turnover = sum(trade.values())
        cost = c * turnover
        cash = cash_t1_pre - turnover - cost
        n_post = sum(trade.values()) + cash
        assert n_post == cash_t1_pre - cost
        breach = cash < 0
        exp = {
            "N_size_at_t_close": float(n_size),
            "frozen_shares": {k: float(v) for k, v in q.items()},
            "N_pre_t1": float(cash_t1_pre),
            "N_post": float(n_post),
            "post_spy_dollars": float(trade["SPY"]),
            "post_tlt_dollars": float(trade["TLT"]),
            "post_cash": float(cash),
            "spy_trade_dollars": float(trade["SPY"]),
            "tlt_trade_dollars": float(trade["TLT"]),
            "total_turnover_dollars": float(turnover),
            "total_cost_dollars": float(cost),
            "shares_value_plus_cash_minus_N_post_exact": 0.0,
            "funding_breach": bool(breach),
            "funding_deficit_dollars": float(-cash) if breach else 0.0,
        }
        if breach:
            exp["first_day_net_return_with_embedded_cost"] = None
            exp["first_day_net_return_note"] = "null by design: protocol does not define a financing rate for negative cash; the breach log is the assertion."
        else:
            nav1 = sum(trade[k] * (1 + day1[k]) for k in w) + cash * (1 + g1)
            exp["first_day_nav"] = float(nav1)
            exp["first_day_net_return_with_embedded_cost"] = float(nav1 / cash_t1_pre - 1)
        return {
            "case_id": case_id,
            "execution": acc["sensitivity_execution"],
            "note": "Shares fixed from session t close using the same post-cost fixed point at t prices; executed unchanged at t+1 close; cash deficit logged, not resized.",
            "inputs": {"cash_t": 100000.0, "x0_spy": 0.0, "x0_tlt": 0.0, "a_t": 1.0, "c": 0.0005, "c_bps": 5.0,
                       "spy_close_t": 270.0, "tlt_close_t": 125.0, "spy_close_t1": float(p_t1["SPY"]), "tlt_close_t1": float(p_t1["TLT"]),
                       "overnight_cash_growth_t_to_t1": dtb3_g1},
            "expected": exp,
        }

    cases.append(sensitivity("case5a_prior_close_fixed_share_gap_up_breach", "275.40", "125.625"))
    cases.append(sensitivity("case5b_prior_close_fixed_share_gap_down_no_breach", "264.60", "124.375"))
    assert cases[-2]["expected"]["funding_breach"] is True and cases[-1]["expected"]["funding_breach"] is False

    return {
        "vector_id": "post_cost_nav_vector",
        "description": "Post-cost NAV fixed-point rebalance (primary) and prior-close fixed-share sensitivity with funding-breach logging.",
        "conventions": {
            "equation": acc["post_cost_nav_equation"],
            "weights": "w_SPY = 0.60 a_t, w_TLT = 0.40 a_t",
            "N_pre": "x0_spy + x0_tlt + cash0 marked at t+1 close",
            "exact_solution": "Piecewise-linear: N = (N_pre + c*sum s_i x_i) / (1 + c*sum s_i w_i) for the unique sign pattern s_i = sign(w_i N - x_i) consistent at the root. LHS N + c*sum|.| is strictly increasing, so the root is unique.",
            "cost_debit_rule": acc["cost_debit_rule"],
            "cash_leg": "post_cash = cash0 - sum_i trade_i - c*sum_i |trade_i| == (1 - a_t) N_post",
            "first_day_net_return": "(sum_i post_i (1 + r_i,day1) + post_cash (1 + g_cash,day1)) / N_pre - 1; cost embedded, no zero-time return.",
            "accuracy": "N_post given as the correctly rounded float64 of the exact rational root (rel error <= 1.1e-16). Absolute 1e-14 is below float64 spacing at 1e5 (ulp ~1.46e-11), so test N_post relatively.",
            "invariant": "Shares_Value + Cash - N_post == 0 exactly in rational arithmetic; in float64 assert |diff| <= 1e-12 * N_pre.",
            "day1_inputs": day1_inputs,
        },
        "cases": cases,
        "tolerances": {"N_post_rel": 1e-14, "dollars_rel": 1e-13, "dollars_abs_floor": 1e-9, "invariant_rel_to_N_pre": 1e-12, "returns_abs": 1e-15},
    }


# --------------------------------------------------------------------------
# 3. DTB3 bank-discount conversion and calendar-day accrual
# --------------------------------------------------------------------------
def cash_float(d_pct: float, delta: int) -> tuple[float, float, float]:
    d = d_pct / 100.0
    P = 100.0 * (1.0 - d * 91.0 / 360.0)
    r = (100.0 / P) ** (1.0 / 91.0) - 1.0
    return P, r, (1.0 + r) ** delta - 1.0


def cash_exact(d_pct: str, delta: int) -> tuple[Decimal, Decimal, Decimal]:
    d = Decimal(d_pct) / 100
    P = 100 * (1 - d * 91 / Decimal(360))
    r = (100 / P) ** (1 / Decimal(91)) - 1
    return P, r, (1 + r) ** delta - 1


def cash_vector() -> tuple[dict, float]:
    f = LOCK["cash_and_macro"]["dtb3_accrual_formula"]
    assert f["P"] == "100.0 * (1.0 - d * 91.0 / 360.0)" and f["r_cash_1cal"] == "(100.0 / P) ** (1.0 / 91.0) - 1.0"

    def case(cid, d_pct, prev, cur, note=""):
        sess = [str(s) for s in xnys_sessions(prev, cur)]
        assert sess[0] == prev and sess[-1] == cur and len(sess) == 2, sess  # consecutive XNYS sessions
        delta = (date_of(cur) - date_of(prev)).days
        P, r, g = cash_float(float(d_pct), delta)
        Pe, re_, ge = cash_exact(d_pct, delta)
        close(P, Pe, rel=1e-15)
        close(r, re_, rel=1e-11, abs_=1e-18)
        close(g, ge, rel=1e-11, abs_=1e-18)
        return {"case_id": cid, "note": note, "inputs": {"d_pct": float(d_pct), "prev_session": prev, "session": cur, "delta_calendar_days": delta},
                "expected": {"P": float(Pe), "r_cash_1cal": float(re_), "session_growth": float(ge),
                             "r_cash_1cal_float64_literal_formula": r, "session_growth_float64_literal_formula": g,
                             "r_cash_1cal_60digit": str(re_), "session_growth_60digit": str(ge)}}

    cases = [
        case("standard_1_calendar_day", "5.25", "2017-11-28", "2017-11-29"),
        case("friday_to_monday_weekend", "5.25", "2017-11-24", "2017-11-27"),
        case("thanksgiving_wed_to_fri_actual_gap", "5.25", "2017-11-22", "2017-11-24",
             "Thanksgiving gap on XNYS is 2 calendar days (Friday after Thanksgiving is a session), not 4."),
        case("labor_day_fri_to_tue_4_calendar_days", "5.25", "2017-09-01", "2017-09-05", "4-calendar-day gap (Monday holiday)."),
        case("good_friday_thu_to_mon_4_calendar_days", "5.25", "2017-04-13", "2017-04-17", "4-calendar-day gap (Good Friday)."),
        case("zero_yield_boundary", "0.0", "2017-11-24", "2017-11-27", "d=0 => P=100 => r=0 => growth=0 exactly."),
    ]
    zero = cases[-1]["expected"]
    assert zero["P"] == 100.0 and zero["r_cash_1cal"] == 0.0 and zero["session_growth"] == 0.0 and zero["session_growth_float64_literal_formula"] == 0.0
    assert cases[2]["inputs"]["delta_calendar_days"] == 2 and cases[3]["inputs"]["delta_calendar_days"] == 4

    # Multi-session hold path: t1 (entry) .. t6 on the canonical trade-1 dates; d_pct already PIT-joined per ledger session.
    hold = [str(s) for s in xnys_sessions("2018-01-03", "2018-01-10")]
    pit_d = ["5.30", "5.25", "5.20", "5.20", "5.15", "5.10"]  # synthetic, one per session t1..t6, consumed AS-IS
    steps, cum_e, cum_f = [], Decimal(1), 1.0
    wrong_e = Decimal(1)
    for i in range(1, 6):
        delta = (date_of(hold[i]) - date_of(hold[i - 1])).days
        _, _, ge = cash_exact(pit_d[i], delta)
        _, _, gf = cash_float(float(pit_d[i]), delta)
        _, _, gw = cash_exact(pit_d[i - 1], delta)  # double-lag mutation: prior row's value
        cum_e *= 1 + ge
        cum_f *= 1.0 + gf
        wrong_e *= 1 + gw
        steps.append({"session": hold[i], "prev_session": hold[i - 1], "delta_calendar_days": delta,
                      "d_pct_pit_joined_on_session": float(pit_d[i]), "session_growth": float(ge)})
    close(cum_f, cum_e, rel=1e-14)
    assert [s["delta_calendar_days"] for s in steps] == [1, 1, 3, 1, 1]
    multi = {
        "case_id": "multi_session_5_day_hold_compound",
        "note": "Accrual over (s-1, s] uses the PIT-joined DTB3 value on ledger row s exactly as produced by join_alfred_pit. Do NOT shift or lag again.",
        "inputs": {"sessions": hold, "d_pct_pit_joined_by_session": dict(zip(hold, (float(x) for x in pit_d))), "starting_cash": 100000.0},
        "expected": {"steps": steps, "compound_growth_5_sessions": float(cum_e - 1), "ending_cash": float(100000 * cum_e),
                     "compound_growth_60digit": str(cum_e - 1)},
        "mutation_guard_double_lag_must_not_match": {"compound_growth_using_prior_row_d_pct": float(wrong_e - 1)},
    }
    assert abs(float(wrong_e - cum_e)) > 1e-4 * float(cum_e - 1)
    cases.append(multi)

    return {
        "vector_id": "cash_accrual_dtb3_vector",
        "description": "ALFRED DTB3 bank-discount to 1-calendar-day rate and actual calendar-day session accrual.",
        "conventions": {
            "formulas": f,
            "pit_rule": LOCK["cash_and_macro"]["pit_rule"],
            "no_double_lag": "Phase 1 gate review: aligned DTB3 from join_alfred_pit already applies NYSE(t-2) on observation_date and vintage_date. Consume value as-is.",
            "expected_value_basis": "Expected r_cash_1cal and session_growth are 60-digit Decimal results rounded to float64. The literal float64 formula differs by cancellation error (~1e-17 abs).",
            "dates_verified_with": "apex_quant.calendar_utils.xnys_sessions (XNYS)",
        },
        "cases": cases,
        "tolerances": {"P_rel": 1e-15, "r_cash_1cal_rel": 1e-11, "session_growth_rel": 1e-11, "compound_rel": 1e-12,
                       "note": "1 bp of DTB3 (5.25 -> 5.26) changes r_cash_1cal by ~0.19% relative, far above tolerance. Literal float64 formula is within ~4e-13 relative of the 60-digit value."},
    }, cases[0]["expected"]["session_growth"]


def date_of(s: str):
    from datetime import date
    return date.fromisoformat(s)


if __name__ == "__main__":
    import os
    assert os.environ.get("APEX_ENV", "dev") == "dev"
    OUT.mkdir(parents=True, exist_ok=True)
    cash, g1 = cash_vector()
    vectors = {
        "label_drifting_sleeve_vector.json": label_vector(),
        "post_cost_nav_vector.json": nav_vector(g1),
        "cash_accrual_dtb3_vector.json": cash,
    }
    for name, payload in vectors.items():
        write(name, payload)
    for name in vectors:  # self-check: reload, recompute content hash
        obj = json.loads((OUT / name).read_text(encoding="ascii"))
        h = obj.pop("vector_sha256")
        assert content_sha256(obj) == h, name
        print(f"{name}  vector_sha256={h}  file_sha256={sha256_file(OUT / name)}")
    assert math.isfinite(g1)
