"""Phase 4A synthetic test suite: blind confirmatory evaluator & locked Phase 4B runner.

Strictly dev-isolated: all fixtures are generated in-memory or under pytest ``tmp_path``.
Zero ``vault_heldout/`` access; zero 2018-2026 artifacts written under ``data/``,
``outputs/``, or ``reports/``; zero real NVDA metrics or plots.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from apex_quant.accounting import simulate_phase_portfolio
from apex_quant.calendar_utils import generate_phase_schedules, xnys_sessions
from apex_quant.evaluator import (
    ATTAINABILITY_PROXY_BASIS,
    EXECUTION_IDEALIZATION_DISCLOSURE,
    FIVE_PHASE_OVERLAP_DISCLOSURE,
    HINDSIGHT_ATTAINABILITY_TAG,
    NON_CONFIRMATORY_CAP_TAG,
    NON_CONFIRMATORY_NAV1_TAG,
    NON_CONFIRMATORY_REDUCED_BOOTSTRAP_TAG,
    PROMOTE_ML_HEADLINE,
    SHIP_EWMA_HEADLINE,
    HeadlineDisciplineError,
    _assert_confirmatory_bootstrap_config,
    _single_model_economics,
    build_reporting_waterfall,
    compute_annualized_excess_sharpe,
    compute_economics_and_turnover,
    compute_per_trade_realized_vol,
    compute_tracking_rmse_and_cap_audit,
    evaluate_promotion_gates,
    expand_block_start_indices,
    load_bootstrap_draw_indices,
    load_evaluator_config,
    reshape_daily_ledger_by_period,
    run_paired_block_bootstrap,
    sample_block_start_indices,
    save_bootstrap_draw_indices,
    summarize_five_phase_sensitivity,
    validate_after_trading_costs_phrasing,
    validate_verdict_headline,
    verify_gate_verdict,
)
from apex_quant.isolation import VaultIsolationError
from apex_quant.manifest import sha256_file
from apex_quant.models import compute_qlike, run_walk_forward_models
from apex_quant.protocol_loader import REPO_ROOT, load_protocol_lock
from apex_quant.schemas import read_issued_forecasts_parquet

RUNNER_PATH = REPO_ROOT / "scripts" / "run_phase4b_confirmatory.py"


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("run_phase4b_confirmatory", RUNNER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_synthetic_447_bootstrap_arrays(
    *,
    n: int = 447,
    seed: int = 123,
    chal_qlike_better: bool = True,
    chal_rmse_better: bool = True,
    chal_sharpe_shift: float = 0.0,
    cost_drag_chal_bps: float = 5.0,
    cost_drag_ref_bps: float = 5.0,
) -> dict[str, Any]:
    """Build deterministic in-memory 447-trade paired arrays for gate & bootstrap tests."""
    rng = np.random.default_rng(seed)
    tau = 0.08
    hold = 5
    scale = 252.0 / hold

    # True 5-session variance around (0.10^2) / scale ~ 2e-4
    y_true = np.exp(rng.normal(np.log(2.0e-4), 0.35, size=n))
    if chal_qlike_better:
        h_chal = y_true * np.exp(rng.normal(0.0, 0.08, size=n))
        h_ref = y_true * np.exp(rng.normal(0.35, 0.30, size=n))
    else:
        h_chal = y_true * np.exp(rng.normal(0.40, 0.30, size=n))
        h_ref = y_true * np.exp(rng.normal(0.0, 0.08, size=n))

    # Construct 5 daily gross returns per period with controlled realized VOL_i.
    z = rng.normal(0.0, 1.0, size=(n, hold))
    z_norm = z / np.sqrt(np.sum(z * z, axis=1, keepdims=True))

    if chal_rmse_better:
        vol_chal = np.clip(tau + rng.normal(0.0, 0.008, size=n), 0.02, 0.25)
        vol_ref = np.clip(tau + rng.normal(0.015, 0.028, size=n), 0.02, 0.25)
    else:
        vol_chal = np.clip(tau + rng.normal(0.018, 0.030, size=n), 0.02, 0.25)
        vol_ref = np.clip(tau + rng.normal(0.0, 0.008, size=n), 0.02, 0.25)

    # Gross daily returns scaled to match vol_chal / vol_ref exactly.
    gross_c = z_norm * (vol_chal[:, None] / math.sqrt(scale))
    gross_r = z_norm * (vol_ref[:, None] / math.sqrt(scale))

    # Add small mean drift so annualized Sharpe is realistic and controllable.
    cash_g = np.full((n, hold), 0.02 / 252.0, dtype=float)
    base_drift = 0.00025
    net_r = gross_r + base_drift
    net_c = gross_c + base_drift + chal_sharpe_shift * (tau / 252.0)

    # Book rebalance cost on hold_day 1 only (matching protocol accounting).
    net_c[:, 0] -= cost_drag_chal_bps / 10_000.0
    net_r[:, 0] -= cost_drag_ref_bps / 10_000.0

    # Build matching daily_ledger DataFrames for economics_and_turnover.
    def _to_ledger(gross_mat: np.ndarray, net_mat: np.ndarray, turn_per_rebal: float, bps: float) -> pd.DataFrame:
        rows = []
        nav = 100_000.0
        for t in range(n):
            for d in range(hold):
                r_net = float(net_mat[t, d])
                r_gross = float(gross_mat[t, d])
                g_c = float(cash_g[t, d])
                turn = turn_per_rebal * nav if d == 0 else 0.0
                cost = turn * (bps / 10_000.0)
                nav = nav * (1.0 + r_net)
                rows.append(
                    {
                        "trade_num": t + 1,
                        "hold_day": d + 1,
                        "gross_return": r_gross,
                        "net_return": r_net,
                        "cash_growth": g_c,
                        "nav": nav,
                        "turnover_dollars": turn,
                        "cost_dollars": cost,
                        "rebalance_occurred": d == 0,
                    }
                )
        return pd.DataFrame(rows)

    return {
        "y_true": y_true,
        "h_chal": h_chal,
        "h_ref": h_ref,
        "gross_c": gross_c,
        "gross_r": gross_r,
        "net_c": net_c,
        "net_r": net_r,
        "cash_g": cash_g,
        "to_ledger": _to_ledger,
    }


# ------------------------------------------- 1. Bootstrap & Persistence Tests

def test_paired_block_bootstrap_bounds_truncation_sensitivities_and_exact_replay(tmp_path: Path) -> None:
    """Verify B=10_000, seed=42, non-wrapping [0, N-L], truncation to 447, L in {4,6,12}, and bit-for-bit replay."""
    cfg = load_evaluator_config()
    assert cfg.replicates == 10_000
    assert cfg.seed == 42
    assert cfg.primary_block_length == 6
    assert cfg.sensitivity_block_lengths == (4, 12)
    assert cfg.truncate_to_periods == 447
    assert cfg.period_payload_daily_returns == 5

    data = _make_synthetic_447_bootstrap_arrays(n=447, seed=7)
    idx_dir = tmp_path / "boot_indices"
    res = run_paired_block_bootstrap(
        y_true=data["y_true"],
        h_chal=data["h_chal"],
        h_ref=data["h_ref"],
        gross_daily_returns_chal=data["gross_c"],
        gross_daily_returns_ref=data["gross_r"],
        net_daily_returns_chal=data["net_c"],
        net_daily_returns_ref=data["net_r"],
        cash_daily_growth=data["cash_g"],
        save_indices_dir=idx_dir,
    )

    assert res["config"]["replicates"] == 10_000
    assert res["config"]["seed"] == 42
    assert res["config"]["truncate_to_periods"] == 447
    assert set(res["sensitivities"].keys()) == {"4", "12"}

    # Check non-wrapping bounds [0, N - L] and block counts for L=6, 4, 12.
    for L in (6, 4, 12):
        starts = res["start_indices_by_block_length"][L]
        expected_blocks = math.ceil(447 / L)
        assert starts.shape == (10_000, expected_blocks)
        assert int(starts.min()) >= 0
        assert int(starts.max()) <= 447 - L
        expanded = expand_block_start_indices(starts[:5], L, 447)
        assert expanded.shape == (5, 447)
        assert int(expanded.min()) >= 0
        assert int(expanded.max()) <= 446

    # Verify deterministic disk persistence & bit-for-bit replay from saved indices.
    saved_l6_path = Path(res["saved_indices_files"]["6"]["path"])
    assert saved_l6_path.is_file()
    loaded_starts, meta, file_sha = load_bootstrap_draw_indices(saved_l6_path)
    assert meta["seed"] == 42
    assert meta["B"] == 10_000
    assert meta["N"] == 447
    assert meta["L"] == 6
    assert meta["schema_version"] == "1.0.0"
    assert file_sha == res["saved_indices_files"]["6"]["file_sha256"]
    assert np.array_equal(loaded_starts, res["start_indices_by_block_length"][6])

    # Saving a second time to another file must yield byte-identical SHA-256.
    second_save = save_bootstrap_draw_indices(
        loaded_starts, tmp_path / "copy_L6.npz", seed=42, n_periods=447, block_length=6
    )
    assert second_save["file_sha256"] == file_sha

    # Bit-for-bit replay using loaded draw indices.
    replayed = run_paired_block_bootstrap(
        y_true=data["y_true"],
        h_chal=data["h_chal"],
        h_ref=data["h_ref"],
        gross_daily_returns_chal=data["gross_c"],
        gross_daily_returns_ref=data["gross_r"],
        net_daily_returns_chal=data["net_c"],
        net_daily_returns_ref=data["net_r"],
        cash_daily_growth=data["cash_g"],
        sensitivity_block_lengths=(),
        precomputed_start_indices={6: loaded_starts},
    )
    for metric in ("qlike_diff", "rmse_diff", "sharpe_diff"):
        assert replayed["primary"][metric] == res["primary"][metric]

    # Tampered saved indices must fail verification.
    tampered_path = tmp_path / "tampered_L6.npz"
    with zipfile.ZipFile(saved_l6_path, "r") as src, zipfile.ZipFile(tampered_path, "w") as dst:
        for name in src.namelist():
            raw = src.read(name)
            if name == "metadata.json":
                m = json.loads(raw.decode("ascii"))
                m["indices_sha256"] = "0" * 64
                raw = json.dumps(m).encode("ascii")
            dst.writestr(name, raw)
    with pytest.raises(ValueError, match="digest mismatch"):
        load_bootstrap_draw_indices(tampered_path)


def test_paired_bootstrap_identical_indices_and_exact_manual_recomputation() -> None:
    """Identical models yield identically zero diffs; manual per-replicate loop matches vectorized engine."""
    data = _make_synthetic_447_bootstrap_arrays(n=120, seed=19)

    # Identical models MUST produce exactly 0.0 across all replicates (proves shared block indices).
    zero_res = run_paired_block_bootstrap(
        y_true=data["y_true"],
        h_chal=data["h_ref"],
        h_ref=data["h_ref"],
        gross_daily_returns_chal=data["gross_r"],
        gross_daily_returns_ref=data["gross_r"],
        net_daily_returns_chal=data["net_r"],
        net_daily_returns_ref=data["net_r"],
        cash_daily_growth=data["cash_g"],
        replicates=200,
        sensitivity_block_lengths=(),
    )
    for m in ("qlike_diff", "rmse_diff", "sharpe_diff"):
        assert zero_res["primary"][m]["ci95_lower"] == 0.0
        assert zero_res["primary"][m]["ci95_upper"] == 0.0
        assert zero_res["primary"][m]["p05"] == 0.0

    # Manual replicate-by-replicate verification on 25 replicates.
    starts = sample_block_start_indices(120, 6, replicates=25, seed=42)
    vec_res = run_paired_block_bootstrap(
        y_true=data["y_true"],
        h_chal=data["h_chal"],
        h_ref=data["h_ref"],
        gross_daily_returns_chal=data["gross_c"],
        gross_daily_returns_ref=data["gross_r"],
        net_daily_returns_chal=data["net_c"],
        net_daily_returns_ref=data["net_r"],
        cash_daily_growth=data["cash_g"],
        replicates=25,
        sensitivity_block_lengths=(),
        precomputed_start_indices={6: starts},
    )

    q_diffs, r_diffs, s_diffs = [], [], []
    for b in range(25):
        idx = []
        for s in starts[b]:
            idx.extend(range(int(s), int(s) + 6))
        idx = idx[:120]
        q_c = compute_qlike(data["y_true"][idx], data["h_chal"][idx])
        q_r = compute_qlike(data["y_true"][idx], data["h_ref"][idx])
        q_diffs.append(q_c - q_r)

        vc = compute_per_trade_realized_vol(data["gross_c"][idx])
        vr = compute_per_trade_realized_vol(data["gross_r"][idx])
        r_diffs.append(float(np.sqrt(np.mean((vc - 0.08) ** 2)) - np.sqrt(np.mean((vr - 0.08) ** 2))))

        sc = compute_annualized_excess_sharpe(data["net_c"][idx], data["cash_g"][idx])
        sr = compute_annualized_excess_sharpe(data["net_r"][idx], data["cash_g"][idx])
        s_diffs.append(sc - sr)

    assert math.isclose(vec_res["primary"]["qlike_diff"]["ci95_upper"], float(np.percentile(q_diffs, 97.5)), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(vec_res["primary"]["rmse_diff"]["ci95_upper"], float(np.percentile(r_diffs, 97.5)), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(vec_res["primary"]["sharpe_diff"]["p05"], float(np.percentile(s_diffs, 5.0)), rel_tol=1e-12, abs_tol=1e-12)


def test_bootstrap_qlike_negative_y_hard_fails_and_zero_y_preserved() -> None:
    data = _make_synthetic_447_bootstrap_arrays(n=60, seed=5)
    y_zero = data["y_true"].copy()
    y_zero[0] = 0.0
    res_zero = run_paired_block_bootstrap(
        y_true=y_zero,
        h_chal=data["h_chal"],
        h_ref=data["h_ref"],
        gross_daily_returns_chal=data["gross_c"],
        gross_daily_returns_ref=data["gross_r"],
        net_daily_returns_chal=data["net_c"],
        net_daily_returns_ref=data["net_r"],
        cash_daily_growth=data["cash_g"],
        replicates=50,
        sensitivity_block_lengths=(),
    )
    assert res_zero["point_estimates"]["qlike_audit_chal"]["y_zero_count"] == 1

    y_neg = data["y_true"].copy()
    y_neg[3] = -1e-6
    with pytest.raises(ValueError, match="negative"):
        run_paired_block_bootstrap(
            y_true=y_neg,
            h_chal=data["h_chal"],
            h_ref=data["h_ref"],
            gross_daily_returns_chal=data["gross_c"],
            gross_daily_returns_ref=data["gross_r"],
            net_daily_returns_chal=data["net_c"],
            net_daily_returns_ref=data["net_r"],
            cash_daily_growth=data["cash_g"],
            replicates=50,
            sensitivity_block_lengths=(),
        )


# ------------------------------------------- 2. All 3 Promotion Gates Decision Matrix (5 branches)

@pytest.mark.parametrize(
    "scenario,qlike_better,rmse_better,sharpe_shift,chal_turn_per_rebal,expected_decision,expected_gates",
    [
        ("pass_all_3", True, True, 0.25, 0.05, "PROMOTE_ML", (True, True, True, True, True)),
        ("fail_gate1_only", False, True, 0.25, 0.05, "SHIP_EWMA", (False, True, True, True, True)),
        ("fail_gate2_only", True, False, 0.25, 0.05, "SHIP_EWMA", (True, False, True, True, True)),
        ("fail_gate3_sharpe_only", True, True, -1.80, 0.05, "SHIP_EWMA", (True, True, False, True, False)),
        ("fail_gate3_turnover_only", True, True, 0.25, 0.30, "SHIP_EWMA", (True, True, True, False, False)),
    ],
)
def test_promotion_gates_all_five_branches_on_447_trades(
    scenario: str,
    qlike_better: bool,
    rmse_better: bool,
    sharpe_shift: float,
    chal_turn_per_rebal: float,
    expected_decision: str,
    expected_gates: tuple[bool, bool, bool, bool, bool],
) -> None:
    """Verify all 5 promotion gate branches, default ship, signed SHA-256, and exact headline."""
    data = _make_synthetic_447_bootstrap_arrays(
        n=447,
        seed=42,
        chal_qlike_better=qlike_better,
        chal_rmse_better=rmse_better,
        chal_sharpe_shift=sharpe_shift,
    )
    boot = run_paired_block_bootstrap(
        y_true=data["y_true"],
        h_chal=data["h_chal"],
        h_ref=data["h_ref"],
        gross_daily_returns_chal=data["gross_c"],
        gross_daily_returns_ref=data["gross_r"],
        net_daily_returns_chal=data["net_c"],
        net_daily_returns_ref=data["net_r"],
        cash_daily_growth=data["cash_g"],
        replicates=1_000,
        sensitivity_block_lengths=(),
    )
    ledger_c = data["to_ledger"](data["gross_c"], data["net_c"], chal_turn_per_rebal, 5.0)
    ledger_r = data["to_ledger"](data["gross_r"], data["net_r"], 0.05, 5.0)
    econ_5 = compute_economics_and_turnover(ledger_c, ledger_r, cost_bps=5.0)

    verdict = evaluate_promotion_gates(boot, econ_5, strict_confirmatory=False)
    assert verify_gate_verdict(verdict) is True
    assert verdict["confirmatory"] is False
    assert verdict["diagnostic_tag"] == NON_CONFIRMATORY_REDUCED_BOOTSTRAP_TAG

    g = verdict["gates"]
    actual_gates = (
        g["gate_1_forecast_accuracy"]["passed"],
        g["gate_2_risk_target_tracking"]["passed"],
        g["gate_3_implementation_economics"]["sharpe_lcb_passed"],
        g["gate_3_implementation_economics"]["turnover_passed"],
        g["gate_3_implementation_economics"]["passed"],
    )
    assert actual_gates == expected_gates, f"{scenario}: {actual_gates} != {expected_gates}"
    assert verdict["decision"] == expected_decision
    if expected_decision == "PROMOTE_ML":
        assert verdict["shipped_model"] == "Gamma_Boosted_Tree"
        assert verdict["headline"] == PROMOTE_ML_HEADLINE
    else:
        assert verdict["shipped_model"] == "QLIKE_Tuned_EWMA"
        assert verdict["headline"] == SHIP_EWMA_HEADLINE
    validate_verdict_headline(verdict["headline"], verdict)

    # Tampering with decision breaks verdict_sha256.
    tampered = dict(verdict)
    tampered["decision"] = "PROMOTE_ML" if expected_decision == "SHIP_EWMA" else "SHIP_EWMA"
    with pytest.raises(ValueError, match="verdict_sha256 mismatch"):
        verify_gate_verdict(tampered)


def test_after_trading_costs_wording_guard() -> None:
    """'after trading costs' phrasing is prohibited unless costs actually erased a gross ML advantage."""
    data = _make_synthetic_447_bootstrap_arrays(n=447, seed=11, chal_sharpe_shift=-0.20)
    boot = run_paired_block_bootstrap(
        y_true=data["y_true"],
        h_chal=data["h_chal"],
        h_ref=data["h_ref"],
        gross_daily_returns_chal=data["gross_c"],
        gross_daily_returns_ref=data["gross_r"],
        net_daily_returns_chal=data["net_c"],
        net_daily_returns_ref=data["net_r"],
        cash_daily_growth=data["cash_g"],
        replicates=200,
        sensitivity_block_lengths=(),
    )
    # Case A: ML already behind at 0 bps (-0.20) and behind at 5 bps -> costs_erased_gross_advantage is False.
    econ_0_neg = {"net_sharpe_diff": -0.05}
    econ_5_neg = {"net_sharpe_diff": -0.15, "gross_sharpe_diff": -0.05, "incremental_turnover_ratio": 0.2}
    v_neg = evaluate_promotion_gates(boot, econ_5_neg, economics_0bps=econ_0_neg, strict_confirmatory=False)
    assert v_neg["confirmatory"] is False
    assert v_neg["diagnostic_tag"] == NON_CONFIRMATORY_REDUCED_BOOTSTRAP_TAG
    assert v_neg["costs_erased_gross_advantage"] is False
    with pytest.raises(HeadlineDisciplineError, match="after trading costs"):
        validate_after_trading_costs_phrasing(
            "ML trailed EWMA after trading costs.", v_neg["costs_erased_gross_advantage"]
        )

    # Case B: ML ahead at 0 bps (+0.08) and STILL ahead at 5 bps (+0.03) -> False.
    econ_0_pos = {"net_sharpe_diff": 0.08}
    econ_5_still_pos = {"net_sharpe_diff": 0.03, "gross_sharpe_diff": 0.08, "incremental_turnover_ratio": 0.2}
    v_still = evaluate_promotion_gates(boot, econ_5_still_pos, economics_0bps=econ_0_pos, strict_confirmatory=False)
    assert v_still["confirmatory"] is False
    assert v_still["diagnostic_tag"] == NON_CONFIRMATORY_REDUCED_BOOTSTRAP_TAG
    assert v_still["costs_erased_gross_advantage"] is False
    with pytest.raises(HeadlineDisciplineError):
        validate_after_trading_costs_phrasing("Advantage lost after trading costs.", v_still["costs_erased_gross_advantage"])

    # Case C: ML ahead at 0 bps (+0.06) and flipped to <= 0 at 5 bps (-0.02) -> True (phrasing allowed).
    econ_5_flipped = {"net_sharpe_diff": -0.02, "gross_sharpe_diff": 0.06, "incremental_turnover_ratio": 0.2}
    v_flip = evaluate_promotion_gates(boot, econ_5_flipped, economics_0bps=econ_0_pos, strict_confirmatory=False)
    assert v_flip["confirmatory"] is False
    assert v_flip["diagnostic_tag"] == NON_CONFIRMATORY_REDUCED_BOOTSTRAP_TAG
    assert v_flip["costs_erased_gross_advantage"] is True
    validate_after_trading_costs_phrasing(
        "Gross advantage flipped against ML after trading costs.", v_flip["costs_erased_gross_advantage"]
    )

    # Wrong headline for decision raises HeadlineDisciplineError.
    with pytest.raises(HeadlineDisciplineError):
        validate_verdict_headline(PROMOTE_ML_HEADLINE, {**v_neg, "decision": "SHIP_EWMA"})


# ------------------------------------------- 3. 2x2 Cap Audit, Tracking RMSE & Waterfall Tests

def test_tracking_rmse_2x2_cap_audit_and_hindsight_attainability_on_447_trades() -> None:
    """Verify exact VOL_i, signed bias identity, 2x2 cap counts summing to 447, and hindsight tag."""
    n = 447
    tau = 0.08
    scale = 252.0 / 5.0

    # Exact controlled VOL_i: first 200 trades shortfall (0.06), next 247 trades overshoot (0.11).
    target_vol_c = np.concatenate([np.full(200, 0.06), np.full(247, 0.11)])
    target_vol_r = np.concatenate([np.full(100, 0.05), np.full(347, 0.12)])
    # Put all daily vol cleanly into equal daily magnitudes: r_d = vol / sqrt(252).
    gross_c = np.repeat((target_vol_c / math.sqrt(252.0))[:, None], 5, axis=1)
    gross_r = np.repeat((target_vol_r / math.sqrt(252.0))[:, None], 5, axis=1)

    # Exact 2x2 cap counts: 100 both, 80 ewma_only, 67 ml_only, 200 neither (total = 447).
    cap_c = np.array([True] * 100 + [False] * 80 + [True] * 67 + [False] * 200, dtype=bool)
    cap_r = np.array([True] * 100 + [True] * 80 + [False] * 67 + [False] * 200, dtype=bool)

    # Unscaled sleeve y_true: 150 trades < tau (0.06), 297 trades >= tau (0.12).
    sleeve_vols = np.concatenate([np.full(150, 0.06), np.full(297, 0.12)])
    y_sleeve = (sleeve_vols ** 2) / scale

    audit = compute_tracking_rmse_and_cap_audit(gross_c, gross_r, cap_c, cap_r, y_sleeve, vol_target=tau)
    assert audit["n_periods"] == 447

    expected_rmse_c = math.sqrt((200 * (0.06 - 0.08) ** 2 + 247 * (0.11 - 0.08) ** 2) / 447.0)
    expected_bias_c = (200 * (0.06 - 0.08) + 247 * (0.11 - 0.08)) / 447.0
    assert math.isclose(audit["chal"]["rmse"], expected_rmse_c, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(audit["chal"]["signed_bias"], expected_bias_c, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(
        audit["chal"]["unconditional_mean_overshoot"] - audit["chal"]["unconditional_mean_shortfall"],
        audit["chal"]["signed_bias"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert audit["chal"]["shortfall_count"] == 200
    assert audit["chal"]["overshoot_count"] == 247
    assert math.isclose(audit["chal"]["mean_shortfall"], 0.02, rel_tol=1e-12)
    assert math.isclose(audit["chal"]["mean_overshoot"], 0.03, rel_tol=1e-12)

    cells = audit["cap_audit_2x2"]["cells"]
    assert cells["both_capped"]["count"] == 100
    assert cells["ewma_only_capped"]["count"] == 80
    assert cells["ml_only_capped"]["count"] == 67
    assert cells["neither_capped"]["count"] == 200
    assert sum(c["count"] for c in cells.values()) == 447

    nc = audit["neither_capped_diagnostic"]
    assert nc["confirmatory"] is False
    assert nc["diagnostic_tag"] == NON_CONFIRMATORY_CAP_TAG
    assert nc["count"] == 200

    att = audit["ex_post_attainability_split"]
    assert att["confirmatory"] is False
    assert att["diagnostic_tag"] == HINDSIGHT_ATTAINABILITY_TAG
    assert att["unattainable_below_target"]["count"] == 150
    assert att["attainable_at_or_above_target"]["count"] == 297
    assert att["unattainable_below_target"]["count"] + att["attainable_at_or_above_target"]["count"] == 447


def test_waterfall_key_order_cost_grid_monotonicity_nav1_sanity_and_five_phase() -> None:
    """Verify strict waterfall key order, cost grid monotonicity, NAV=1 sanity, and 5-phase overlap warning."""
    # Build small deterministic market dataset (in-memory) and simulate across all 5 cost grid points.
    n_trades = 40
    sessions = [d.isoformat() for d in xnys_sessions("2015-01-02", "2016-06-30")]
    rng = np.random.default_rng(77)
    n_s = len(sessions)
    spy_ret = rng.normal(0.0004, 0.009, size=n_s)
    tlt_ret = rng.normal(0.0002, 0.006, size=n_s)
    spy_c = 200.0 * np.cumprod(1.0 + spy_ret)
    tlt_c = 120.0 * np.cumprod(1.0 + tlt_ret)
    spy_df = pd.DataFrame({"Close": spy_c, "Adj Close": spy_c, "Dividends": 0.0}, index=sessions)
    tlt_df = pd.DataFrame({"Close": tlt_c, "Adj Close": tlt_c, "Dividends": 0.0}, index=sessions)
    dtb3_df = pd.DataFrame({"session_date": sessions, "value": np.full(n_s, 1.5)})

    sched_rows = []
    for i in range(n_trades):
        idx = 5 + 5 * i
        sched_rows.append(
            {
                "phase_k": 0,
                "trade_num": i + 1,
                "freeze_date": sessions[idx],
                "entry_moc_date": sessions[idx + 1],
                "exit_maturity_date": sessions[idx + 6],
                "return_end_dates": sessions[idx + 2 : idx + 7],
            }
        )
    sched_df = pd.DataFrame(sched_rows)
    alloc_c = {r["freeze_date"]: float(np.clip(0.65 + 0.15 * math.sin(i), 0.2, 1.0)) for i, r in enumerate(sched_rows)}
    alloc_r = {r["freeze_date"]: 0.70 for r in sched_rows}

    grid_bps = (0.0, 2.0, 5.0, 10.0, 20.0)
    econ_by_bps = {}
    total_costs_c = []
    ann_net_rets_c = []
    for bps in grid_bps:
        sim_c = simulate_phase_portfolio(sched_df, spy_df, tlt_df, dtb3_df, alloc_c, phase_k=0, cost_bps=bps)
        sim_r = simulate_phase_portfolio(sched_df, spy_df, tlt_df, dtb3_df, alloc_r, phase_k=0, cost_bps=bps)
        econ = compute_economics_and_turnover(
            sim_c["daily_ledger"],
            sim_r["daily_ledger"],
            trade_log_chal=sim_c["trade_log"],
            trade_log_ref=sim_r["trade_log"],
            cost_bps=bps,
        )
        econ_by_bps[bps] = econ
        total_costs_c.append(econ["chal"]["total_cost_dollars"])
        ann_net_rets_c.append(econ["chal"]["ann_net_return"])

        # Exact fixed-notional NAV=1 sanity check.
        nav1 = econ["fixed_notional_nav1_sanity"]
        assert nav1["confirmatory"] is False
        assert nav1["diagnostic_tag"] == NON_CONFIRMATORY_NAV1_TAG
        tlog_c = sim_c["trade_log"]
        expected_nav1_turn = float(np.sum(tlog_c["turnover_dollars"] / tlog_c["N_pre"]) * (252.0 / len(sim_c["daily_ledger"])))
        assert math.isclose(nav1["chal"]["ann_turnover_nav1"], expected_nav1_turn, rel_tol=1e-12)

        # Also check fallback NAV=1 computation without trade_log agrees to < 1e-10.
        econ_no_tlog = compute_economics_and_turnover(sim_c["daily_ledger"], sim_r["daily_ledger"], cost_bps=bps)
        assert math.isclose(
            econ_no_tlog["fixed_notional_nav1_sanity"]["chal"]["ann_turnover_nav1"],
            expected_nav1_turn,
            rel_tol=1e-10,
        )

    # Monotonicity across cost grid {0, 2, 5, 10, 20} bps.
    assert all(total_costs_c[i] < total_costs_c[i + 1] for i in range(len(grid_bps) - 1))
    assert all(ann_net_rets_c[i] > ann_net_rets_c[i + 1] for i in range(len(grid_bps) - 1))

    # Five-phase sensitivity summary & sign reversal detection.
    five_phase = summarize_five_phase_sensitivity(
        {
            0: {"qlike_diff": -0.02, "rmse_diff": -0.004, "net_sharpe_diff_5bps": 0.05},
            1: {"qlike_diff": -0.01, "rmse_diff": 0.002, "net_sharpe_diff_5bps": 0.02},
            2: {"qlike_diff": -0.03, "rmse_diff": -0.001, "net_sharpe_diff_5bps": -0.01},
            3: {"qlike_diff": -0.015, "rmse_diff": -0.003, "net_sharpe_diff_5bps": 0.04},
            4: {"qlike_diff": -0.025, "rmse_diff": -0.002, "net_sharpe_diff_5bps": 0.03},
        }
    )
    assert five_phase["disclosure"] == FIVE_PHASE_OVERLAP_DISCLOSURE
    assert five_phase["metrics"]["qlike_diff"]["sign_reversal"] is False
    assert five_phase["metrics"]["rmse_diff"]["sign_reversal"] is True
    assert five_phase["metrics"]["rmse_diff"]["sign_reversals_vs_k0"] == 1
    assert math.isclose(five_phase["metrics"]["qlike_diff"]["range"], 0.02, rel_tol=1e-12)

    with pytest.raises(ValueError, match="exact phases"):
        summarize_five_phase_sensitivity({0: {"qlike_diff": -0.01}})

    # Assemble reporting waterfall and verify strict top-3 key sequence.
    data = _make_synthetic_447_bootstrap_arrays(n=n_trades, seed=9)
    boot = run_paired_block_bootstrap(
        y_true=data["y_true"],
        h_chal=data["h_chal"],
        h_ref=data["h_ref"],
        gross_daily_returns_chal=data["gross_c"],
        gross_daily_returns_ref=data["gross_r"],
        net_daily_returns_chal=data["net_c"],
        net_daily_returns_ref=data["net_r"],
        cash_daily_growth=data["cash_g"],
        replicates=100,
    )
    tracking = compute_tracking_rmse_and_cap_audit(
        data["gross_c"],
        data["gross_r"],
        np.zeros(n_trades, dtype=bool),
        np.zeros(n_trades, dtype=bool),
        data["y_true"],
    )
    wf = build_reporting_waterfall(boot, tracking, econ_by_bps, five_phase_sensitivity=five_phase)
    assert list(wf.keys())[:3] == ["sleeve_qlike", "gross_tracking_rmse", "net_economics"]
    assert list(wf["net_economics"]["cost_grid"].keys()) == ["0.0bps", "2.0bps", "5.0bps", "10.0bps", "20.0bps"]


# ------------------------------------------- 4. Locked Phase 4B Runner Tests

def test_phase4b_runner_isolation_guard_hard_fails_in_dev_and_missing_flag(tmp_path: Path) -> None:
    """Real vault_heldout/ run MUST hard-fail unless BOTH APEX_ENV=='confirmatory' AND --confirm flag are set."""
    runner = _load_runner_module()

    # 1. Default dev env, no flag -> VaultIsolationError
    with pytest.raises(VaultIsolationError):
        runner.enforce_phase4b_isolation_guard(
            synthetic_input_dir=None,
            output_dir=tmp_path / "out",
            confirm_phase4b_confirmatory_run=False,
            env={"APEX_ENV": "dev"},
        )

    # 2. dev env WITH confirm flag -> VaultIsolationError
    with pytest.raises(VaultIsolationError):
        runner.enforce_phase4b_isolation_guard(
            synthetic_input_dir=None,
            output_dir=tmp_path / "out",
            confirm_phase4b_confirmatory_run=True,
            env={"APEX_ENV": "dev"},
        )

    # 3. confirmatory env WITHOUT confirm flag -> VaultIsolationError
    with pytest.raises(VaultIsolationError):
        runner.enforce_phase4b_isolation_guard(
            synthetic_input_dir=None,
            output_dir=tmp_path / "out",
            confirm_phase4b_confirmatory_run=False,
            env={"APEX_ENV": "confirmatory"},
        )

    # 4. confirmatory env WITH confirm flag + forbidden --synthetic-fast-gamma -> VaultIsolationError
    with pytest.raises(VaultIsolationError):
        runner.enforce_phase4b_isolation_guard(
            synthetic_input_dir=None,
            output_dir=tmp_path / "out",
            confirm_phase4b_confirmatory_run=True,
            synthetic_fast_gamma=True,
            env={"APEX_ENV": "confirmatory"},
        )

    # 5. Synthetic dry-run pointing at vault_heldout/ -> VaultIsolationError
    with pytest.raises(VaultIsolationError):
        runner.enforce_phase4b_isolation_guard(
            synthetic_input_dir=REPO_ROOT / "vault_heldout" / "raw",
            output_dir=tmp_path / "out",
            confirm_phase4b_confirmatory_run=False,
            env={"APEX_ENV": "dev"},
        )

    # 6. Live CLI subprocess in dev mode MUST exit non-zero (code 2) with zero vault reads.
    env_dev = os.environ.copy()
    env_dev["APEX_ENV"] = "dev"
    proc = subprocess.run(
        [sys.executable, str(RUNNER_PATH), "--output-dir", str(tmp_path / "cli_out")],
        cwd=str(REPO_ROOT),
        env=env_dev,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2
    assert "ISOLATION HARD-FAIL" in proc.stderr


def _build_synthetic_full_span_fixture(fixture_dir: Path, *, seed: int = 2026) -> Path:
    """Create a strictly synthetic full-XNYS-span fixture inside pytest ``tmp_path`` (never in repo)."""
    lock = load_protocol_lock()
    sessions = [d.isoformat() for d in xnys_sessions("2014-09-02", str(lock.get("calendar.sample_end")), lock=lock)]
    n = len(sessions)
    rng = np.random.default_rng(seed)

    # Smooth regime-switching synthetic vol process so all 4 models fit cleanly without degeneracy.
    t_grid = np.linspace(0.0, 12.0 * math.pi, n)
    sigma_spy = 0.0075 + 0.0045 * np.abs(np.sin(t_grid))
    sigma_tlt = 0.0055 + 0.0025 * np.abs(np.cos(0.7 * t_grid))
    z1 = rng.normal(0.0, 1.0, size=n)
    z2 = rng.normal(0.0, 1.0, size=n)
    rho = -0.35 + 0.55 * (np.sin(0.25 * t_grid) > 0.3).astype(float)

    r_spy = 0.00035 + sigma_spy * z1
    r_tlt = 0.00015 + sigma_tlt * (rho * z1 + np.sqrt(1.0 - rho * rho) * z2)

    def _ohlcv(rets: np.ndarray, p0: float) -> pd.DataFrame:
        close = p0 * np.cumprod(1.0 + rets)
        open_p = close * np.exp(rng.normal(0.0, 0.0015, size=n))
        spread = np.abs(rng.normal(0.003, 0.001, size=n))
        high = np.maximum(open_p, close) * (1.0 + spread)
        low = np.minimum(open_p, close) * (1.0 - spread)
        return pd.DataFrame(
            {
                "Open": open_p,
                "High": high,
                "Low": low,
                "Close": close,
                "Adj Close": close,
                "Volume": np.full(n, 1_000_000, dtype=np.int64),
                "Dividends": np.zeros(n, dtype=float),
                "Stock Splits": np.zeros(n, dtype=float),
            },
            index=pd.DatetimeIndex(pd.to_datetime(sessions), name="Date"),
        )

    spy_df = _ohlcv(r_spy, 200.0)
    tlt_df = _ohlcv(r_tlt, 120.0)
    vix_close = np.clip(12.0 + 1400.0 * sigma_spy + rng.normal(0.0, 0.8, size=n), 9.0, 80.0)
    vix_df = pd.DataFrame(
        {"Close": vix_close},
        index=pd.DatetimeIndex(pd.to_datetime(sessions), name="Date"),
    )

    # Genuine synthetic ALFRED vintage tables (starting before download buffer so NYSE(t-2) PIT join runs end-to-end).
    vint_sessions = [d.isoformat() for d in xnys_sessions("2014-08-01", str(lock.get("calendar.sample_end")), lock=lock)]
    v_grid = np.linspace(0.0, 12.0 * math.pi, len(vint_sessions))
    dtb3_vint_df = pd.DataFrame(
        {
            "series_id": "DTB3",
            "observation_date": vint_sessions,
            "vintage_date": vint_sessions,
            "realtime_end": "9999-12-31",
            "value": np.clip(1.5 + 1.2 * np.sin(0.15 * v_grid), 0.05, 5.5),
            "is_missing_release": False,
        }
    )
    t10y2y_vint_df = pd.DataFrame(
        {
            "series_id": "T10Y2Y",
            "observation_date": vint_sessions,
            "vintage_date": vint_sessions,
            "realtime_end": "9999-12-31",
            "value": 0.6 + 0.8 * np.cos(0.12 * v_grid),
            "is_missing_release": False,
        }
    )

    fixture_dir.mkdir(parents=True, exist_ok=True)
    spy_df.to_parquet(fixture_dir / "SPY.parquet")
    tlt_df.to_parquet(fixture_dir / "TLT.parquet")
    vix_df.to_parquet(fixture_dir / "VIX.parquet")
    dtb3_vint_df.to_parquet(fixture_dir / "DTB3_vintages.parquet", index=False)
    t10y2y_vint_df.to_parquet(fixture_dir / "T10Y2Y_vintages.parquet", index=False)
    generate_phase_schedules(lock=lock).to_parquet(fixture_dir / "schedules.parquet", index=False)
    return fixture_dir


def test_phase4b_runner_synthetic_end_to_end_and_audit_packets(tmp_path: Path) -> None:
    """Run locked Phase 4B runner end-to-end on synthetic tmp_path fixture (447 trades, 5 phases, B=10_000)."""
    in_dir = _build_synthetic_full_span_fixture(tmp_path / "synthetic_inputs")
    out_dir = tmp_path / "synthetic_outputs"

    env_dev = os.environ.copy()
    env_dev["APEX_ENV"] = "dev"
    proc = subprocess.run(
        [
            sys.executable,
            str(RUNNER_PATH),
            "--synthetic-input-dir",
            str(in_dir),
            "--output-dir",
            str(out_dir),
            "--synthetic-fast-gamma",
        ],
        cwd=str(REPO_ROOT),
        env=env_dev,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"

    # 1. Verify RUN_RECEIPT.json completeness, timings, and every artifact SHA-256.
    receipt_path = out_dir / "RUN_RECEIPT.json"
    assert receipt_path.is_file()
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["status"] == "COMPLETED"
    assert receipt["mode"] == "synthetic_dry_run"
    assert receipt["nvda_touched"] is False
    assert receipt["protocol_lock_sha256"] == load_protocol_lock().sha256
    assert receipt["requirements_lock_sha256"] == sha256_file(REPO_ROOT / "requirements.lock")
    assert receipt["data_manifest_sha256"] == sha256_file(REPO_ROOT / "data" / "data_manifest.json")
    assert receipt["random_seeds"] == {"bootstrap_seed": 42, "model_random_state": 42}
    assert isinstance(receipt["git_dirty"], bool)

    timings = receipt["timings"]
    assert set(timings["by_model"].keys()) == {
        "QLIKE_Tuned_EWMA",
        "Fixed_EWMA_094",
        "Direct_HAR_RV",
        "Gamma_Boosted_Tree",
    }
    assert set(timings["by_phase"].keys()) == {"0", "1", "2", "3", "4"}
    assert len(timings["by_year"]) >= 9
    assert set(timings["by_model_and_year"].keys()) == set(timings["by_model"].keys())

    assert len(receipt["artifacts"]) >= 18
    for art in receipt["artifacts"]:
        p = out_dir / art["path"]
        assert p.is_file(), f"Missing receipt artifact: {art['path']}"
        assert sha256_file(p) == art["sha256"]
        assert p.stat().st_size == art["bytes"]
        assert "nvda" not in art["path"].lower()

    # 2. Verify signed gate_verdict.json and exact headline discipline.
    verdict = json.loads((out_dir / "gate_verdict.json").read_text(encoding="utf-8"))
    assert verify_gate_verdict(verdict) is True
    assert verdict["confirmatory"] is True
    assert verdict["verdict_sha256"] == receipt["gate_verdict_sha256"]
    assert verdict["confirmatory_scope"]["n_periods"] == 447
    assert verdict["confirmatory_scope"]["bootstrap_replicates"] == 10_000
    validate_verdict_headline(verdict["headline"], verdict)

    # 3. Verify waterfall ordering, disclosures, fixed-share sensitivity, & five-phase disclosure.
    wf = json.loads((out_dir / "waterfall_summary.json").read_text(encoding="utf-8"))
    assert list(wf.keys())[:3] == ["sleeve_qlike", "gross_tracking_rmse", "net_economics"]
    assert wf["net_economics"]["execution_idealization_disclosure"] == EXECUTION_IDEALIZATION_DISCLOSURE
    assert wf["five_phase_sensitivity"]["disclosure"] == FIVE_PHASE_OVERLAP_DISCLOSURE
    assert "strict_opposite_sign_vs_k0" in wf["five_phase_sensitivity"]["metrics"]["qlike_diff"]
    assert wf["gross_tracking_rmse"]["cap_audit_2x2"]["total_count"] == 447
    assert wf["gross_tracking_rmse"]["ex_post_attainability_split"]["diagnostic_tag"] == HINDSIGHT_ATTAINABILITY_TAG
    assert wf["gross_tracking_rmse"]["ex_post_attainability_split"]["basis"] == ATTAINABILITY_PROXY_BASIS
    assert wf["fixed_share_sensitivity"]["confirmatory"] is False
    assert wf["fixed_share_sensitivity"]["execution_mode"] == "prior_close_fixed_share_orders_log_funding_breach"

    # Verify prior-close fixed-share sensitivity JSON & funding_breach_log.parquet are emitted & hashed in receipt.
    art_paths = {a["path"] for a in receipt["artifacts"]}
    assert "fixed_share_sensitivity.json" in art_paths
    assert "funding_breach_log.parquet" in art_paths
    assert "AUDIT_PACKET_ENTRY_CLOSES.parquet" in art_paths
    fs_json = json.loads((out_dir / "fixed_share_sensitivity.json").read_text(encoding="utf-8"))
    assert fs_json["confirmatory"] is False
    assert fs_json["cost_bps"] == 5.0
    breach_df = pd.read_parquet(out_dir / "funding_breach_log.parquet")
    assert list(breach_df.columns) == [
        "model_name",
        "trade_num",
        "freeze_date",
        "entry_moc_date",
        "funding_breach",
        "funding_deficit_dollars",
        "post_cash",
    ]

    # 4. Verify persisted bootstrap draw indices (L=6, 4, 12) load cleanly with B=10_000, N=447.
    for L in (6, 4, 12):
        starts, meta, _ = load_bootstrap_draw_indices(out_dir / f"bootstrap_draw_indices_L{L}.npz")
        assert starts.shape == (10_000, math.ceil(447 / L))
        assert meta["B"] == 10_000 and meta["N"] == 447 and meta["L"] == L and meta["seed"] == 42

    # 5. Verify persisted issued forecast tables validate cleanly against Phase 3 schema.
    for tau_tag in ("tau8", "tau10"):
        for m_name in ("QLIKE_Tuned_EWMA", "Fixed_EWMA_094", "Direct_HAR_RV", "Gamma_Boosted_Tree"):
            fc_df = read_issued_forecasts_parquet(out_dir / "forecasts" / f"{m_name}_{tau_tag}.parquet")
            assert len(fc_df.loc[fc_df["phase_k"] == 0]) == 447

    # 6. Verify anonymous Phase 6 audit packets (REF / CHAL ONLY; zero real model names, decisions, or NVDA).
    ledger_pkt = pd.read_parquet(out_dir / "AUDIT_PACKET_LEDGER.parquet")
    metrics_pkt = pd.read_parquet(out_dir / "AUDIT_PACKET_METRICS.parquet")
    entry_closes_pkt = pd.read_parquet(out_dir / "AUDIT_PACKET_ENTRY_CLOSES.parquet")
    pkt_manifest_text = (out_dir / "AUDIT_PACKET_MANIFEST.json").read_text(encoding="utf-8")

    assert set(ledger_pkt["anonymous_id"].unique()) == {"REF", "CHAL"}
    assert len(ledger_pkt) == 2 * 2235
    assert set(metrics_pkt["anonymous_id"].unique()) == {"REF", "CHAL"}
    assert len(metrics_pkt) == 2 * 447
    assert len(entry_closes_pkt) == 447
    assert list(entry_closes_pkt.columns) == [
        "trade_num",
        "entry_moc_date",
        "spy_close",
        "tlt_close",
        "spy_adj_close",
        "tlt_adj_close",
        "spy_dist",
        "tlt_dist",
        "dtb3_pct",
    ]

    forbidden_tokens = ("ewma", "gamma", "boosted", "hgbr", "har", "qlike", "nvda", "promote_ml", "ship_ewma")
    packet_blobs = [pkt_manifest_text.lower()]
    for pkt_name, df in (
        ("AUDIT_PACKET_LEDGER.parquet", ledger_pkt),
        ("AUDIT_PACKET_METRICS.parquet", metrics_pkt),
        ("AUDIT_PACKET_ENTRY_CLOSES.parquet", entry_closes_pkt),
    ):
        schema_meta = pq.read_schema(out_dir / pkt_name)
        packet_blobs.append(str(schema_meta).lower())
        if schema_meta.metadata:
            packet_blobs.append(
                " ".join(f"{k.decode('utf-8', 'ignore')}={v.decode('utf-8', 'ignore')}" for k, v in schema_meta.metadata.items()).lower()
            )
        packet_blobs.append(" ".join(str(c) for c in df.columns).lower())
        for col in df.columns:
            if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
                packet_blobs.append(" ".join(str(v) for v in df[col].dropna().unique()).lower())

    for blob in packet_blobs:
        for tok in forbidden_tokens:
            if tok == "har":
                # Match standalone identifier segment (e.g., Direct_HAR_RV / har_rv) without matching spy_shares.
                assert re.search(r"(?<![a-z])har(?![a-z])", blob) is None, (
                    "Forbidden token 'har' leaked into anonymous Phase 6 audit packet"
                )
            else:
                assert tok not in blob, f"Forbidden token {tok!r} leaked into anonymous Phase 6 audit packet"

    # 7. Cross-check that Phase 6 anonymous packet replays exact primary bootstrap CIs bit-for-bit!
    starts_l6, _, _ = load_bootstrap_draw_indices(out_dir / "bootstrap_draw_indices_L6.npz")
    ref_m = metrics_pkt.loc[metrics_pkt["anonymous_id"] == "REF"].sort_values("trade_num")
    chal_m = metrics_pkt.loc[metrics_pkt["anonymous_id"] == "CHAL"].sort_values("trade_num")
    gross_cols = [f"gross_r_d{d}" for d in range(1, 6)]
    net_cols = [f"net_r_d{d}" for d in range(1, 6)]
    cash_cols = [f"cash_g_d{d}" for d in range(1, 6)]

    blind_replay = run_paired_block_bootstrap(
        y_true=ref_m["y_t"].to_numpy(dtype=float),
        h_chal=chal_m["h_t"].to_numpy(dtype=float),
        h_ref=ref_m["h_t"].to_numpy(dtype=float),
        gross_daily_returns_chal=chal_m[gross_cols].to_numpy(dtype=float),
        gross_daily_returns_ref=ref_m[gross_cols].to_numpy(dtype=float),
        net_daily_returns_chal=chal_m[net_cols].to_numpy(dtype=float),
        net_daily_returns_ref=ref_m[net_cols].to_numpy(dtype=float),
        cash_daily_growth=ref_m[cash_cols].to_numpy(dtype=float),
        sensitivity_block_lengths=(),
        precomputed_start_indices={6: starts_l6},
    )
    assert math.isclose(
        blind_replay["primary"]["qlike_diff"]["ci95_upper"],
        verdict["gates"]["gate_1_forecast_accuracy"]["ci95_upper"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        blind_replay["primary"]["rmse_diff"]["ci95_upper"],
        verdict["gates"]["gate_2_risk_target_tracking"]["ci95_upper"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )
    assert math.isclose(
        blind_replay["primary"]["sharpe_diff"]["p05"],
        verdict["gates"]["gate_3_implementation_economics"]["sharpe_diff_p05"],
        rel_tol=1e-12,
        abs_tol=1e-12,
    )


def test_timed_walk_forward_matches_phase3_run_walk_forward_bit_for_bit() -> None:
    """Confirm runner's timed walk-forward wrapper matches Phase 3 ``run_walk_forward_models`` bit-for-bit."""
    runner = _load_runner_module()
    feat_df = pd.read_parquet(REPO_ROOT / "data" / "warmup" / "features_warmup.parquet")
    sessions = feat_df.index.tolist()
    # Small 12-trade schedule strictly inside warm-up (<= 2017-12-29).
    sched_rows = []
    for i in range(12):
        idx = 260 + 5 * i
        sched_rows.append(
            {
                "phase_k": 0,
                "trade_num": i + 1,
                "freeze_date": sessions[idx],
                "entry_moc_date": sessions[idx + 1],
                "exit_maturity_date": sessions[idx + 6],
            }
        )
    sched_df = pd.DataFrame(sched_rows)
    fast_grid = runner._SYNTHETIC_FAST_GAMMA_GRID
    fast_iters = runner._SYNTHETIC_FAST_GAMMA_ITERS

    ref_out = run_walk_forward_models(
        feat_df,
        sched_df,
        vol_target=0.08,
        gamma_param_grid=fast_grid,
        gamma_iter_grid=fast_iters,
    )
    timed_out = runner._run_timed_walk_forward_models(
        feat_df,
        sched_df,
        vol_targets=(0.08,),
        gamma_param_grid=fast_grid,
        gamma_iter_grid=fast_iters,
    )
    for m_name in ("QLIKE_Tuned_EWMA", "Fixed_EWMA_094", "Direct_HAR_RV", "Gamma_Boosted_Tree"):
        pd.testing.assert_frame_equal(ref_out["forecasts_by_model"][m_name], timed_out["forecasts_by_tau"][0.08][m_name])


# ------------------------------------------- 5. Phase 4A Hardening Regression Tests (Opus & Astra)

def _valid_strict_bootstrap_stub(tmp_path: Path) -> dict[str, Any]:
    """Build a strict-confirmatory bootstrap result backed by real persisted ``.npz`` draw archives."""
    summaries_by_L: dict[int, dict[str, Any]] = {}
    saved_files: dict[str, dict[str, Any]] = {}
    boot_dir = tmp_path / "strict_boot_indices"
    for L in (6, 4, 12):
        starts = sample_block_start_indices(447, L, replicates=10_000, seed=42)
        saved = save_bootstrap_draw_indices(
            starts,
            boot_dir / f"bootstrap_draw_indices_L{L}.npz",
            seed=42,
            n_periods=447,
            block_length=L,
            truncate_to_periods=447,
        )
        saved_files[str(L)] = saved
        summaries_by_L[L] = {
            "block_length": L,
            "n_blocks": math.ceil(447 / L),
            "replicates": 10_000,
            "seed": 42,
            "n_periods": 447,
            "truncate_to_periods": 447,
            "indices_sha256": saved["indices_sha256"],
            "saved_indices": saved,
            "qlike_diff": {"point": -0.04, "ci95_lower": -0.06, "ci95_upper": -0.02},
            "rmse_diff": {"point": -0.005, "ci95_lower": -0.008, "ci95_upper": -0.002},
            "sharpe_diff": {"point": 0.05, "ci95_lower": -0.02, "ci95_upper": 0.12, "p05": 0.0},
        }

    return {
        "config": {
            "method": "paired_moving_block_bootstrap_non_wrapping",
            "replicates": 10_000,
            "seed": 42,
            "primary_block_length": 6,
            "sensitivity_block_lengths": [4, 12],
            "n_periods": 447,
            "truncate_to_periods": 447,
            "period_payload_daily_returns": 5,
            "vol_target": 0.08,
            "ci_method": "percentile",
            "epsilon_variance": 1e-10,
        },
        "primary": summaries_by_L[6],
        "sensitivities": {
            "4": summaries_by_L[4],
            "12": summaries_by_L[12],
        },
        "saved_indices_files": saved_files,
    }


def _valid_strict_econ_5bps() -> dict[str, Any]:
    return {
        "cost_bps": 5.0,
        "n_daily_sessions": 2235,
        "net_sharpe_diff": 0.05,
        "gross_sharpe_diff": 0.07,
        "incremental_turnover_ratio": 0.4,
    }


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("method", "circular_block_bootstrap"),
        ("replicates", 1_000),
        ("seed", 7),
        ("primary_block_length", 4),
        ("truncate_to_periods", 400),
        ("n_periods", 400),
        ("period_payload_daily_returns", 4),
        ("ci_method", "bca"),
        ("sensitivity_block_lengths", [4]),
        ("vol_target", 0.10),
        ("epsilon_variance", 1e-8),
    ],
)
def test_confirmatory_gate_rejects_non_locked_bootstrap_config(
    field: str, bad_value: Any, tmp_path: Path
) -> None:
    """Every single mismatched bootstrap config field MUST be rejected fail-closed."""
    cfg = load_evaluator_config()
    stub = _valid_strict_bootstrap_stub(tmp_path)
    _assert_confirmatory_bootstrap_config(stub["config"], cfg)  # baseline passes

    bad_cfg = dict(stub["config"])
    bad_cfg[field] = bad_value
    with pytest.raises(ValueError):
        _assert_confirmatory_bootstrap_config(bad_cfg, cfg)

    stub_bad = dict(stub, config=bad_cfg)
    with pytest.raises(ValueError):
        evaluate_promotion_gates(stub_bad, _valid_strict_econ_5bps())


def test_astra_b01_live_exploit_rejected_under_strict_confirmatory(tmp_path: Path) -> None:
    """Live non-locked bootstrap (vol_target=0.10, B=25, seed=7) & bad economics MUST fail closed."""
    data = _make_synthetic_447_bootstrap_arrays(n=447, seed=13)
    exploit_boot = run_paired_block_bootstrap(
        y_true=data["y_true"],
        h_chal=data["h_chal"],
        h_ref=data["h_ref"],
        gross_daily_returns_chal=data["gross_c"],
        gross_daily_returns_ref=data["gross_r"],
        net_daily_returns_chal=data["net_c"],
        net_daily_returns_ref=data["net_r"],
        cash_daily_growth=data["cash_g"],
        vol_target=0.10,
        replicates=25,
        seed=7,
        sensitivity_block_lengths=(),
    )
    with pytest.raises(ValueError):
        evaluate_promotion_gates(exploit_boot, _valid_strict_econ_5bps())

    # Strict confirmatory checks on saved_indices_files, cost_bps, n_daily_sessions, and finiteness.
    base_stub = _valid_strict_bootstrap_stub(tmp_path)
    base_econ5 = _valid_strict_econ_5bps()
    base_econ0 = {"cost_bps": 0.0, "n_daily_sessions": 2235, "net_sharpe_diff": 0.07}
    ok_verdict = evaluate_promotion_gates(base_stub, base_econ5, economics_0bps=base_econ0)
    assert ok_verdict["confirmatory"] is True
    assert ok_verdict["decision"] == "PROMOTE_ML"
    assert verify_gate_verdict(ok_verdict, require_confirmatory=True) is True

    # Missing saved_indices_files
    no_saved = dict(base_stub, saved_indices_files={})
    with pytest.raises(ValueError, match="saved_indices_files"):
        evaluate_promotion_gates(no_saved, base_econ5)

    # Mismatched primary saved indices_sha256
    bad_saved = dict(
        base_stub,
        saved_indices_files={
            **base_stub["saved_indices_files"],
            "6": {**base_stub["saved_indices_files"]["6"], "indices_sha256": "f" * 64},
        },
    )
    with pytest.raises(ValueError, match="indices_sha256"):
        evaluate_promotion_gates(bad_saved, base_econ5)

    # Wrong cost_bps or n_daily_sessions on economics_5bps / economics_0bps
    with pytest.raises(ValueError, match="cost_bps"):
        evaluate_promotion_gates(base_stub, {**base_econ5, "cost_bps": 10.0})
    with pytest.raises(ValueError, match="n_daily_sessions"):
        evaluate_promotion_gates(base_stub, {**base_econ5, "n_daily_sessions": 2200})
    with pytest.raises(ValueError, match="cost_bps"):
        evaluate_promotion_gates(base_stub, base_econ5, economics_0bps={**base_econ0, "cost_bps": 2.0})
    with pytest.raises(ValueError, match="n_daily_sessions"):
        evaluate_promotion_gates(base_stub, base_econ5, economics_0bps={**base_econ0, "n_daily_sessions": 2000})

    # Non-finite gate statistics must raise ValueError even in non-strict mode
    nan_stub = _valid_strict_bootstrap_stub(tmp_path / "nan_case")
    nan_stub["primary"]["qlike_diff"]["ci95_upper"] = math.nan
    with pytest.raises(ValueError, match="finite"):
        evaluate_promotion_gates(nan_stub, base_econ5, strict_confirmatory=False)

    inf_econ = {**base_econ5, "incremental_turnover_ratio": math.inf}
    with pytest.raises(ValueError, match="finite"):
        evaluate_promotion_gates(base_stub, inf_econ, strict_confirmatory=False)


def test_exact_gate_boundaries_and_multi_failure(tmp_path: Path) -> None:
    """Verify exact strict/non-strict inequalities at every gate threshold and multi-gate failure."""
    base_stub = _valid_strict_bootstrap_stub(tmp_path)

    def _eval(q_hi: float, r_hi: float, s_p05: float, turn: float, q_lo: float = -0.05) -> dict[str, Any]:
        stub = {
            **base_stub,
            "primary": {
                **base_stub["primary"],
                "qlike_diff": {"point": (q_lo + q_hi) / 2.0, "ci95_lower": q_lo, "ci95_upper": q_hi},
                "rmse_diff": {"point": r_hi - 0.002, "ci95_lower": r_hi - 0.004, "ci95_upper": r_hi},
                "sharpe_diff": {"point": s_p05 + 0.05, "ci95_lower": s_p05 - 0.02, "ci95_upper": s_p05 + 0.12, "p05": s_p05},
            },
        }
        econ = {**_valid_strict_econ_5bps(), "incremental_turnover_ratio": turn}
        return evaluate_promotion_gates(stub, econ, strict_confirmatory=False)

    # Gate 1 exact 0.0 -> FAIL (< 0.0 required)
    v_q0 = _eval(q_hi=0.0, r_hi=-0.001, s_p05=0.0, turn=0.5)
    assert v_q0["gates"]["gate_1_forecast_accuracy"]["passed"] is False
    assert v_q0["decision"] == "SHIP_EWMA"

    # Gate 2 exact 0.0 -> FAIL (< 0.0 required)
    v_r0 = _eval(q_hi=-0.001, r_hi=0.0, s_p05=0.0, turn=0.5)
    assert v_r0["gates"]["gate_2_risk_target_tracking"]["passed"] is False
    assert v_r0["decision"] == "SHIP_EWMA"

    # CI straddling 0.0 -> FAIL
    v_straddle = _eval(q_hi=0.001, r_hi=-0.001, s_p05=0.0, turn=0.5, q_lo=-0.03)
    assert v_straddle["gates"]["gate_1_forecast_accuracy"]["passed"] is False
    assert v_straddle["decision"] == "SHIP_EWMA"

    # Gate 3 Sharpe exact -0.10 -> PASS vs -0.100001 -> FAIL
    v_s_pass = _eval(q_hi=-0.001, r_hi=-0.001, s_p05=-0.10, turn=1.0)
    assert v_s_pass["gates"]["gate_3_implementation_economics"]["sharpe_lcb_passed"] is True
    assert v_s_pass["gates"]["gate_3_implementation_economics"]["turnover_passed"] is True
    assert v_s_pass["decision"] == "PROMOTE_ML"

    v_s_fail = _eval(q_hi=-0.001, r_hi=-0.001, s_p05=-0.100001, turn=0.5)
    assert v_s_fail["gates"]["gate_3_implementation_economics"]["sharpe_lcb_passed"] is False
    assert v_s_fail["decision"] == "SHIP_EWMA"

    # Gate 3 Turnover exact 1.000001 -> FAIL
    v_t_fail = _eval(q_hi=-0.001, r_hi=-0.001, s_p05=0.0, turn=1.000001)
    assert v_t_fail["gates"]["gate_3_implementation_economics"]["turnover_passed"] is False
    assert v_t_fail["decision"] == "SHIP_EWMA"

    # Simultaneous multi-gate failure -> SHIP_EWMA + exact prespecified headline
    v_multi = _eval(q_hi=0.02, r_hi=0.01, s_p05=-0.25, turn=1.5)
    assert v_multi["gates"]["gate_1_forecast_accuracy"]["passed"] is False
    assert v_multi["gates"]["gate_2_risk_target_tracking"]["passed"] is False
    assert v_multi["gates"]["gate_3_implementation_economics"]["passed"] is False
    assert v_multi["decision"] == "SHIP_EWMA"
    assert v_multi["headline"] == SHIP_EWMA_HEADLINE


def test_ledger_group_date_integrity_and_initial_nav_max_drawdown() -> None:
    """Reject malformed trade_num grouping / duplicate or unsorted dates; verify initial-NAV max drawdown."""
    # 5 distinct trade_nums sharing hold_days 1..5 MUST fail.
    bad_group = pd.DataFrame(
        {
            "trade_num": [1, 2, 3, 4, 5],
            "hold_day": [1, 2, 3, 4, 5],
            "gross_return": [0.001] * 5,
        }
    )
    with pytest.raises(ValueError, match="trade_num"):
        reshape_daily_ledger_by_period(bad_group, "gross_return")

    # Duplicate session_date MUST fail.
    dup_dates = pd.DataFrame(
        {
            "session_date": ["2015-01-05", "2015-01-06", "2015-01-06", "2015-01-08", "2015-01-09"],
            "trade_num": [1, 1, 1, 1, 1],
            "hold_day": [1, 2, 3, 4, 5],
            "gross_return": [0.001] * 5,
        }
    )
    with pytest.raises(ValueError, match="unique"):
        reshape_daily_ledger_by_period(dup_dates, "gross_return")

    # Unsorted / descending session_date MUST fail.
    unsorted_dates = pd.DataFrame(
        {
            "session_date": ["2015-01-05", "2015-01-07", "2015-01-06", "2015-01-08", "2015-01-09"],
            "trade_num": [1, 1, 1, 1, 1],
            "hold_day": [1, 2, 3, 4, 5],
            "gross_return": [0.001] * 5,
        }
    )
    with pytest.raises(ValueError, match="increasing"):
        reshape_daily_ledger_by_period(unsorted_dates, "gross_return")

    # Initial-NAV max drawdown on [-0.10, 0.0] MUST equal -0.10 (not 0.0).
    two_day = pd.DataFrame(
        {
            "net_return": [-0.10, 0.0],
            "gross_return": [-0.10, 0.0],
            "cash_growth": [0.0, 0.0],
            "nav": [90_000.0, 90_000.0],
            "turnover_dollars": [10_000.0, 0.0],
            "cost_dollars": [5.0, 0.0],
            "rebalance_occurred": [True, False],
        }
    )
    econ, _ = _single_model_economics(two_day, None, "test")
    assert math.isclose(econ["max_drawdown"], -0.10, rel_tol=1e-12, abs_tol=1e-12)


def test_exact_zero_label_qlike_and_independent_metric_oracle() -> None:
    """Verify y==0 yields exact log(max(h, 1e-10)) and raw inline NumPy oracle matches all metrics."""
    n = 30
    rng = np.random.default_rng(314)
    y = np.zeros(n, dtype=float)
    h_c = np.full(n, 2.5e-4, dtype=float)
    h_r = np.full(n, 5.0e-11, dtype=float)  # below eps=1e-10 -> floored at 1e-10

    gross_c = rng.normal(0.0002, 0.005, size=(n, 5))
    gross_r = rng.normal(0.0001, 0.006, size=(n, 5))
    cash_g = np.full((n, 5), 0.015 / 252.0, dtype=float)
    net_c = gross_c.copy()
    net_r = gross_r.copy()
    net_c[:, 0] -= 0.0001
    net_r[:, 0] -= 0.00005

    boot = run_paired_block_bootstrap(
        y_true=y,
        h_chal=h_c,
        h_ref=h_r,
        gross_daily_returns_chal=gross_c,
        gross_daily_returns_ref=gross_r,
        net_daily_returns_chal=net_c,
        net_daily_returns_ref=net_r,
        cash_daily_growth=cash_g,
        replicates=50,
        sensitivity_block_lengths=(),
    )
    # Exact raw y==0 evaluation QLIKE: log(max(h, 1e-10)) + 0.0
    assert math.isclose(boot["point_estimates"]["qlike_chal"], math.log(2.5e-4), rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(boot["point_estimates"]["qlike_ref"], math.log(1e-10), rel_tol=1e-12, abs_tol=1e-12)
    assert boot["point_estimates"]["qlike_audit_chal"]["y_zero_count"] == n
    assert boot["point_estimates"]["qlike_audit_ref"]["h_below_eps_count"] == n

    # Independent inline NumPy oracle (zero evaluator helper calls).
    tau = 0.08
    oracle_vol_c = np.sqrt((252.0 / 5.0) * np.sum(gross_c ** 2, axis=1))
    oracle_rmse_c = float(np.sqrt(np.mean((oracle_vol_c - tau) ** 2)))
    oracle_ex_c = (net_c - cash_g).ravel()
    oracle_sharpe_c = float((np.mean(oracle_ex_c) / np.std(oracle_ex_c, ddof=1)) * math.sqrt(252.0))

    audit = compute_tracking_rmse_and_cap_audit(gross_c, gross_r, np.zeros(n, bool), np.zeros(n, bool), y, vol_target=tau)
    assert math.isclose(audit["chal"]["rmse"], oracle_rmse_c, rel_tol=1e-12, abs_tol=1e-12)

    nav_c = 100_000.0 * np.cumprod(1.0 + net_c.ravel())
    nav_r = 100_000.0 * np.cumprod(1.0 + net_r.ravel())
    turn_c = np.where(np.arange(n * 5) % 5 == 0, 5_000.0, 0.0)
    turn_r = np.where(np.arange(n * 5) % 5 == 0, 3_000.0, 0.0)
    df_c = pd.DataFrame(
        {
            "net_return": net_c.ravel(),
            "gross_return": gross_c.ravel(),
            "cash_growth": cash_g.ravel(),
            "nav": nav_c,
            "turnover_dollars": turn_c,
            "cost_dollars": turn_c * 0.0005,
        }
    )
    df_r = pd.DataFrame(
        {
            "net_return": net_r.ravel(),
            "gross_return": gross_r.ravel(),
            "cash_growth": cash_g.ravel(),
            "nav": nav_r,
            "turnover_dollars": turn_r,
            "cost_dollars": turn_r * 0.0005,
        }
    )
    econ = compute_economics_and_turnover(df_c, df_r, cost_bps=5.0)
    oracle_turn_ratio_c = float((np.sum(turn_c) * (252.0 / (n * 5))) / np.mean(nav_c))
    assert math.isclose(econ["chal"]["ann_net_excess_sharpe"], oracle_sharpe_c, rel_tol=1e-12, abs_tol=1e-12)
    assert math.isclose(econ["chal"]["ann_turnover_ratio"], oracle_turn_ratio_c, rel_tol=1e-12, abs_tol=1e-12)


def test_favorable_subsets_cannot_override_all_447_gate2_rmse() -> None:
    """Favorable neither_capped & attainable subsets MUST NOT override unfavorable all-447-date Gate 2 RMSE."""
    n = 447
    tau = 0.08
    scale = 252.0 / 5.0
    # First 200 trades: neither_capped & attainable -> ML beats EWMA (0.081 vs 0.095).
    # Last 247 trades: both_capped & unattainable -> ML worse than EWMA (0.025 vs 0.065) so all-447 RMSE favors EWMA.
    vol_c = np.concatenate([np.full(200, 0.081), np.full(247, 0.025)])
    vol_r = np.concatenate([np.full(200, 0.095), np.full(247, 0.065)])
    gross_c = np.repeat((vol_c / math.sqrt(252.0))[:, None], 5, axis=1)
    gross_r = np.repeat((vol_r / math.sqrt(252.0))[:, None], 5, axis=1)
    cap_c = np.array([False] * 200 + [True] * 247, dtype=bool)
    cap_r = np.array([False] * 200 + [True] * 247, dtype=bool)
    y_sleeve = (np.concatenate([np.full(200, 0.12), np.full(247, 0.05)]) ** 2) / scale

    audit = compute_tracking_rmse_and_cap_audit(gross_c, gross_r, cap_c, cap_r, y_sleeve, vol_target=tau)
    # Subsets strongly favor ML, yet all-447 RMSE favors EWMA!
    assert audit["neither_capped_diagnostic"]["rmse_diff"] < 0.0
    assert audit["ex_post_attainability_split"]["attainable_at_or_above_target"]["rmse_diff"] < 0.0
    assert audit["rmse_diff"] > 0.0

    # Gate 2 evaluates strictly all 447 dates and rejects promotion.
    rng = np.random.default_rng(99)
    net_c = gross_c + rng.normal(0.0002, 0.001, size=(n, 5))
    net_r = gross_r + rng.normal(0.0002, 0.001, size=(n, 5))
    cash_g = np.full((n, 5), 0.01 / 252.0)
    boot = run_paired_block_bootstrap(
        y_true=y_sleeve,
        h_chal=y_sleeve * 1.01,
        h_ref=y_sleeve * 1.50,
        gross_daily_returns_chal=gross_c,
        gross_daily_returns_ref=gross_r,
        net_daily_returns_chal=net_c,
        net_daily_returns_ref=net_r,
        cash_daily_growth=cash_g,
        replicates=300,
        sensitivity_block_lengths=(),
    )
    verdict = evaluate_promotion_gates(boot, _valid_strict_econ_5bps(), strict_confirmatory=False)
    assert verdict["gates"]["gate_1_forecast_accuracy"]["passed"] is True
    assert verdict["gates"]["gate_2_risk_target_tracking"]["passed"] is False
    assert verdict["decision"] == "SHIP_EWMA"


def test_phase4b_runner_rejects_output_dir_inside_vault(tmp_path: Path) -> None:
    """output_dir inside vault_heldout/ MUST raise VaultIsolationError in BOTH confirmatory and dev modes."""
    runner = _load_runner_module()
    vault_out = REPO_ROOT / "vault_heldout" / "forbidden_out"

    # Confirmatory mode WITH --confirm flag still hard-fails when output_dir is inside vault_heldout/.
    with pytest.raises(VaultIsolationError, match="output_dir"):
        runner.enforce_phase4b_isolation_guard(
            synthetic_input_dir=None,
            output_dir=vault_out,
            confirm_phase4b_confirmatory_run=True,
            env={"APEX_ENV": "confirmatory"},
        )

    # Dev / synthetic dry-run mode also hard-fails when output_dir is inside vault_heldout/.
    synth_dir = tmp_path / "synth_in"
    synth_dir.mkdir()
    with pytest.raises(VaultIsolationError, match="output_dir"):
        runner.enforce_phase4b_isolation_guard(
            synthetic_input_dir=synth_dir,
            output_dir=vault_out,
            confirm_phase4b_confirmatory_run=False,
            env={"APEX_ENV": "dev"},
        )


def test_strict_confirmatory_rejects_hash_only_deleted_corrupted_and_tampered_archives(tmp_path: Path) -> None:
    """Reject hash-only stubs, malformed sensitivities, deleted/corrupted archives, and nested metadata tamper."""
    econ5 = _valid_strict_econ_5bps()

    # 1. Hash-only saved_indices_files with no 'path' / no files on disk
    boot_hash_only = _valid_strict_bootstrap_stub(tmp_path / "hash_only")
    boot_hash_only["saved_indices_files"] = {
        k: {"indices_sha256": v["indices_sha256"]} for k, v in boot_hash_only["saved_indices_files"].items()
    }
    with pytest.raises(ValueError, match="path"):
        evaluate_promotion_gates(boot_hash_only, econ5, strict_confirmatory=True)

    # 2. Malformed sensitivity entries ("4": None, "12": {})
    boot_mal_none = _valid_strict_bootstrap_stub(tmp_path / "mal_none")
    boot_mal_none["sensitivities"] = {**boot_mal_none["sensitivities"], "4": None}
    with pytest.raises(ValueError, match="sensitivities"):
        evaluate_promotion_gates(boot_mal_none, econ5, strict_confirmatory=True)

    boot_mal_empty = _valid_strict_bootstrap_stub(tmp_path / "mal_empty")
    boot_mal_empty["sensitivities"] = {**boot_mal_empty["sensitivities"], "12": {}}
    with pytest.raises(ValueError):
        evaluate_promotion_gates(boot_mal_empty, econ5, strict_confirmatory=True)

    # 3. Deleted archive file (L=6 deleted, and sensitivity L=4 deleted)
    boot_del6 = _valid_strict_bootstrap_stub(tmp_path / "del_6")
    Path(boot_del6["saved_indices_files"]["6"]["path"]).unlink()
    with pytest.raises(ValueError, match="L=6"):
        evaluate_promotion_gates(boot_del6, econ5, strict_confirmatory=True)

    boot_del4 = _valid_strict_bootstrap_stub(tmp_path / "del_4")
    Path(boot_del4["saved_indices_files"]["4"]["path"]).unlink()
    with pytest.raises(ValueError, match="L=4"):
        evaluate_promotion_gates(boot_del4, econ5, strict_confirmatory=True)

    # 4. Corrupted archive bytes (L=6 overwritten with garbage bytes)
    boot_corrupt = _valid_strict_bootstrap_stub(tmp_path / "corrupt_6")
    Path(boot_corrupt["saved_indices_files"]["6"]["path"]).write_bytes(b"not-a-valid-npz-archive")
    with pytest.raises(ValueError, match="L=6"):
        evaluate_promotion_gates(boot_corrupt, econ5, strict_confirmatory=True)

    # 5. Wrong file_sha256 or wrong indices_sha256 in saved_indices_files
    boot_bad_fsha = _valid_strict_bootstrap_stub(tmp_path / "bad_fsha")
    boot_bad_fsha["saved_indices_files"]["12"] = {
        **boot_bad_fsha["saved_indices_files"]["12"],
        "file_sha256": "0" * 64,
    }
    with pytest.raises(ValueError, match="file_sha256"):
        evaluate_promotion_gates(boot_bad_fsha, econ5, strict_confirmatory=True)

    boot_bad_isha = _valid_strict_bootstrap_stub(tmp_path / "bad_isha")
    boot_bad_isha["saved_indices_files"]["4"] = {
        **boot_bad_isha["saved_indices_files"]["4"],
        "indices_sha256": "e" * 64,
    }
    with pytest.raises(ValueError, match="indices_sha256"):
        evaluate_promotion_gates(boot_bad_isha, econ5, strict_confirmatory=True)

    # 6. Tampered nested primary metadata while top-level config stays locked
    for key, bad_val in (
        ("replicates", 1000),
        ("seed", 7),
        ("block_length", 4),
        ("indices_sha256", "d" * 64),
    ):
        boot_tamper_p = _valid_strict_bootstrap_stub(tmp_path / f"tamper_p_{key}")
        boot_tamper_p["primary"] = {**boot_tamper_p["primary"], key: bad_val}
        with pytest.raises(ValueError):
            evaluate_promotion_gates(boot_tamper_p, econ5, strict_confirmatory=True)

    # 7. Missing sensitivity summary or tampered sensitivities["12"]["seed"]
    boot_missing_s4 = _valid_strict_bootstrap_stub(tmp_path / "missing_s4")
    del boot_missing_s4["sensitivities"]["4"]
    with pytest.raises(ValueError, match="sensitivities"):
        evaluate_promotion_gates(boot_missing_s4, econ5, strict_confirmatory=True)

    boot_tamper_s12 = _valid_strict_bootstrap_stub(tmp_path / "tamper_s12")
    boot_tamper_s12["sensitivities"]["12"] = {**boot_tamper_s12["sensitivities"]["12"], "seed": 99}
    with pytest.raises(ValueError, match="seed"):
        evaluate_promotion_gates(boot_tamper_s12, econ5, strict_confirmatory=True)


def test_verify_gate_verdict_require_confirmatory_flag(tmp_path: Path) -> None:
    """verify_gate_verdict(..., require_confirmatory=True) rejects non-confirmatory verdicts."""
    boot = _valid_strict_bootstrap_stub(tmp_path)
    econ5 = _valid_strict_econ_5bps()

    conf_verdict = evaluate_promotion_gates(boot, econ5, strict_confirmatory=True)
    assert verify_gate_verdict(conf_verdict, require_confirmatory=True) is True

    non_conf_verdict = evaluate_promotion_gates(boot, econ5, strict_confirmatory=False)
    assert verify_gate_verdict(non_conf_verdict) is True
    with pytest.raises(ValueError, match="confirmatory"):
        verify_gate_verdict(non_conf_verdict, require_confirmatory=True)


