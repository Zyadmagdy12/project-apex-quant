"""Exhibit 0 constants, walk-forward invariants, and Panel 01 template checks."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from apex_quant.exhibit0_protocol import (
    EXHIBIT0_SAMPLE_ONLY,
    N_PATHS,
    N_SESSIONS,
    REAL_NVDA_METRICS_ALLOWED_FROM_PHASE,
    SEED,
    Exhibit0Spec,
    WalkForwardConfig,
    compute_conventional_r2,
    compute_extrapolation_audit,
    compute_r2_vs_last_price,
    compute_running_record_high_mask,
    render_panel_01_template,
    run_exhibit0_synthetic_protocol,
    run_path_walk_forward,
    simulate_random_walk_paths,
    validate_exhibit0_spec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PANEL_01_PNG = REPO_ROOT / "outputs" / "phase1" / "panel_01_template_synthetic.png"
PANEL_01_PDF = REPO_ROOT / "outputs" / "phase1" / "panel_01_template_synthetic.pdf"


# ---------------------------------------------------------------------------
# Existing 7 Exhibit 0 contract tests (preserved intact)
# ---------------------------------------------------------------------------


def test_default_spec_is_valid():
    validate_exhibit0_spec(Exhibit0Spec())


def test_constants_are_fixed():
    assert (N_PATHS, N_SESSIONS, SEED) == (50, 1500, 42)
    assert EXHIBIT0_SAMPLE_ONLY is True
    assert REAL_NVDA_METRICS_ALLOWED_FROM_PHASE == "4B"


@pytest.mark.parametrize(
    "field,value",
    [("n_paths", 49), ("n_sessions", 1000), ("seed", 7), ("sample_only", False)],
)
def test_deviating_spec_rejected(field, value):
    spec = dataclasses.replace(Exhibit0Spec(), **{field: value})
    with pytest.raises(ValueError):
        validate_exhibit0_spec(spec)


def test_real_nvda_locked_until_phase_4b():
    spec = dataclasses.replace(Exhibit0Spec(), real_nvda_allowed_from_phase="2")
    with pytest.raises(ValueError, match="4B"):
        validate_exhibit0_spec(spec)


# ---------------------------------------------------------------------------
# Walk-forward & extrapolation audit invariants
# ---------------------------------------------------------------------------


def test_simulate_random_walk_paths_deterministic():
    paths_a = simulate_random_walk_paths()
    paths_b = simulate_random_walk_paths()
    assert paths_a.shape == (N_PATHS, N_SESSIONS)
    assert np.array_equal(paths_a, paths_b)
    assert np.all(np.isfinite(paths_a))
    assert np.all(paths_a > 0.0)
    assert np.allclose(paths_a[:, 0], 100.0, atol=0.0)


def test_last_price_naive_achieves_zero_r2_vs_last_price():
    paths = simulate_random_walk_paths(n_paths=2, n_sessions=300, seed=SEED)
    cfg = WalkForwardConfig(n_lags=5, warmup_sessions=100, refit_every=50)
    res = run_path_walk_forward(paths[0], config=cfg, path_index=0)
    assert abs(res.metrics.r2_vs_last_naive) < 1e-12
    direct = compute_r2_vs_last_price(res.y_true, res.p_last, res.p_last)
    assert abs(direct) < 1e-12


def test_denominator_positive_guard_raises_on_constant_path():
    const_y = np.full(100, 100.0)
    const_last = np.full(100, 100.0)
    const_pred = np.full(100, 100.0)
    with pytest.raises(ValueError, match="positive"):
        compute_r2_vs_last_price(const_y, const_last, const_pred)
    with pytest.raises(ValueError, match="positive"):
        compute_conventional_r2(const_y, const_pred)

    const_path = np.full(300, 100.0)
    cfg = WalkForwardConfig(n_lags=5, warmup_sessions=100, refit_every=25)
    with pytest.raises(ValueError, match="positive"):
        run_path_walk_forward(const_path, config=cfg)


def test_rf_predictions_within_training_response_bounds():
    # Strongly trending path with oscillations so RF faces new highs outside y_train.
    t = np.arange(320, dtype=np.float64)
    prices = 100.0 + 0.45 * t + 2.0 * np.sin(0.25 * t)
    cfg = WalkForwardConfig(n_lags=5, warmup_sessions=80, refit_every=10)
    res = run_path_walk_forward(prices, config=cfg, path_index=0)

    assert np.all(res.pred_rf >= res.rf_train_min - 1e-12)
    assert np.all(res.pred_rf <= res.rf_train_max + 1e-12)
    # On record-high origins, RF cannot extrapolate above current price P_t.
    rh = res.is_record_high
    assert np.any(rh)
    assert np.all(res.pred_rf[rh] <= res.p_last[rh] + 1e-12)


def test_running_record_high_mask_strictly_causal_and_retains_reversals():
    # Craft deterministic series with clear record highs followed by BOTH
    # continuations (P_{t+1} > P_t) and reversals (P_{t+1} < P_t).
    base = np.linspace(100.0, 120.0, 90)
    tail = np.array(
        [
            121.0,  # record high -> next is 122.0 (continuation)
            122.0,  # record high -> next is 119.0 (reversal)
            119.0,  # not record high
            123.0,  # record high -> next is 120.5 (reversal)
            120.5,  # not record high
            124.0,  # record high -> next is 125.0 (continuation)
            125.0,  # record high -> next is 121.0 (reversal)
            121.0,
        ]
    )
    prices_a = np.concatenate([base, tail])
    # Mutate strictly future prices after index 92 (after 122.0 -> 119.0)
    prices_b = prices_a.copy()
    prices_b[93:] = 9999.0

    mask_a = compute_running_record_high_mask(prices_a)
    mask_b = compute_running_record_high_mask(prices_b)
    assert np.array_equal(mask_a[:93], mask_b[:93])

    # Walk-forward prefixes must also be strictly invariant to future mutations.
    cfg = WalkForwardConfig(n_lags=5, warmup_sessions=60, refit_every=10)
    res_a = run_path_walk_forward(prices_a, config=cfg)
    # Truncate path at index 92 (origin <= 91) and confirm identical predictions/masks.
    res_prefix = run_path_walk_forward(prices_a[:93], config=cfg)
    keep = res_a.origins <= 91
    assert np.array_equal(res_a.is_record_high[keep], res_prefix.is_record_high)
    assert np.allclose(res_a.pred_ols[keep], res_prefix.pred_ols, atol=1e-12)
    assert np.allclose(res_a.pred_rf[keep], res_prefix.pred_rf, atol=1e-12)

    # Extrapolation audit retains both continuations and reversals.
    audit = compute_extrapolation_audit([res_a])
    assert audit.n_reversals >= 2
    assert audit.n_continuations >= 2
    assert audit.n_reversals + audit.n_continuations == audit.n_record_highs


@pytest.fixture(scope="module")
def full_exhibit0_result():
    return run_exhibit0_synthetic_protocol()


def test_full_50_path_protocol_structural_invariants(full_exhibit0_result):
    res = full_exhibit0_result
    assert len(res.path_results) == N_PATHS
    assert res.paths.shape == (N_PATHS, N_SESSIONS)

    for path_res in res.path_results:
        # Exact zero relative skill for Last-Price Naive on all 50 paths.
        assert abs(path_res.metrics.r2_vs_last_naive) < 1e-12
        # All metrics finite (no predetermined model-ranking assertions!).
        for val in (
            path_res.metrics.r2_naive,
            path_res.metrics.r2_ols,
            path_res.metrics.r2_rf,
            path_res.metrics.r2_vs_last_ols,
            path_res.metrics.r2_vs_last_rf,
        ):
            assert np.isfinite(val)
        # RF predictions strictly bounded by training-response interval at every step.
        assert np.all(path_res.pred_rf >= path_res.rf_train_min - 1e-12)
        assert np.all(path_res.pred_rf <= path_res.rf_train_max + 1e-12)

    # Audit aggregates record highs causally and retains next-day reversals.
    audit = res.audit
    assert audit.n_record_highs > 0
    assert audit.n_reversals > 0
    assert audit.n_continuations > 0
    assert audit.n_reversals + audit.n_continuations == audit.n_record_highs
    assert audit.rf_non_extrapolation_rate == pytest.approx(1.0, abs=1e-12)


def test_panel_01_outputs_generated_and_renderable(full_exhibit0_result, tmp_path):
    # Verify renderer produces valid non-empty PNG & PDF outputs cleanly.
    tmp_png = tmp_path / "panel_01_check.png"
    tmp_pdf = tmp_path / "panel_01_check.pdf"
    render_panel_01_template(full_exhibit0_result, png_path=tmp_png, pdf_path=tmp_pdf, dpi=150)
    assert tmp_png.is_file() and tmp_png.stat().st_size > 10_000
    assert tmp_pdf.is_file() and tmp_pdf.stat().st_size > 10_000
    assert tmp_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert tmp_pdf.read_bytes()[:5] == b"%PDF-"

    # Verify committed Phase 1 synthetic outputs exist and are non-empty.
    assert PANEL_01_PNG.is_file() and PANEL_01_PNG.stat().st_size > 50_000
    assert PANEL_01_PDF.is_file() and PANEL_01_PDF.stat().st_size > 10_000
    assert PANEL_01_PNG.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert PANEL_01_PDF.read_bytes()[:5] == b"%PDF-"


# ---------------------------------------------------------------------------
# Phase 1 Step 3 line-by-line metric & isolation audit edge-case tests
# ---------------------------------------------------------------------------


def test_r2_vs_last_price_exact_formula_and_zero_denom_with_nonzero_error():
    y_true = np.array([102.0, 99.0, 105.0])
    p_last = np.array([100.0, 102.0, 99.0])
    y_pred = np.array([101.0, 100.0, 103.0])
    # denom = (2)^2 + (-3)^2 + (6)^2 = 49; num = (1)^2 + (-1)^2 + (2)^2 = 6
    expected = 1.0 - 6.0 / 49.0
    assert compute_r2_vs_last_price(y_true, p_last, y_pred) == pytest.approx(expected, abs=1e-12)

    # Even when predictions deviate from constant prices (nonzero numerator), zero denominator MUST raise.
    const_p = np.array([50.0, 50.0, 50.0])
    bad_pred = np.array([51.0, 49.0, 52.0])
    with pytest.raises(ValueError, match="positive"):
        compute_r2_vs_last_price(const_p, const_p, bad_pred)


def test_extrapolation_audit_retains_100_percent_reversals_without_hindsight():
    # Construct a path where every OOS running record high is immediately followed by a reversal.
    base = np.linspace(100.0, 110.0, 70)
    tail = np.array([109.0, 112.0, 108.0, 115.0, 107.0, 118.0, 106.0])
    prices = np.concatenate([base, tail])
    cfg = WalkForwardConfig(n_lags=5, warmup_sessions=70, refit_every=5)
    res = run_path_walk_forward(prices, config=cfg, path_index=0)

    # Record highs in OOS origins [70..75] are indices 71 (112->108), 73 (115->107), 75 (118->106).
    audit = compute_extrapolation_audit([res])
    assert audit.n_record_highs == 3
    assert audit.n_reversals == 3
    assert audit.n_continuations == 0
    assert audit.reversal_rate == pytest.approx(1.0)
    assert np.all(audit.y_true < audit.p_last)


def test_raw_nvda_hashed_in_manifest_and_zero_real_nvda_outside_vault():
    import json
    import re
    from apex_quant.isolation import scan_workspace_leaks

    manifest_path = REPO_ROOT / "data" / "data_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    nvda_entries = [
        e for e in manifest["files"] if e["path"] == "vault_heldout/raw/NVDA.parquet"
    ]
    assert len(nvda_entries) == 1
    entry = nvda_entries[0]
    assert entry["partition"] == "vault_heldout"
    assert entry["ticker"] == "NVDA"
    assert re.match(r"^[0-9a-f]{64}$", entry["sha256"])

    # Outside vault_heldout/, zero real NVDA metrics or plots exist in pre-4B paths.
    scan = scan_workspace_leaks()
    receipt_path = REPO_ROOT / "outputs" / "phase4b" / "RUN_RECEIPT.json"
    post_4b = False
    if receipt_path.is_file():
        rr = json.loads(receipt_path.read_text(encoding="utf-8"))
        post_4b = rr.get("status") == "COMPLETED" and rr.get("mode") == "confirmatory"
    if post_4b:
        pre4b_findings = [
            f
            for f in scan.findings
            if not f.path.startswith(("outputs/phase4b/", "outputs/phase5/", "reports/phase5/"))
        ]
        assert not pre4b_findings, pre4b_findings
        assert not any(
            "nvda" in f.lower() and not f.startswith("outputs/phase5/")
            for f in scan.output_files_checked
        )
    else:
        assert scan.passed, scan.findings
        assert not any("nvda" in f.lower() for f in scan.output_files_checked)
    assert not any("nvda" in f.lower() for f in scan.data_files_checked)
