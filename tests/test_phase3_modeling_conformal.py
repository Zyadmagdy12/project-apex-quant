"""Phase 3 test suite: persisted forecast schema, 4 walk-forward variance models,
purged/embargoed inner CV, w^T Sigma_t w correlation attribution, and 104-score same-phase conformal.

All multi-year synthetic fixtures stay strictly in memory or pytest ``tmp_path``;
real-data tests read strictly from ``data/warmup/*.parquet`` (<= 2017-12-29).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor

from apex_quant.attribution import (
    STARTING_WEIGHT_APPROXIMATION_DISCLOSURE,
    compute_covariance_sleeve_variance,
    run_correlation_attribution,
)
from apex_quant.calendar_utils import generate_phase_schedules, xnys_sessions
from apex_quant.conformal import (
    apply_conformal_defensive_policy,
    compute_conformal_quantile_multiplier,
    load_conformal_config,
    run_delayed_aci_sensitivity,
    summarize_conformal_diagnostics,
)
from apex_quant.features import (
    DEFAULT_WARMUP_FEATURES_PATH,
    FEATURE_COLUMNS,
    load_warmup_inputs,
)
from apex_quant.isolation import dev_read_parquet
from apex_quant.models import (
    ALL_MODEL_NAMES,
    DirectHARRVModel,
    FixedEWMAModel,
    GammaBoostedTreeModel,
    QLIKETunedEWMAModel,
    audit_qlike_inputs,
    build_purged_embargoed_splits,
    compute_ewma_daily_variance,
    compute_point_allocation,
    compute_qlike,
    extract_model_features,
    load_modeling_config,
    run_walk_forward_models,
)
from apex_quant.schemas import (
    IssuedForecastRecord,
    SchemaError,
    compute_feature_row_hash,
    compute_model_config_hash,
    read_issued_forecasts_parquet,
    validate_issued_forecast_record,
    write_issued_forecasts_parquet,
)


def _valid_forecast_record(**overrides) -> dict:
    base = {
        "freeze_date": "2017-06-05",
        "feature_hash": compute_feature_row_hash([0.001, 0.002], ["f1", "f2"]),
        "train_cutoff": "2017-05-25",
        "label_cutoff": "2017-06-02",
        "model_config_hash": compute_model_config_hash({"model": "Gamma_Boosted_Tree", "seed": 42}),
        "h_t": 0.00025,
        "a_t": 0.7126966450997984,
        "cap_flag": False,
        "model_name": "Gamma_Boosted_Tree",
        "phase_k": 0,
        "vol_target": 0.08,
        "entry_moc_date": "2017-06-06",
        "exit_maturity_date": "2017-06-13",
        "y_zero_clamp_count": 0,
    }
    base.update(overrides)
    return base


def _build_warmup_schedule_from_features(feat_df: pd.DataFrame, start_idx: int = 255, n_trades: int = 12) -> pd.DataFrame:
    """Build a valid non-overlapping 5-session warm-up trade schedule strictly <= 2017-12-29."""
    dates = feat_df.index.tolist()
    hold = 5
    rows = []
    for t_num in range(1, n_trades + 1):
        f_i = start_idx + (t_num - 1) * hold
        e_i = f_i + 1
        x_i = e_i + hold
        assert x_i < len(dates)
        rows.append(
            {
                "phase_k": 0,
                "trade_num": t_num,
                "freeze_date": dates[f_i],
                "entry_moc_date": dates[e_i],
                "exit_maturity_date": dates[x_i],
                "return_end_dates": dates[e_i + 1 : x_i + 1],
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------- 1. Persisted issued-forecast schema

def test_issued_forecast_schema_valid_and_parquet_roundtrip(tmp_path):
    rec = validate_issued_forecast_record(_valid_forecast_record())
    assert isinstance(rec, IssuedForecastRecord)
    assert len(rec.feature_hash) == 64 and len(rec.model_config_hash) == 64

    out_path = tmp_path / "issued_forecasts.parquet"
    write_issued_forecasts_parquet([rec, _valid_forecast_record(freeze_date="2017-06-12", entry_moc_date="2017-06-13", exit_maturity_date="2017-06-20")], out_path)
    loaded = read_issued_forecasts_parquet(out_path)
    assert len(loaded) == 2
    assert loaded["freeze_date"].tolist() == ["2017-06-05", "2017-06-12"]


@pytest.mark.parametrize(
    "bad_override,match_text",
    [
        ({"train_cutoff": "2017-06-06"}, "train_cutoff"),
        ({"label_cutoff": "2017-06-06"}, "label_cutoff"),
        ({"entry_moc_date": "2017-06-05"}, "entry_moc_date"),
        ({"exit_maturity_date": "2017-06-06"}, "exit_maturity_date"),
        ({"h_t": 0.0}, "h_t"),
        ({"h_t": -1e-5}, "h_t"),
        ({"h_t": math.nan}, "h_t"),
        ({"h_t": math.inf}, "h_t"),
        ({"a_t": -0.01}, "a_t"),
        ({"a_t": 1.0001}, "a_t"),
        ({"a_t": math.nan}, "a_t"),
        ({"feature_hash": "A" * 64}, "feature_hash"),
        ({"feature_hash": "deadbeef"}, "feature_hash"),
        ({"model_config_hash": "z" * 64}, "model_config_hash"),
        ({"y_zero_clamp_count": -1}, "y_zero_clamp_count"),
        ({"extra_leak_field": 123}, "unexpected field"),
    ],
)
def test_issued_forecast_schema_rejects_invalid_records(bad_override, match_text):
    with pytest.raises(SchemaError, match=match_text):
        validate_issued_forecast_record(_valid_forecast_record(**bad_override), leverage_cap=1.0)


# ------------------------------------------- 2. Purged 5-session embargo & Gamma HGBR

def test_purged_embargoed_cv_enforces_maturity_zero_overlap_and_min_5_session_embargo():
    feat_df = dev_read_parquet(DEFAULT_WARMUP_FEATURES_PATH)
    # Include BOTH mature and immature rows (cutoff in mid-2017) to verify strict maturity gating.
    cutoff = "2017-06-30"
    all_sessions = feat_df.index.tolist()
    pos = {d: i for i, d in enumerate(all_sessions)}

    folds = build_purged_embargoed_splits(
        feat_df.index.tolist(),
        feat_df["entry_moc_date"].tolist(),
        feat_df["exit_maturity_date"].tolist(),
        current_freeze_date=cutoff,
        n_splits=3,
        embargo_sessions=5,
        session_calendar=all_sessions,
    )
    assert len(folds) == 3

    for fold in folds:
        assert fold.train_indices.size > 0 and fold.val_indices.size > 0
        # Zero intersection between train and val indices.
        assert set(fold.train_indices.tolist()).isdisjoint(set(fold.val_indices.tolist()))

        # (a) Maturity gate: every train AND val row satisfies exit_maturity_date <= cutoff.
        train_exits = [str(feat_df.iloc[i]["exit_maturity_date"]) for i in fold.train_indices]
        val_exits = [str(feat_df.iloc[i]["exit_maturity_date"]) for i in fold.val_indices]
        assert max(train_exits) <= cutoff
        assert max(val_exits) <= cutoff

        # (b) Purge: ZERO overlap between any training [entry, exit] and any validation [entry, exit].
        val_min_entry = min(pos[str(feat_df.iloc[i]["entry_moc_date"])] for i in fold.val_indices)
        val_max_exit = max(pos[str(feat_df.iloc[i]["exit_maturity_date"])] for i in fold.val_indices)
        val_min_freeze = min(pos[str(feat_df.index[i])] for i in fold.val_indices)

        for tr_i in fold.train_indices:
            tr_f = pos[str(feat_df.index[tr_i])]
            tr_e = pos[str(feat_df.iloc[tr_i]["entry_moc_date"])]
            tr_x = pos[str(feat_df.iloc[tr_i]["exit_maturity_date"])]
            # Label window disjointness: [tr_e, tr_x] cannot intersect [val_min_entry, val_max_exit].
            assert tr_x < val_min_entry or tr_e > val_max_exit
            # (c) Minimum 5-session embargo buffer around validation boundary.
            assert val_min_freeze - tr_x >= 5
            assert val_min_freeze - tr_f >= 5

        assert fold.min_boundary_gap_sessions >= 5
        assert fold.n_purged_or_embargoed >= 5

    # Reject embargo < 5 per protocol lock.
    with pytest.raises(ValueError, match="embargo_sessions must be >= 5"):
        build_purged_embargoed_splits(
            feat_df.index.tolist(),
            feat_df["entry_moc_date"].tolist(),
            feat_df["exit_maturity_date"].tolist(),
            current_freeze_date=cutoff,
            embargo_sessions=4,
        )


def test_gamma_boosted_tree_locks_sklearn_excludes_meta_and_logs_zero_clamps():
    feat_df = dev_read_parquet(DEFAULT_WARMUP_FEATURES_PATH).copy()
    cutoff = "2017-09-29"

    # Inject 3 exact y_t == 0.0 rows strictly before cutoff to verify Gamma clamping + audit count.
    mature_mask = feat_df["label_is_mature"] & (feat_df["exit_maturity_date"] <= cutoff)
    mature_dates = feat_df.index[mature_mask].tolist()
    feat_with_zeros = feat_df.copy()
    feat_with_zeros.loc[mature_dates[:3], "y_t"] = 0.0

    # Also mutate future labels (> cutoff) drastically to verify strict maturity gating.
    feat_future_mutated = feat_with_zeros.copy()
    future_mask = feat_future_mutated["exit_maturity_date"].notna() & (feat_future_mutated["exit_maturity_date"] > cutoff)
    feat_future_mutated.loc[future_mask, "y_t"] = 99.0

    small_grid = {
        "max_depth": (2,),
        "min_samples_leaf": (20,),
        "l2_regularization": (1.0, 10.0),
        "learning_rate": (0.05,),
    }
    m1 = GammaBoostedTreeModel(param_grid=small_grid, iter_grid=(20, 40), n_splits=2)
    m1.fit(feat_with_zeros, current_freeze_date=cutoff)
    m2 = GammaBoostedTreeModel(param_grid=small_grid, iter_grid=(20, 40), n_splits=2)
    m2.fit(feat_future_mutated, current_freeze_date=cutoff)

    assert isinstance(m1.estimator_, HistGradientBoostingRegressor)
    assert m1.estimator_.loss == "gamma"
    assert m1.estimator_.early_stopping is False
    assert m1.estimator_.random_state == 42
    assert m1.estimator_.n_features_in_ == len(FEATURE_COLUMNS) == 41
    assert m1.y_zero_clamp_count_ == 3
    assert m1.y_exact_zero_count_ == 3
    assert m1.label_cutoff_ <= cutoff
    assert len(m1.last_folds_) == 2
    assert all(f.min_boundary_gap_sessions >= 5 for f in m1.last_folds_)

    # Future label mutation must leave predictions bit-for-bit identical.
    p1 = m1.predict(feat_df.loc[[cutoff]])
    p2 = m2.predict(feat_df.loc[[cutoff]])
    assert np.array_equal(p1, p2)
    assert float(p1[0]) > 0.0 and math.isfinite(float(p1[0]))

    # Feature extractor excludes all label/meta columns strictly.
    X_clean = extract_model_features(feat_df)
    assert list(X_clean.columns) == list(FEATURE_COLUMNS)
    assert set(X_clean.columns).isdisjoint({"entry_moc_date", "exit_maturity_date", "y_t", "label_is_mature"})

    # Negative y_t hard-fails in Gamma training too.
    bad_df = feat_df.copy()
    bad_df.loc[mature_dates[0], "y_t"] = -1e-8
    with pytest.raises(ValueError, match="negative y_t"):
        GammaBoostedTreeModel(param_grid=small_grid, iter_grid=(20,)).fit(bad_df, current_freeze_date=cutoff)


# ------------------------------------------- 3. Same-phase 104-score conformal assertion

def test_same_phase_104_score_conformal_milestones_and_cross_phase_isolation():
    """Verify exact #104 / #105 (inactive, 103 mature) / #106 (first active, 104 mature, rank 95)
    and prove phase k=1 scores NEVER enter phase k=0 calibration (strictly in-memory).
    """
    cfg = load_conformal_config()
    assert cfg.window_size == 104
    assert cfg.order_statistic_rank == 95
    assert cfg.same_phase_only is True

    # Build in-memory 120-trade schedules for k=0 and k=1 using exact locked XNYS cadence.
    sched_full = generate_phase_schedules(phases=[0, 1])
    s0 = sched_full.loc[sched_full["phase_k"] == 0].head(120).reset_index(drop=True)
    s1 = sched_full.loc[sched_full["phase_k"] == 1].head(120).reset_index(drop=True)

    # Confirm milestones #104, #105, #106 dates on k=0.
    assert s0.loc[103, "freeze_date"] == "2020-01-21" and s0.loc[103, "exit_maturity_date"] == "2020-01-29"
    assert s0.loc[104, "freeze_date"] == "2020-01-28" and s0.loc[104, "exit_maturity_date"] == "2020-02-05"
    assert s0.loc[105, "freeze_date"] == "2020-02-04" and s0.loc[105, "exit_maturity_date"] == "2020-02-12"

    # Assign deterministic distinct nonconformity scores s_i = y_i / h_i for k=0.
    rng = np.random.default_rng(12345)
    h0 = np.full(len(s0), 0.0002, dtype=float)
    scores_k0 = 0.5 + rng.uniform(0.0, 2.5, size=len(s0))
    y0 = h0 * scores_k0
    a0 = [compute_point_allocation(float(h), vol_target=0.08)[0] for h in h0]

    df_k0 = pd.DataFrame(
        {
            "freeze_date": s0["freeze_date"],
            "entry_moc_date": s0["entry_moc_date"],
            "exit_maturity_date": s0["exit_maturity_date"],
            "h_t": h0,
            "a_t": a0,
            "y_t": y0,
            "model_name": "QLIKE_Tuned_EWMA",
            "phase_k": 0,
            "vol_target": 0.08,
        }
    )

    # Run k=0 alone.
    res_k0_only = apply_conformal_defensive_policy(df_k0)

    # Trade #104 (idx 103): 102 mature scores -> inactive.
    assert res_k0_only.loc[103, "n_mature_same_phase"] == 102
    assert bool(res_k0_only.loc[103, "conformal_active"]) is False

    # Trade #105 (idx 104): trade #104 exits 2020-01-29 > 2020-01-28 -> ONLY 103 mature -> INACTIVE!
    assert res_k0_only.loc[104, "n_mature_same_phase"] == 103
    assert bool(res_k0_only.loc[104, "conformal_active"]) is False
    assert math.isnan(float(res_k0_only.loc[104, "multiplier_s95"]))
    assert res_k0_only.loc[104, "a_t_defensive"] == pytest.approx(res_k0_only.loc[104, "a_t"], rel=0.0, abs=1e-15)

    # Trade #106 (idx 105): trades #1..#104 mature -> 104 mature scores -> FIRST ACTIVE DEFENSIVE TRADE!
    assert res_k0_only.loc[105, "n_mature_same_phase"] == 104
    assert bool(res_k0_only.loc[105, "conformal_active"]) is True
    expected_s95_t106 = float(np.sort(scores_k0[:104])[94])  # 95th smallest -> 0-based index 94
    assert res_k0_only.loc[105, "multiplier_s95"] == pytest.approx(expected_s95_t106, rel=1e-15)
    expected_h_upper = float(h0[105]) * expected_s95_t106
    expected_a_def, _ = compute_point_allocation(expected_h_upper, vol_target=0.08)
    assert res_k0_only.loc[105, "h_t_upper"] == pytest.approx(expected_h_upper, rel=1e-15)
    assert res_k0_only.loc[105, "a_t_defensive"] == pytest.approx(expected_a_def, rel=1e-15)

    # Trade #107 (idx 106): rolling latest 104 mature scores are trades #2..#105 (scores_k0[1:105]).
    assert res_k0_only.loc[106, "n_mature_same_phase"] == 105
    assert res_k0_only.loc[106, "calibration_window_used"] == 104
    expected_s95_t107 = float(np.sort(scores_k0[1:105])[94])
    assert res_k0_only.loc[106, "multiplier_s95"] == pytest.approx(expected_s95_t107, rel=1e-15)

    # Inject 120 extreme mature scores from phase k=1 AND another model on phase k=0.
    df_k1 = pd.DataFrame(
        {
            "freeze_date": s1["freeze_date"],
            "entry_moc_date": s1["entry_moc_date"],
            "exit_maturity_date": s1["exit_maturity_date"],
            "h_t": h0,
            "a_t": a0,
            "y_t": h0 * 999.0,  # extreme scores that would massively shift multiplier if leaked
            "model_name": "QLIKE_Tuned_EWMA",
            "phase_k": 1,
            "vol_target": 0.08,
        }
    )
    df_other_model = df_k0.copy()
    df_other_model["model_name"] = "Gamma_Boosted_Tree"
    df_other_model["y_t"] = h0 * 500.0

    combined = pd.concat([df_k1, df_other_model, df_k0], ignore_index=True)
    res_combined = apply_conformal_defensive_policy(combined)
    res_k0_from_combined = (
        res_combined.loc[
            (res_combined["model_name"] == "QLIKE_Tuned_EWMA") & (res_combined["phase_k"] == 0)
        ]
        .reset_index(drop=True)
    )
    # Phase k=0 output MUST be bit-for-bit identical despite phase k=1 and other-model scores!
    pd.testing.assert_frame_equal(res_k0_only, res_k0_from_combined, check_exact=True)

    # Diagnostics summary check.
    diag = summarize_conformal_diagnostics(res_k0_only)
    assert diag["n_total_trades"] == 120
    assert diag["n_active_trades"] == 15  # trades #106..#120
    assert 0.0 <= diag["exceedance_rate"] <= 1.0
    assert diag["max_consecutive_exceedances"] >= 0
    assert diag["mean_bound_width_s95"] > 0.0
    assert diag["ex_ante_high_risk_n"] > 0

    # Delayed ACI sensitivity respects the 1-session feedback delay.
    aci = run_delayed_aci_sensitivity(df_k0, gamma=0.02)
    assert bool(aci.loc[104, "conformal_active"]) is False
    assert bool(aci.loc[105, "conformal_active"]) is True
    assert aci.loc[105, "n_feedback_applied"] == 0
    assert aci.loc[105, "alpha_t"] == pytest.approx(0.10, abs=1e-15)
    # At trade #107 (2020-02-11), trade #106 (exit 2020-02-12) is STILL not mature -> 0 feedback applied!
    assert aci.loc[106, "n_feedback_applied"] == 0
    assert aci.loc[106, "alpha_t"] == pytest.approx(0.10, abs=1e-15)
    # At trade #108 (2020-02-18), trade #106 (exit 2020-02-12) IS mature -> 1 feedback applied!
    assert aci.loc[107, "n_feedback_applied"] == 1
    assert aci.loc[107, "alpha_t"] != pytest.approx(0.10, abs=1e-15)

    # Overlapping holding windows in same phase_k must hard-fail.
    overlap_df = pd.concat([df_k0.iloc[:2], df_k1.iloc[:1].assign(phase_k=0)], ignore_index=True)
    with pytest.raises(ValueError, match="Overlapping holding windows"):
        apply_conformal_defensive_policy(overlap_df)

    assert compute_conformal_quantile_multiplier([1.0] * 103) is None


# ------------------------------------------- 4. EWMA annual refit, QLIKE & HAR-RV

def test_qlike_zero_label_and_negative_hard_fail_and_sizing():
    # Negative y hard-fails.
    with pytest.raises(ValueError, match="negative y_true"):
        compute_qlike([1e-4, -1e-12], [1e-4, 1e-4])

    # Exact y == 0 is preserved raw in evaluation QLIKE: log(h) + 0 / h = log(h).
    h_val = 2.5e-4
    q_zero = compute_qlike([0.0], [h_val])
    assert q_zero == pytest.approx(math.log(h_val), rel=1e-15)

    # h < eps is floored at eps = 1e-10 and counted by audit helper.
    audit = audit_qlike_inputs([0.0, 1e-4, -1e-6], [1e-12, 2e-4, 2e-4])
    assert audit == {"n": 3, "h_below_eps_count": 1, "y_zero_count": 1, "y_negative_count": 1}
    assert compute_qlike([0.0], [1e-12]) == pytest.approx(math.log(1e-10), rel=1e-15)

    # Point sizing formula & cap_flag at 8% and 10% vol targets.
    h_small = 1e-6  # ann_vol = sqrt(50.4 * 1e-6) ~ 0.0071 -> uncapped > 1 -> capped at 1.0
    a_cap, flag_cap = compute_point_allocation(h_small, vol_target=0.08)
    assert a_cap == 1.0 and flag_cap is True

    h_large = 0.001  # ann_vol = sqrt(50.4 * 0.001) ~ 0.2245 -> a_t = 0.08 / 0.2245
    a_8, flag_8 = compute_point_allocation(h_large, vol_target=0.08)
    a_10, flag_10 = compute_point_allocation(h_large, vol_target=0.10)
    assert flag_8 is False and flag_10 is False
    assert a_8 == pytest.approx(0.08 / math.sqrt((252.0 / 5.0) * h_large), rel=1e-15)
    assert a_10 == pytest.approx(0.10 / math.sqrt((252.0 / 5.0) * h_large), rel=1e-15)


def test_ewma_annual_refit_fallback_tie_break_and_zero_year_peeking():
    # Build in-memory multi-year XNYS series (2015..2019) to test fallback (<104), tie-break (0.94), and zero peeking.
    dates = [d.isoformat() for d in xnys_sessions("2015-01-02", "2019-12-31")]
    n = len(dates)
    hold = 5

    # Case A: Constant squared returns -> ALL lambdas produce identical h_t and identical QLIKE -> tie breaks to 0.94!
    r2_const = np.full(n, 4e-5, dtype=float)
    y_const = np.full(n, 5.0 * 4e-5, dtype=float)
    entry_dates = [dates[i + 1] if i + 1 + hold < n else None for i in range(n)]
    exit_dates = [dates[i + 1 + hold] if i + 1 + hold < n else None for i in range(n)]
    mature_flags = [d is not None for d in exit_dates]
    y_col = [y_const[i] if mature_flags[i] else math.nan for i in range(n)]

    df_const = pd.DataFrame(
        {
            "sleeve_rv_1d": r2_const,
            "entry_moc_date": entry_dates,
            "exit_maturity_date": exit_dates,
            "y_t": y_col,
            "label_is_mature": mature_flags,
        },
        index=pd.Index(dates, name="session_date"),
    )
    tuned = QLIKETunedEWMAModel()
    # Year 2015 has 0 mature labels before 2015-01-02 -> fallback to 0.94.
    r2015 = tuned.select_lambda_for_year(df_const, 2015)
    assert r2015["n_mature_labels"] == 0
    assert r2015["fallback_used"] is True
    assert r2015["selected_lambda"] == 0.94

    # Fewer than 104 mature labels (slice to first 80 sessions of 2015 + 2016 start) -> fallback to 0.94.
    df_short = pd.concat([df_const.iloc[:80], df_const.loc["2016-01-04":].iloc[:10]])
    r2016_short = tuned.select_lambda_for_year(df_short, 2016)
    assert r2016_short["n_mature_labels"] == 80 < 104
    assert r2016_short["fallback_used"] is True
    assert r2016_short["selected_lambda"] == 0.94

    # Year 2016 on full constant series has >104 mature labels and exact tie across all 5 lambdas -> selects 0.94!
    r2016_tie = tuned.select_lambda_for_year(df_const, 2016)
    assert r2016_tie["n_mature_labels"] >= 104
    assert r2016_tie["fallback_used"] is False
    assert r2016_tie["tie_break_used"] is True
    assert r2016_tie["selected_lambda"] == 0.94

    # Case B: Zero peeking at year Y labels (mutate all 2018+ rows and verify 2018 selection is unchanged).
    rng = np.random.default_rng(7)
    r2_var = np.exp(-10.0 + 0.8 * np.sin(np.arange(n) / 40.0) + rng.normal(0.0, 0.3, size=n))
    y_var = [
        float(np.sum(r2_var[i + 2 : i + 2 + hold])) if i + 1 + hold < n else math.nan
        for i in range(n)
    ]
    df_var = df_const.copy()
    df_var["sleeve_rv_1d"] = r2_var
    df_var["y_t"] = y_var

    r2018_clean = tuned.select_lambda_for_year(df_var, 2018)
    assert r2018_clean["label_cutoff"] <= "2017-12-29"
    assert r2018_clean["train_cutoff"] <= "2017-12-29"

    df_var_mut = df_var.copy()
    df_var_mut.loc[df_var_mut.index >= "2018-01-01", "y_t"] = 10.0
    df_var_mut.loc[df_var_mut.index >= "2018-01-01", "sleeve_rv_1d"] = 5.0
    r2018_mut = tuned.select_lambda_for_year(df_var_mut, 2018)
    assert r2018_clean == r2018_mut

    # Check daily EWMA recursion algebra directly.
    v = compute_ewma_daily_variance([1e-4, 2e-4, 3e-4], 0.94)
    assert v[0] == pytest.approx(1e-4, rel=1e-15)
    assert v[1] == pytest.approx(0.94 * 1e-4 + 0.06 * 2e-4, rel=1e-15)
    assert v[2] == pytest.approx(0.94 * v[1] + 0.06 * 3e-4, rel=1e-15)


# ------------------------------------------- 5. Warm-up end-to-end smoke & attribution

def test_warmup_four_models_end_to_end_and_bit_for_bit_determinism(tmp_path):
    feat_df = dev_read_parquet(DEFAULT_WARMUP_FEATURES_PATH)
    assert feat_df.index.max() <= "2017-12-29"

    # Non-overlapping warm-up schedule spanning 2016 and 2017 (strictly <= 2017-12-29).
    sched = _build_warmup_schedule_from_features(feat_df, start_idx=260, n_trades=12)
    assert sched["exit_maturity_date"].max() <= "2017-12-29"

    compact_grid = {
        "max_depth": (2, 3),
        "min_samples_leaf": (20,),
        "l2_regularization": (1.0, 10.0),
        "learning_rate": (0.05,),
    }
    run1 = run_walk_forward_models(
        feat_df,
        sched,
        models=ALL_MODEL_NAMES,
        gamma_param_grid=compact_grid,
        gamma_iter_grid=(20, 50),
    )
    run2 = run_walk_forward_models(
        feat_df,
        sched,
        models=ALL_MODEL_NAMES,
        gamma_param_grid=compact_grid,
        gamma_iter_grid=(20, 50),
    )

    cfg = load_modeling_config()
    for name in ALL_MODEL_NAMES:
        df1 = run1["forecasts_by_model"][name]
        df2 = run2["forecasts_by_model"][name]
        assert len(df1) == len(sched)
        assert (df1["h_t"] > 0.0).all() and np.all(np.isfinite(df1["h_t"]))
        assert ((df1["a_t"] >= 0.0) & (df1["a_t"] <= cfg.leverage_cap)).all()
        assert (df1["train_cutoff"] <= df1["freeze_date"]).all()
        assert (df1["label_cutoff"] <= df1["freeze_date"]).all()
        # Bit-for-bit determinism across two identical runs.
        pd.testing.assert_frame_equal(df1, df2, check_exact=True)

        # Persisted Parquet roundtrip validation inside tmp_path.
        pq_path = tmp_path / f"{name}_warmup.parquet"
        write_issued_forecasts_parquet(df1, pq_path, leverage_cap=cfg.leverage_cap)
        reloaded = read_issued_forecasts_parquet(pq_path, leverage_cap=cfg.leverage_cap)
        pd.testing.assert_frame_equal(df1, reloaded, check_exact=True)

    # Annual EWMA audit table covers evaluated warm-up years with valid mature label counts.
    audit = run1["ewma_annual_audit"]
    assert not audit.empty
    assert set(["year", "selected_lambda", "n_mature_labels", "fallback_used", "tie_break_used"]).issubset(audit.columns)
    assert audit["selected_lambda"].isin(list(cfg.lambda_grid)).all()

    # HAR-RV direct fit confirms non-negative coefficients.
    har = DirectHARRVModel().fit(feat_df, current_freeze_date="2017-09-29")
    assert har.coef_ is not None and np.all(har.coef_ >= 0.0)
    # Fixed EWMA matches secondary reference directly.
    fixed_s = FixedEWMAModel().forecast_series(feat_df)
    assert np.allclose(
        run1["forecasts_by_model"]["Fixed_EWMA_094"]["h_t"].to_numpy(dtype=float),
        fixed_s.loc[sched["freeze_date"].tolist()].to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-15,
    )


def test_warmup_correlation_attribution_fixed_marginals_disclosure_and_causality():
    inputs = load_warmup_inputs()
    res1 = run_correlation_attribution(inputs["SPY"], inputs["TLT"])
    res2 = run_correlation_attribution(inputs["SPY"], inputs["TLT"])

    per1 = res1["per_origin"]
    summ = res1["summary"]
    assert not per1.empty
    assert per1["freeze_date"].max() <= "2017-12-29"
    assert per1["exit_maturity_date"].max() <= "2017-12-29"
    assert summ["metadata"]["starting_weight_approximation_disclosure"] == STARTING_WEIGHT_APPROXIMATION_DISCLOSURE
    assert summ["metadata"]["weights"] == {"SPY": 0.6, "TLT": 0.4}

    # Verify exact w^T Sigma_t w algebra holding marginal variances strictly identical across rho variants.
    h_check_const, _ = compute_covariance_sleeve_variance(per1["v_spy"], per1["v_tlt"], per1["corr_const"])
    h_check_21, _ = compute_covariance_sleeve_variance(per1["v_spy"], per1["v_tlt"], per1["corr_21d"])
    h_check_63, _ = compute_covariance_sleeve_variance(per1["v_spy"], per1["v_tlt"], per1["corr_63d"])
    assert np.allclose(per1["h_cov_const_corr"], h_check_const, rtol=1e-14, atol=0.0)
    assert np.allclose(per1["h_cov_corr_21d"], h_check_21, rtol=1e-14, atol=0.0)
    assert np.allclose(per1["h_cov_corr_63d"], h_check_63, rtol=1e-14, atol=0.0)

    # Exact additive paired QLIKE decomposition identity.
    d = summ["paired_qlike_decomposition"]
    assert d["direct_minus_const"] == pytest.approx(d["corr21_minus_const"] + d["direct_minus_corr21"], rel=1e-12, abs=1e-12)
    assert d["direct_minus_const"] == pytest.approx(d["corr63_minus_const"] + d["direct_minus_corr63"], rel=1e-12, abs=1e-12)

    # Bit-for-bit determinism.
    pd.testing.assert_frame_equal(per1, res2["per_origin"], check_exact=True)

    # Strict causality: perturbing SPY/TLT strictly after mid-2017 leaves earlier forecasts identical.
    cut = "2017-06-30"
    spy_p = inputs["SPY"].copy()
    tlt_p = inputs["TLT"].copy()
    mask = spy_p.index > pd.Timestamp(cut)
    for col in ("Open", "High", "Low", "Close"):
        spy_p.loc[mask, col] *= 1.4
        tlt_p.loc[mask, col] *= 0.8
    spy_p.loc[mask, "Dividends"] = 0.0
    tlt_p.loc[mask, "Dividends"] = 0.0
    spy_p = spy_p.drop(columns=["Adj Close"])
    tlt_p = tlt_p.drop(columns=["Adj Close"])
    res_p = run_correlation_attribution(spy_p, tlt_p)
    # Compare forecasts on freeze_dates <= cut (not y_t, which looks 6 sessions forward; compare forecasts h_cov* and h_direct!).
    early_cols = ["freeze_date", "v_spy", "v_tlt", "corr_const", "corr_21d", "corr_63d", "h_cov_const_corr", "h_cov_corr_21d", "h_cov_corr_63d", "h_direct"]
    p1_early = per1.loc[per1["freeze_date"] <= cut, early_cols].reset_index(drop=True)
    pp_early = res_p["per_origin"].loc[res_p["per_origin"]["freeze_date"] <= cut, early_cols].reset_index(drop=True)
    pd.testing.assert_frame_equal(p1_early, pp_early, check_exact=True)
