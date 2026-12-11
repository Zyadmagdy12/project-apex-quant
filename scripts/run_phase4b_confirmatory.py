"""Locked local Phase 4B confirmatory runner (zero LLM tokens).

Fail-closed isolation guard:
  - Reading real ``vault_heldout/`` requires BOTH ``APEX_ENV == "confirmatory"``
    AND the explicit CLI flag ``--confirm-phase4b-confirmatory-run``.
  - Attempting to read ``vault_heldout/`` in ``dev`` mode or without the flag
    raises :class:`apex_quant.isolation.VaultIsolationError` immediately and exits non-zero.
  - Synthetic dry-run mode (``--synthetic-input-dir <tmp_dir> --output-dir <tmp_out>``)
    runs the identical pipeline end-to-end on synthetic fixtures in ``APEX_ENV="dev"``
    without ever touching ``vault_heldout/``.
  - Strictly keeps raw ``NVDA`` untouched and emits zero real NVDA metrics or plots.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from apex_quant.accounting import (  # noqa: E402
    build_drifting_sleeve_series,
    simulate_phase_portfolio,
)
from apex_quant.alfred_vintages import join_alfred_pit  # noqa: E402
from apex_quant.attribution import run_correlation_attribution  # noqa: E402
from apex_quant.calendar_utils import generate_phase_schedules  # noqa: E402
from apex_quant.conformal import (  # noqa: E402
    apply_conformal_defensive_policy,
    summarize_conformal_diagnostics,
)
from apex_quant.evaluator import (  # noqa: E402
    build_reporting_waterfall,
    compute_economics_and_turnover,
    compute_per_trade_realized_vol,
    compute_tracking_rmse_and_cap_audit,
    evaluate_promotion_gates,
    load_evaluator_config,
    reshape_daily_ledger_by_period,
    run_paired_block_bootstrap,
    summarize_five_phase_sensitivity,
    verify_gate_verdict,
)
from apex_quant.features import FEATURE_COLUMNS, build_feature_matrix  # noqa: E402
from apex_quant.isolation import (  # noqa: E402
    HELDOUT_ENV_VAR,
    VaultIsolationError,
    assert_dev_path_allowed,
    dev_read_parquet,
    load_isolation_policy,
)
from apex_quant.manifest import sha256_file, validate_data_manifest  # noqa: E402
from apex_quant.models import (  # noqa: E402
    ALL_MODEL_NAMES,
    DEFAULT_GAMMA_ITER_GRID,
    DEFAULT_GAMMA_PARAM_GRID,
    DEFAULT_RANDOM_STATE,
    DirectHARRVModel,
    FixedEWMAModel,
    GammaBoostedTreeModel,
    QLIKETunedEWMAModel,
    compute_point_allocation,
    compute_qlike,
    extract_model_features,
    load_modeling_config,
)
from apex_quant.protocol_loader import REPO_ROOT, ProtocolLock, load_protocol_lock  # noqa: E402
from apex_quant.schemas import (  # noqa: E402
    IssuedForecastRecord,
    compute_feature_row_hash,
    compute_model_config_hash,
    issued_forecasts_to_dataframe,
    validate_issued_forecast_record,
    write_issued_forecasts_parquet,
)

CONFIRMATORY_ENV_VALUE = "confirmatory"
RECEIPT_SCHEMA_VERSION = "1.0.0"
_REQUIRED_VAULT_REL_PATHS: dict[str, str] = {
    "SPY": "vault_heldout/raw/SPY.parquet",
    "TLT": "vault_heldout/raw/TLT.parquet",
    "VIX": "vault_heldout/raw/VIX.parquet",
    "DTB3": "vault_heldout/vintages/DTB3_vintages.parquet",
    "T10Y2Y": "vault_heldout/vintages/T10Y2Y_vintages.parquet",
}
_SYNTHETIC_FAST_GAMMA_GRID: dict[str, tuple[Any, ...]] = {
    "max_depth": (2,),
    "min_samples_leaf": (20,),
    "l2_regularization": (1.0,),
    "learning_rate": (0.05,),
}
_SYNTHETIC_FAST_GAMMA_ITERS: tuple[int, ...] = (5,)


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _git_metadata(repo_root: Path) -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=str(repo_root),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return sha, bool(status)
    except Exception:
        return "0" * 40, True


def _write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return path


def _assert_not_inside_vault(candidate: Path, label: str, vault_dir: Path, vault_name: str) -> None:
    resolved = candidate.resolve(strict=False)
    cand_norm = Path(os.path.normcase(str(resolved)))
    vault_norm = Path(os.path.normcase(str(vault_dir)))
    if cand_norm == vault_norm or vault_norm in cand_norm.parents:
        raise VaultIsolationError(f"{label} must not be inside {vault_name}/: {resolved}")


def enforce_phase4b_isolation_guard(
    *,
    synthetic_input_dir: Path | None,
    output_dir: Path | None,
    confirm_phase4b_confirmatory_run: bool,
    synthetic_fast_gamma: bool = False,
    env: Mapping[str, str] | None = None,
    repo_root: Path = REPO_ROOT,
) -> str:
    """Fail-closed guard returning ``'synthetic_dry_run'`` or ``'confirmatory'``.

    Raises :class:`VaultIsolationError` if:
      - ``synthetic_input_dir`` or ``output_dir`` resolves inside ``vault_heldout/`` in ANY mode.
      - Real confirmatory run is attempted without BOTH ``APEX_ENV == 'confirmatory'``
        AND ``--confirm-phase4b-confirmatory-run``.
      - Any synthetic-only override flag is passed in real confirmatory mode.
    """
    env_map = os.environ if env is None else env
    effective_env = str(env_map.get(HELDOUT_ENV_VAR, "dev"))
    policy = load_isolation_policy(repo_root / "protocol.lock.json")

    vault_dirs = [(Path(repo_root) / policy.heldout_vault_dir).resolve(strict=False)]
    default_vault = (REPO_ROOT / policy.heldout_vault_dir).resolve(strict=False)
    if os.path.normcase(str(default_vault)) != os.path.normcase(str(vault_dirs[0])):
        vault_dirs.append(default_vault)

    for label, cand in (("synthetic_input_dir", synthetic_input_dir), ("output_dir", output_dir)):
        if cand is not None:
            for vdir in vault_dirs:
                _assert_not_inside_vault(cand, label, vdir, policy.heldout_vault_dir)

    if synthetic_input_dir is not None:
        if output_dir is None:
            raise ValueError("--output-dir is required when using --synthetic-input-dir")
        # Never allow synthetic dry-run to read from or write to vault_heldout/.
        assert_dev_path_allowed(synthetic_input_dir, env="dev", repo_root=repo_root)
        assert_dev_path_allowed(output_dir, env="dev", repo_root=repo_root)
        if not synthetic_input_dir.is_dir():
            raise FileNotFoundError(f"Synthetic input directory does not exist: {synthetic_input_dir}")
        return "synthetic_dry_run"

    # Real vault_heldout/ confirmatory path: fail closed unless BOTH guards hold.
    if synthetic_fast_gamma:
        raise VaultIsolationError("--synthetic-fast-gamma is strictly forbidden in real confirmatory mode")
    if effective_env != CONFIRMATORY_ENV_VALUE or not confirm_phase4b_confirmatory_run:
        raise VaultIsolationError(
            f"Refusing to access {policy.heldout_vault_dir}/: requires BOTH "
            f"{HELDOUT_ENV_VAR}=={CONFIRMATORY_ENV_VALUE!r} (got {effective_env!r}) "
            f"AND --confirm-phase4b-confirmatory-run (got {confirm_phase4b_confirmatory_run!r})."
        )
    return "confirmatory"


def _load_confirmatory_vault_inputs(
    repo_root: Path,
    lock: ProtocolLock,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load and verify the 5 non-NVDA vault inputs strictly against ``data_manifest.json``."""
    manifest_path = repo_root / "data" / "data_manifest.json"
    manifest_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    validate_data_manifest(manifest_obj)
    manifest_by_path = {entry["path"]: entry for entry in manifest_obj["files"]}

    raw_frames: dict[str, pd.DataFrame] = {}
    for key, rel_path in _REQUIRED_VAULT_REL_PATHS.items():
        if "nvda" in rel_path.lower():  # pragma: no cover - hard defensive guard
            raise VaultIsolationError("NVDA access is strictly forbidden during Phase 4B")
        if rel_path not in manifest_by_path:
            raise ValueError(f"Required vault file {rel_path!r} missing from data_manifest.json")
        full_path = repo_root / rel_path
        if not full_path.is_file():
            raise FileNotFoundError(f"Vault input missing: {full_path}")
        actual_sha = sha256_file(full_path)
        expected_sha = manifest_by_path[rel_path]["sha256"]
        if actual_sha != expected_sha:
            raise ValueError(f"Vault SHA-256 mismatch for {rel_path}: {actual_sha} != {expected_sha}")
        raw_frames[key] = pd.read_parquet(full_path)

    spy_df = raw_frames["SPY"]
    tlt_df = raw_frames["TLT"]
    vix_df = raw_frames["VIX"]

    sessions = [pd.Timestamp(x).strftime("%Y-%m-%d") for x in spy_df.index]
    dtb3_pit = join_alfred_pit(raw_frames["DTB3"], sessions, lock=lock)
    t10y2y_pit = join_alfred_pit(raw_frames["T10Y2Y"], sessions, lock=lock)
    schedule_df = generate_phase_schedules(lock=lock)
    return (
        {"SPY": spy_df, "TLT": tlt_df, "VIX": vix_df, "DTB3": dtb3_pit, "T10Y2Y": t10y2y_pit},
        schedule_df,
    )


def _load_synthetic_inputs(
    synthetic_dir: Path,
    lock: ProtocolLock,
    repo_root: Path,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """Load synthetic dry-run inputs strictly via ``dev_read_parquet`` (zero vault access)."""
    # Guard against any accidental NVDA input inside synthetic fixture dir.
    for p in synthetic_dir.iterdir():
        if "nvda" in p.name.lower():
            raise VaultIsolationError(f"NVDA file forbidden in Phase 4B input directory: {p.name}")

    spy_df = dev_read_parquet(synthetic_dir / "SPY.parquet", env="dev", repo_root=repo_root)
    tlt_df = dev_read_parquet(synthetic_dir / "TLT.parquet", env="dev", repo_root=repo_root)
    vix_df = dev_read_parquet(synthetic_dir / "VIX.parquet", env="dev", repo_root=repo_root)

    def _read_macro(series_name: str) -> pd.DataFrame:
        vint_p = synthetic_dir / f"{series_name}_vintages.parquet"
        flat_p = synthetic_dir / f"{series_name}.parquet"
        if vint_p.is_file():
            vdf = dev_read_parquet(vint_p, env="dev", repo_root=repo_root)
            sessions = (
                [pd.Timestamp(x).strftime("%Y-%m-%d") for x in spy_df["session_date"]]
                if "session_date" in spy_df.columns
                else [pd.Timestamp(x).strftime("%Y-%m-%d") for x in spy_df.index]
            )
            return join_alfred_pit(vdf, sessions, lock=lock)
        if flat_p.is_file():
            df = dev_read_parquet(flat_p, env="dev", repo_root=repo_root)
            if "vintage_date" in df.columns and "session_date" not in df.columns:
                sessions = (
                    [pd.Timestamp(x).strftime("%Y-%m-%d") for x in spy_df["session_date"]]
                    if "session_date" in spy_df.columns
                    else [pd.Timestamp(x).strftime("%Y-%m-%d") for x in spy_df.index]
                )
                return join_alfred_pit(df, sessions, lock=lock)
            return df
        raise FileNotFoundError(f"Missing synthetic macro file {flat_p.name} (or {vint_p.name}) in {synthetic_dir}")

    dtb3_df = _read_macro("DTB3")
    t10y2y_df = _read_macro("T10Y2Y")

    sched_path = synthetic_dir / "schedules.parquet"
    if sched_path.is_file():
        schedule_df = dev_read_parquet(sched_path, env="dev", repo_root=repo_root)
    else:
        schedule_df = generate_phase_schedules(lock=lock)

    return (
        {"SPY": spy_df, "TLT": tlt_df, "VIX": vix_df, "DTB3": dtb3_df, "T10Y2Y": t10y2y_df},
        schedule_df,
    )


def _run_timed_walk_forward_models(
    feature_df: pd.DataFrame,
    schedule_df: pd.DataFrame,
    *,
    vol_targets: Sequence[float],
    gamma_param_grid: Mapping[str, Sequence[Any]] | None = None,
    gamma_iter_grid: Sequence[int] = DEFAULT_GAMMA_ITER_GRID,
    lock: ProtocolLock | None = None,
) -> dict[str, Any]:
    """Run all 4 Phase 3 models once per unique freeze_date with per-model & per-year timings."""
    mcfg = load_modeling_config(lock)
    norm = feature_df.copy()
    if "session_date" in norm.columns:
        norm = norm.set_index("session_date")
    norm.index = pd.Index([pd.Timestamp(str(x)).strftime("%Y-%m-%d") for x in norm.index], name="session_date")
    norm = norm.sort_index()
    X_all = extract_model_features(norm)
    first_session = str(norm.index[0])
    session_cal = norm.index.tolist()

    sched = schedule_df.copy().sort_values(["phase_k", "freeze_date"]).reset_index(drop=True)
    unique_fds = sorted(sched["freeze_date"].astype(str).unique())
    fds_by_year: dict[int, list[str]] = {}
    for fd in unique_fds:
        fds_by_year.setdefault(int(fd[:4]), []).append(fd)

    feat_hashes = {
        fd: compute_feature_row_hash(X_all.loc[fd].to_numpy(dtype=float), FEATURE_COLUMNS) for fd in unique_fds
    }

    has_label = norm["y_t"].notna() & norm["exit_maturity_date"].notna()
    if "label_is_mature" in norm.columns:
        has_label = has_label & norm["label_is_mature"].astype(bool)
    mature_all = norm.loc[has_label, ["exit_maturity_date"]].copy()
    mature_all["exit_maturity_date"] = mature_all["exit_maturity_date"].astype(str)

    def _latest_mature_exit(fd: str) -> str:
        elig = mature_all.loc[(mature_all.index <= fd) & (mature_all["exit_maturity_date"] <= fd)]
        return str(elig["exit_maturity_date"].max()) if not elig.empty else first_session

    # Map: model_name -> fd -> (h_t, train_cutoff, label_cutoff, cfg_hash, y_zero_clamp_count)
    preds_by_model: dict[str, dict[str, tuple[float, str, str, str, int]]] = {}
    by_model_sec: dict[str, float] = {}
    by_model_year_sec: dict[str, dict[str, float]] = {}
    by_year_sec: dict[str, float] = {str(y): 0.0 for y in sorted(fds_by_year)}
    diagnostics: dict[str, Any] = {}
    ewma_audit_df: pd.DataFrame | None = None

    # 1. Fixed_EWMA_094
    t0 = time.perf_counter()
    fixed_model = FixedEWMAModel(lock=lock)
    fixed_series = fixed_model.forecast_series(norm)
    m_year: dict[str, float] = {}
    fixed_preds: dict[str, tuple[float, str, str, str, int]] = {}
    for yr, fds in sorted(fds_by_year.items()):
        ty = time.perf_counter()
        for fd in fds:
            fixed_preds[fd] = (float(fixed_series.loc[fd]), fd, _latest_mature_exit(fd), fixed_model.config_hash, 0)
        elapsed_y = time.perf_counter() - ty
        m_year[str(yr)] = round(elapsed_y, 6)
        by_year_sec[str(yr)] += elapsed_y
    by_model_sec[fixed_model.model_name] = round(time.perf_counter() - t0, 6)
    by_model_year_sec[fixed_model.model_name] = m_year
    preds_by_model[fixed_model.model_name] = fixed_preds
    diagnostics[fixed_model.model_name] = {"lambda": fixed_model.lam}

    # 2. QLIKE_Tuned_EWMA
    t0 = time.perf_counter()
    tuned_model = QLIKETunedEWMAModel(lock=lock)
    tuned_series, ewma_audit_df = tuned_model.forecast_with_audit(norm, target_freeze_dates=unique_fds)
    audit_by_year = {int(r["year"]): r for r in ewma_audit_df.to_dict(orient="records")}
    m_year = {}
    tuned_preds: dict[str, tuple[float, str, str, str, int]] = {}
    for yr, fds in sorted(fds_by_year.items()):
        ty = time.perf_counter()
        a_row = audit_by_year[yr]
        cfg_hash = compute_model_config_hash(
            {
                "model_name": tuned_model.model_name,
                "year": yr,
                "selected_lambda": a_row["selected_lambda"],
                "lambda_grid": list(mcfg.lambda_grid),
                "min_mature_labels": mcfg.min_mature_labels,
            }
        )
        l_cut = str(a_row["label_cutoff"]) if a_row["label_cutoff"] is not None else first_session
        for fd in fds:
            tuned_preds[fd] = (float(tuned_series.loc[fd]), fd, l_cut, cfg_hash, 0)
        elapsed_y = time.perf_counter() - ty
        m_year[str(yr)] = round(elapsed_y, 6)
        by_year_sec[str(yr)] += elapsed_y
    by_model_sec[tuned_model.model_name] = round(time.perf_counter() - t0, 6)
    by_model_year_sec[tuned_model.model_name] = m_year
    preds_by_model[tuned_model.model_name] = tuned_preds
    diagnostics[tuned_model.model_name] = {"years_audited": len(ewma_audit_df)}

    # 3. Direct_HAR_RV
    t0 = time.perf_counter()
    har_preds: dict[str, tuple[float, str, str, str, int]] = {}
    tuned_alpha_by_year: dict[int, float] = {}
    har_floor_hits = 0
    m_year = {}
    for yr, fds in sorted(fds_by_year.items()):
        ty = time.perf_counter()
        for fd in fds:
            har = DirectHARRVModel(lock=lock)
            if yr not in tuned_alpha_by_year:
                har.fit(norm, current_freeze_date=fd, session_calendar=session_cal)
                tuned_alpha_by_year[yr] = float(har.selected_alpha_)
            else:
                har.fit(norm, current_freeze_date=fd, fixed_alpha=tuned_alpha_by_year[yr], session_calendar=session_cal)
            h_t = float(har.predict(norm.loc[[fd]])[0])
            har_floor_hits += har.floor_activation_count_
            har_preds[fd] = (h_t, str(har.train_cutoff_), str(har.label_cutoff_), har.config_hash(), 0)
        elapsed_y = time.perf_counter() - ty
        m_year[str(yr)] = round(elapsed_y, 6)
        by_year_sec[str(yr)] += elapsed_y
    by_model_sec[mcfg.econometric_challenger_name] = round(time.perf_counter() - t0, 6)
    by_model_year_sec[mcfg.econometric_challenger_name] = m_year
    preds_by_model[mcfg.econometric_challenger_name] = har_preds
    diagnostics[mcfg.econometric_challenger_name] = {
        "selected_alpha_by_year": {str(k): v for k, v in tuned_alpha_by_year.items()},
        "floor_activation_count": har_floor_hits,
    }

    # 4. Gamma_Boosted_Tree
    t0 = time.perf_counter()
    gbt_preds: dict[str, tuple[float, str, str, str, int]] = {}
    tuned_params_by_year: dict[int, dict[str, Any]] = {}
    gbt_clamp_hits = 0
    m_year = {}
    for yr, fds in sorted(fds_by_year.items()):
        ty = time.perf_counter()
        for fd in fds:
            gbt = GammaBoostedTreeModel(
                param_grid=gamma_param_grid,
                iter_grid=gamma_iter_grid,
                lock=lock,
            )
            if yr not in tuned_params_by_year:
                gbt.fit(norm, current_freeze_date=fd, session_calendar=session_cal)
                tuned_params_by_year[yr] = dict(gbt.selected_params_)
            else:
                gbt.fit(
                    norm,
                    current_freeze_date=fd,
                    fixed_params=tuned_params_by_year[yr],
                    session_calendar=session_cal,
                )
            h_t = float(gbt.predict(norm.loc[[fd]])[0])
            gbt_clamp_hits += gbt.y_zero_clamp_count_
            gbt_preds[fd] = (h_t, str(gbt.train_cutoff_), str(gbt.label_cutoff_), gbt.config_hash(), gbt.y_zero_clamp_count_)
        elapsed_y = time.perf_counter() - ty
        m_year[str(yr)] = round(elapsed_y, 6)
        by_year_sec[str(yr)] += elapsed_y
    by_model_sec[mcfg.primary_ml_challenger_name] = round(time.perf_counter() - t0, 6)
    by_model_year_sec[mcfg.primary_ml_challenger_name] = m_year
    preds_by_model[mcfg.primary_ml_challenger_name] = gbt_preds
    diagnostics[mcfg.primary_ml_challenger_name] = {
        "selected_params_by_year": {str(k): v for k, v in tuned_params_by_year.items()},
        "total_y_zero_clamp_count": gbt_clamp_hits,
    }

    # Assemble validated IssuedForecastRecord DataFrames for every (model_name, vol_target).
    forecasts_by_tau: dict[float, dict[str, pd.DataFrame]] = {}
    for tau in vol_targets:
        by_mod: dict[str, pd.DataFrame] = {}
        for model_name in ALL_MODEL_NAMES:
            pmap = preds_by_model[model_name]
            recs: list[IssuedForecastRecord] = []
            for row in sched.itertuples(index=False):
                fd = str(row.freeze_date)
                h_t, t_cut, l_cut, cfg_hash, clamp_cnt = pmap[fd]
                a_t, cap_flag = compute_point_allocation(h_t, vol_target=float(tau), lock=lock)
                recs.append(
                    validate_issued_forecast_record(
                        IssuedForecastRecord(
                            freeze_date=fd,
                            feature_hash=feat_hashes[fd],
                            train_cutoff=t_cut,
                            label_cutoff=l_cut,
                            model_config_hash=cfg_hash,
                            h_t=h_t,
                            a_t=a_t,
                            cap_flag=cap_flag,
                            model_name=model_name,
                            phase_k=int(row.phase_k),
                            vol_target=float(tau),
                            entry_moc_date=str(row.entry_moc_date),
                            exit_maturity_date=str(row.exit_maturity_date),
                            y_zero_clamp_count=clamp_cnt,
                        ),
                        leverage_cap=mcfg.leverage_cap,
                    )
                )
            by_mod[model_name] = issued_forecasts_to_dataframe(recs, leverage_cap=mcfg.leverage_cap)
        forecasts_by_tau[float(tau)] = by_mod

    return {
        "forecasts_by_tau": forecasts_by_tau,
        "ewma_annual_audit": ewma_audit_df,
        "diagnostics": diagnostics,
        "timings_by_model": by_model_sec,
        "timings_by_year": {k: round(v, 6) for k, v in by_year_sec.items()},
        "timings_by_model_and_year": by_model_year_sec,
    }


def _build_anonymous_audit_packets(
    *,
    output_dir: Path,
    ref_forecasts_k0: pd.DataFrame,
    chal_forecasts_k0: pd.DataFrame,
    ref_sim_5bps: Mapping[str, Any],
    chal_sim_5bps: Mapping[str, Any],
    y_k0: np.ndarray,
    spy_df: pd.DataFrame,
    tlt_df: pd.DataFrame,
    dtb3_df: pd.DataFrame,
    vol_target: float,
    bootstrap_saved_files: Mapping[str, Mapping[str, Any]],
) -> list[Path]:
    """Emit anonymous Phase 6 audit packets (``REF`` / ``CHAL`` only; zero model identity strings)."""
    def _norm_idx(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "session_date" in out.columns:
            out = out.set_index("session_date")
        out.index = pd.Index([pd.Timestamp(str(x)).strftime("%Y-%m-%d") for x in out.index], name="session_date")
        return out

    spy_n = _norm_idx(spy_df)
    tlt_n = _norm_idx(tlt_df)
    dtb3_n = _norm_idx(dtb3_df)
    dtb3_col = "value" if "value" in dtb3_n.columns else "DTB3"

    spy_dist = spy_n["Dividends"].astype(float) if "Dividends" in spy_n.columns else pd.Series(0.0, index=spy_n.index)
    tlt_dist = tlt_n["Dividends"].astype(float) if "Dividends" in tlt_n.columns else pd.Series(0.0, index=tlt_n.index)

    ledger_frames: list[pd.DataFrame] = []
    metric_frames: list[pd.DataFrame] = []

    for anon_id, f_df, sim in (
        ("REF", ref_forecasts_k0, ref_sim_5bps),
        ("CHAL", chal_forecasts_k0, chal_sim_5bps),
    ):
        daily = sim["daily_ledger"].copy().sort_values(["trade_num", "hold_day"], kind="mergesort").reset_index(drop=True)
        tlog = sim["trade_log"].copy().sort_values("trade_num", kind="mergesort").reset_index(drop=True)
        fc = f_df.copy().sort_values("freeze_date", kind="mergesort").reset_index(drop=True)

        a_by_trade = dict(zip(tlog["trade_num"].astype(int), tlog["a_t"].astype(float)))
        sd = daily["session_date"].astype(str)
        daily_out = pd.DataFrame(
            {
                "anonymous_id": anon_id,
                "session_date": sd,
                "phase_k": daily["phase_k"].astype(int),
                "trade_num": daily["trade_num"].astype(int),
                "hold_day": daily["hold_day"].astype(int),
                "spy_close": [float(spy_n.loc[d, "Close"]) for d in sd],
                "tlt_close": [float(tlt_n.loc[d, "Close"]) for d in sd],
                "spy_dist": [float(spy_dist.loc[d]) for d in sd],
                "tlt_dist": [float(tlt_dist.loc[d]) for d in sd],
                "dtb3_pct": [float(dtb3_n.loc[d, dtb3_col]) for d in sd],
                "a_t": [a_by_trade[int(t)] for t in daily["trade_num"]],
                "spy_shares": daily["spy_shares"].astype(float),
                "tlt_shares": daily["tlt_shares"].astype(float),
                "spy_value": daily["spy_value"].astype(float),
                "tlt_value": daily["tlt_value"].astype(float),
                "cash": daily["cash"].astype(float),
                "nav": daily["nav"].astype(float),
                "gross_return": daily["gross_return"].astype(float),
                "net_return": daily["net_return"].astype(float),
                "cash_growth": daily["cash_growth"].astype(float),
                "turnover_dollars": daily["turnover_dollars"].astype(float),
                "cost_dollars": daily["cost_dollars"].astype(float),
                "rebalance_occurred": daily["rebalance_occurred"].astype(bool),
            }
        )
        ledger_frames.append(daily_out)

        gross_mat = reshape_daily_ledger_by_period(daily, "gross_return")
        net_mat = reshape_daily_ledger_by_period(daily, "net_return")
        cash_mat = reshape_daily_ledger_by_period(daily, "cash_growth")
        vol_i = compute_per_trade_realized_vol(gross_mat)

        m_data: dict[str, Any] = {
            "anonymous_id": anon_id,
            "trade_num": tlog["trade_num"].astype(int).to_numpy(),
            "freeze_date": fc["freeze_date"].astype(str).to_numpy(),
            "entry_moc_date": fc["entry_moc_date"].astype(str).to_numpy(),
            "exit_maturity_date": fc["exit_maturity_date"].astype(str).to_numpy(),
            "y_t": y_k0.astype(float),
            "h_t": fc["h_t"].astype(float).to_numpy(),
            "a_t": fc["a_t"].astype(float).to_numpy(),
            "cap_flag": fc["cap_flag"].astype(bool).to_numpy(),
            "vol_i": vol_i,
            "tracking_error": vol_i - vol_target,
            "N_pre": tlog["N_pre"].astype(float).to_numpy(),
            "N_post": tlog["N_post"].astype(float).to_numpy(),
            "turnover_dollars": tlog["turnover_dollars"].astype(float).to_numpy(),
            "cost_dollars": tlog["cost_dollars"].astype(float).to_numpy(),
        }
        for d in range(5):
            m_data[f"gross_r_d{d + 1}"] = gross_mat[:, d]
            m_data[f"net_r_d{d + 1}"] = net_mat[:, d]
            m_data[f"cash_g_d{d + 1}"] = cash_mat[:, d]
        metric_frames.append(pd.DataFrame(m_data))

    ledger_path = output_dir / "AUDIT_PACKET_LEDGER.parquet"
    metrics_path = output_dir / "AUDIT_PACKET_METRICS.parquet"
    entry_closes_path = output_dir / "AUDIT_PACKET_ENTRY_CLOSES.parquet"
    manifest_path = output_dir / "AUDIT_PACKET_MANIFEST.json"

    ref_tlog_sorted = ref_sim_5bps["trade_log"].copy().sort_values("trade_num", kind="mergesort").reset_index(drop=True)
    entry_dates = ref_tlog_sorted["entry_moc_date"].astype(str).tolist()
    spy_adj_col = "Adj Close" if "Adj Close" in spy_n.columns else "Close"
    tlt_adj_col = "Adj Close" if "Adj Close" in tlt_n.columns else "Close"
    entry_closes_df = pd.DataFrame(
        {
            "trade_num": ref_tlog_sorted["trade_num"].astype(int).to_numpy(),
            "entry_moc_date": entry_dates,
            "spy_close": [float(spy_n.loc[d, "Close"]) for d in entry_dates],
            "tlt_close": [float(tlt_n.loc[d, "Close"]) for d in entry_dates],
            "spy_adj_close": [float(spy_n.loc[d, spy_adj_col]) for d in entry_dates],
            "tlt_adj_close": [float(tlt_n.loc[d, tlt_adj_col]) for d in entry_dates],
            "spy_dist": [float(spy_dist.loc[d]) for d in entry_dates],
            "tlt_dist": [float(tlt_dist.loc[d]) for d in entry_dates],
            "dtb3_pct": [float(dtb3_n.loc[d, dtb3_col]) for d in entry_dates],
        }
    )

    pd.concat(ledger_frames, ignore_index=True).to_parquet(ledger_path, index=False, compression="snappy")
    pd.concat(metric_frames, ignore_index=True).to_parquet(metrics_path, index=False, compression="snappy")
    entry_closes_df.to_parquet(entry_closes_path, index=False, compression="snappy")

    packet_manifest = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "anonymous_ids": ["REF", "CHAL"],
        "vol_target": float(vol_target),
        "cost_bps": 5.0,
        "files": {
            "AUDIT_PACKET_LEDGER": {"path": ledger_path.name, "sha256": sha256_file(ledger_path)},
            "AUDIT_PACKET_METRICS": {"path": metrics_path.name, "sha256": sha256_file(metrics_path)},
            "AUDIT_PACKET_ENTRY_CLOSES": {"path": entry_closes_path.name, "sha256": sha256_file(entry_closes_path)},
            "bootstrap_draw_indices": {
                f"L{k}": {
                    "path": Path(v["path"]).name,
                    "file_sha256": v["file_sha256"],
                    "indices_sha256": v["indices_sha256"],
                }
                for k, v in bootstrap_saved_files.items()
            },
        },
    }
    _write_json(manifest_path, packet_manifest)
    return [ledger_path, metrics_path, entry_closes_path, manifest_path]


def run_phase4b_pipeline(
    *,
    output_dir: Path | None,
    synthetic_input_dir: Path | None = None,
    confirm_phase4b_confirmatory_run: bool = False,
    synthetic_fast_gamma: bool = False,
    cli_args: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Execute the locked Phase 4B pipeline (real vault or synthetic dry-run) and emit RUN_RECEIPT.json."""
    mode = enforce_phase4b_isolation_guard(
        synthetic_input_dir=synthetic_input_dir,
        output_dir=output_dir,
        confirm_phase4b_confirmatory_run=confirm_phase4b_confirmatory_run,
        synthetic_fast_gamma=synthetic_fast_gamma,
        env=env,
        repo_root=repo_root,
    )
    assert output_dir is not None

    lock = load_protocol_lock(repo_root / "protocol.lock.json")
    ecfg = load_evaluator_config(lock)
    req_lock_path = repo_root / "requirements.lock"
    manifest_path = repo_root / "data" / "data_manifest.json"
    git_commit, git_dirty = _git_metadata(repo_root)

    if mode == "confirmatory":
        if not req_lock_path.is_file():
            raise FileNotFoundError(f"Confirmatory provenance hard-fail: missing {req_lock_path}")
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Confirmatory provenance hard-fail: missing {manifest_path}")
        if git_commit == "0" * 40:
            raise RuntimeError("Confirmatory provenance hard-fail: unable to determine git commit SHA")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = out_dir / "RUN_RECEIPT.json"

    started_utc = _utc_now_iso()
    t_total = time.perf_counter()

    receipt: dict[str, Any] = {
        "schema_version": RECEIPT_SCHEMA_VERSION,
        "phase": "4B",
        "mode": mode,
        "status": "RUNNING",
        "started_at_utc": started_utc,
        "finished_at_utc": None,
        "os_platform": platform.platform(),
        "python_version": sys.version.split()[0],
        "requirements_lock_sha256": sha256_file(req_lock_path) if req_lock_path.is_file() else None,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "data_manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
        "protocol_lock_sha256": lock.sha256,
        "cli_args": [str(a) for a in cli_args],
        "random_seeds": {
            "bootstrap_seed": ecfg.seed,
            "model_random_state": DEFAULT_RANDOM_STATE,
        },
        "nvda_touched": False,
        "timings": {},
        "artifacts": [],
    }
    _write_json(receipt_path, receipt)

    try:
        if mode == "confirmatory":
            inputs, schedule_df = _load_confirmatory_vault_inputs(repo_root, lock)
            gamma_grid = DEFAULT_GAMMA_PARAM_GRID
            gamma_iters = DEFAULT_GAMMA_ITER_GRID
        else:
            assert synthetic_input_dir is not None
            inputs, schedule_df = _load_synthetic_inputs(synthetic_input_dir, lock, repo_root)
            gamma_grid = _SYNTHETIC_FAST_GAMMA_GRID if synthetic_fast_gamma else DEFAULT_GAMMA_PARAM_GRID
            gamma_iters = _SYNTHETIC_FAST_GAMMA_ITERS if synthetic_fast_gamma else DEFAULT_GAMMA_ITER_GRID

        feature_df = build_feature_matrix(
            spy_df=inputs["SPY"],
            tlt_df=inputs["TLT"],
            vix_df=inputs["VIX"],
            dtb3_df=inputs["DTB3"],
            t10y2y_df=inputs["T10Y2Y"],
            include_labels=True,
            drop_burnin_nans=True,
            lock=lock,
        )
        sample_start = str(lock.get("calendar.sample_start"))
        sample_end = str(lock.get("calendar.sample_end"))
        if mode == "confirmatory" or (sample_start in feature_df.index and sample_end in feature_df.index):
            feature_df = feature_df.loc[(feature_df.index >= sample_start) & (feature_df.index <= sample_end)].copy()

        # Run all 4 models with per-model & per-year timings for both 8% and 10% vol targets.
        model_out = _run_timed_walk_forward_models(
            feature_df,
            schedule_df,
            vol_targets=(ecfg.primary_vol_target, ecfg.sensitivity_vol_target),
            gamma_param_grid=gamma_grid,
            gamma_iter_grid=gamma_iters,
            lock=lock,
        )

        emitted_paths: list[Path] = []
        forecasts_dir = out_dir / "forecasts"
        for tau in (ecfg.primary_vol_target, ecfg.sensitivity_vol_target):
            tau_tag = f"tau{int(round(tau * 100))}"
            for m_name, m_df in model_out["forecasts_by_tau"][tau].items():
                p = write_issued_forecasts_parquet(
                    m_df,
                    forecasts_dir / f"{m_name}_{tau_tag}.parquet",
                    leverage_cap=ecfg.leverage_cap,
                )
                emitted_paths.append(p)

        ewma_audit_path = out_dir / "ewma_annual_audit.parquet"
        model_out["ewma_annual_audit"].to_parquet(ewma_audit_path, index=False, compression="snappy")
        emitted_paths.append(ewma_audit_path)

        # Simulate all 5 phases (k in {0..4}) and time each phase.
        ref_name = ecfg.default_ship
        chal_name = ecfg.primary_ml_challenger
        fc_tau8 = model_out["forecasts_by_tau"][ecfg.primary_vol_target]
        fc_tau10 = model_out["forecasts_by_tau"][ecfg.sensitivity_vol_target]

        by_phase_sec: dict[str, float] = {}
        phase_effects: dict[int, dict[str, float]] = {}
        k0_cost_grid_econ: dict[float, dict[str, Any]] = {}
        k0_ref_5bps: dict[str, Any] | None = None
        k0_chal_5bps: dict[str, Any] | None = None
        k0_y_arr: np.ndarray | None = None
        k0_ref_fc: pd.DataFrame | None = None
        k0_chal_fc: pd.DataFrame | None = None

        for k in ecfg.all_phases:
            tp = time.perf_counter()
            sched_k = schedule_df.loc[schedule_df["phase_k"] == k].sort_values("trade_num").reset_index(drop=True)
            labels_k = build_drifting_sleeve_series(
                inputs["SPY"], inputs["TLT"], schedule_df=sched_k, lock=lock
            ).sort_values("trade_num").reset_index(drop=True)
            y_k = labels_k["y_t"].to_numpy(dtype=float)

            ref_fc_k = fc_tau8[ref_name].loc[fc_tau8[ref_name]["phase_k"] == k].sort_values("freeze_date").reset_index(drop=True)
            chal_fc_k = fc_tau8[chal_name].loc[fc_tau8[chal_name]["phase_k"] == k].sort_values("freeze_date").reset_index(drop=True)

            # Explicit key alignment verification across schedule, labels, and both models.
            def _key_triples(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
                return list(
                    zip(
                        frame["freeze_date"].astype(str),
                        frame["entry_moc_date"].astype(str),
                        frame["exit_maturity_date"].astype(str),
                    )
                )

            sched_keys = _key_triples(sched_k)
            for lbl_name, frame in (("labels_k", labels_k), ("ref_fc_k", ref_fc_k), ("chal_fc_k", chal_fc_k)):
                if _key_triples(frame) != sched_keys:
                    raise RuntimeError(
                        f"Phase k={k} key alignment mismatch between sched_k and {lbl_name} "
                        f"(len {len(sched_keys)} vs {len(frame)})"
                    )
            if k == ecfg.primary_phase_k and len(sched_k) != ecfg.truncate_to_periods:
                raise RuntimeError(
                    f"Primary phase k={k} trade count {len(sched_k)} != locked {ecfg.truncate_to_periods}"
                )

            alloc_ref_k = dict(zip(ref_fc_k["freeze_date"].astype(str), ref_fc_k["a_t"].astype(float)))
            alloc_chal_k = dict(zip(chal_fc_k["freeze_date"].astype(str), chal_fc_k["a_t"].astype(float)))

            if k == ecfg.primary_phase_k:
                expected_daily = ecfg.truncate_to_periods * ecfg.period_payload_daily_returns
                for bps in ecfg.cost_sensitivity_grid_bps:
                    sim_r = simulate_phase_portfolio(
                        sched_k, inputs["SPY"], inputs["TLT"], inputs["DTB3"], alloc_ref_k, phase_k=k, cost_bps=bps, lock=lock
                    )
                    sim_c = simulate_phase_portfolio(
                        sched_k, inputs["SPY"], inputs["TLT"], inputs["DTB3"], alloc_chal_k, phase_k=k, cost_bps=bps, lock=lock
                    )
                    if len(sim_r["daily_ledger"]) != expected_daily or len(sim_c["daily_ledger"]) != expected_daily:
                        raise RuntimeError(
                            f"Primary phase k=0 daily ledger row count mismatch at {bps} bps: "
                            f"ref={len(sim_r['daily_ledger'])}, chal={len(sim_c['daily_ledger'])}, expected={expected_daily}"
                        )
                    k0_cost_grid_econ[bps] = compute_economics_and_turnover(
                        sim_c["daily_ledger"],
                        sim_r["daily_ledger"],
                        trade_log_chal=sim_c["trade_log"],
                        trade_log_ref=sim_r["trade_log"],
                        cost_bps=bps,
                        lock=lock,
                    )
                    if bps == ecfg.baseline_one_way_cost_bps:
                        k0_ref_5bps = sim_r
                        k0_chal_5bps = sim_c
                k0_y_arr = y_k
                k0_ref_fc = ref_fc_k
                k0_chal_fc = chal_fc_k
                assert k0_ref_5bps is not None and k0_chal_5bps is not None
                sim_r_5 = k0_ref_5bps
                sim_c_5 = k0_chal_5bps
                econ_5_k = k0_cost_grid_econ[ecfg.baseline_one_way_cost_bps]
            else:
                sim_r_5 = simulate_phase_portfolio(
                    sched_k,
                    inputs["SPY"],
                    inputs["TLT"],
                    inputs["DTB3"],
                    alloc_ref_k,
                    phase_k=k,
                    cost_bps=ecfg.baseline_one_way_cost_bps,
                    lock=lock,
                )
                sim_c_5 = simulate_phase_portfolio(
                    sched_k,
                    inputs["SPY"],
                    inputs["TLT"],
                    inputs["DTB3"],
                    alloc_chal_k,
                    phase_k=k,
                    cost_bps=ecfg.baseline_one_way_cost_bps,
                    lock=lock,
                )
                econ_5_k = compute_economics_and_turnover(
                    sim_c_5["daily_ledger"],
                    sim_r_5["daily_ledger"],
                    trade_log_chal=sim_c_5["trade_log"],
                    trade_log_ref=sim_r_5["trade_log"],
                    cost_bps=ecfg.baseline_one_way_cost_bps,
                    lock=lock,
                )

            qlike_diff_k = compute_qlike(y_k, chal_fc_k["h_t"].to_numpy(dtype=float), lock=lock) - compute_qlike(
                y_k, ref_fc_k["h_t"].to_numpy(dtype=float), lock=lock
            )
            gross_c_k = reshape_daily_ledger_by_period(sim_c_5["daily_ledger"], "gross_return")
            gross_r_k = reshape_daily_ledger_by_period(sim_r_5["daily_ledger"], "gross_return")
            vol_c_k = compute_per_trade_realized_vol(gross_c_k)
            vol_r_k = compute_per_trade_realized_vol(gross_r_k)
            rmse_diff_k = float(
                np.sqrt(np.mean((vol_c_k - ecfg.primary_vol_target) ** 2))
                - np.sqrt(np.mean((vol_r_k - ecfg.primary_vol_target) ** 2))
            )
            phase_effects[k] = {
                "qlike_diff": float(qlike_diff_k),
                "rmse_diff": rmse_diff_k,
                "net_sharpe_diff_5bps": float(econ_5_k["net_sharpe_diff"]),
                "incremental_turnover_ratio": float(econ_5_k["incremental_turnover_ratio"]),
            }
            by_phase_sec[str(k)] = round(time.perf_counter() - tp, 6)

        assert k0_ref_5bps is not None and k0_chal_5bps is not None
        assert k0_y_arr is not None and k0_ref_fc is not None and k0_chal_fc is not None

        # Sensitivity vol target (10.0%) at k=0, 5 bps.
        sched_k0 = schedule_df.loc[schedule_df["phase_k"] == ecfg.primary_phase_k].sort_values("trade_num").reset_index(drop=True)
        ref_fc_10 = fc_tau10[ref_name].loc[fc_tau10[ref_name]["phase_k"] == ecfg.primary_phase_k].sort_values("freeze_date").reset_index(drop=True)
        chal_fc_10 = fc_tau10[chal_name].loc[fc_tau10[chal_name]["phase_k"] == ecfg.primary_phase_k].sort_values("freeze_date").reset_index(drop=True)
        sim_r_10 = simulate_phase_portfolio(
            sched_k0,
            inputs["SPY"],
            inputs["TLT"],
            inputs["DTB3"],
            dict(zip(ref_fc_10["freeze_date"].astype(str), ref_fc_10["a_t"].astype(float))),
            phase_k=ecfg.primary_phase_k,
            cost_bps=ecfg.baseline_one_way_cost_bps,
            lock=lock,
        )
        sim_c_10 = simulate_phase_portfolio(
            sched_k0,
            inputs["SPY"],
            inputs["TLT"],
            inputs["DTB3"],
            dict(zip(chal_fc_10["freeze_date"].astype(str), chal_fc_10["a_t"].astype(float))),
            phase_k=ecfg.primary_phase_k,
            cost_bps=ecfg.baseline_one_way_cost_bps,
            lock=lock,
        )
        vol_target_10_sens = {
            "vol_target": ecfg.sensitivity_vol_target,
            "tracking_audit": compute_tracking_rmse_and_cap_audit(
                reshape_daily_ledger_by_period(sim_c_10["daily_ledger"], "gross_return"),
                reshape_daily_ledger_by_period(sim_r_10["daily_ledger"], "gross_return"),
                chal_fc_10["cap_flag"].to_numpy(dtype=bool),
                ref_fc_10["cap_flag"].to_numpy(dtype=bool),
                k0_y_arr,
                vol_target=ecfg.sensitivity_vol_target,
                lock=lock,
            ),
            "economics_5bps": compute_economics_and_turnover(
                sim_c_10["daily_ledger"],
                sim_r_10["daily_ledger"],
                trade_log_chal=sim_c_10["trade_log"],
                trade_log_ref=sim_r_10["trade_log"],
                cost_bps=ecfg.baseline_one_way_cost_bps,
                lock=lock,
            ),
        }

        # Non-confirmatory prior-close fixed-share execution sensitivity (k=0, 8.0%, 5 bps) + funding breach log.
        fixed_share_mode = str(lock.get("accounting_and_costs.sensitivity_execution"))
        alloc_ref_k0 = dict(zip(k0_ref_fc["freeze_date"].astype(str), k0_ref_fc["a_t"].astype(float)))
        alloc_chal_k0 = dict(zip(k0_chal_fc["freeze_date"].astype(str), k0_chal_fc["a_t"].astype(float)))
        sim_r_fs = simulate_phase_portfolio(
            sched_k0,
            inputs["SPY"],
            inputs["TLT"],
            inputs["DTB3"],
            alloc_ref_k0,
            phase_k=ecfg.primary_phase_k,
            cost_bps=ecfg.baseline_one_way_cost_bps,
            execution_mode=fixed_share_mode,
            lock=lock,
        )
        sim_c_fs = simulate_phase_portfolio(
            sched_k0,
            inputs["SPY"],
            inputs["TLT"],
            inputs["DTB3"],
            alloc_chal_k0,
            phase_k=ecfg.primary_phase_k,
            cost_bps=ecfg.baseline_one_way_cost_bps,
            execution_mode=fixed_share_mode,
            lock=lock,
        )

        breach_rows: list[dict[str, Any]] = []
        fs_by_model: dict[str, Any] = {}
        for m_label, sim_fs in ((ref_name, sim_r_fs), (chal_name, sim_c_fs)):
            tlog_fs = sim_fs["trade_log"].sort_values("trade_num", kind="mergesort").reset_index(drop=True)
            d1_fs = (
                sim_fs["daily_ledger"]
                .loc[sim_fs["daily_ledger"]["hold_day"] == 1, ["trade_num", "cash", "cash_growth"]]
                .set_index("trade_num")
            )
            fs_by_model[m_label] = {
                "funding_breach_count": int(tlog_fs["funding_breach"].sum()),
                "max_funding_deficit_dollars": float(tlog_fs["funding_deficit_dollars"].max()),
                "total_funding_deficit_dollars": float(tlog_fs["funding_deficit_dollars"].sum()),
                "final_nav": float(sim_fs["summary"]["final_nav"]),
                "total_turnover_dollars": float(sim_fs["summary"]["total_turnover_dollars"]),
                "total_cost_dollars": float(sim_fs["summary"]["total_cost_dollars"]),
            }
            for rec in tlog_fs.loc[tlog_fs["funding_breach"].astype(bool)].to_dict(orient="records"):
                tnum = int(rec["trade_num"])
                c_end = float(d1_fs.loc[tnum, "cash"])
                g_c = float(d1_fs.loc[tnum, "cash_growth"])
                # Negative cash does not accrue DTB3 in fixed-share mode; positive cash divides out 1-day growth.
                post_cash = c_end if c_end <= 0.0 else (c_end / (1.0 + g_c))
                breach_rows.append(
                    {
                        "model_name": m_label,
                        "trade_num": tnum,
                        "freeze_date": str(rec["freeze_date"]),
                        "entry_moc_date": str(rec["entry_moc_date"]),
                        "funding_breach": bool(rec["funding_breach"]),
                        "funding_deficit_dollars": float(rec["funding_deficit_dollars"]),
                        "post_cash": float(post_cash),
                    }
                )

        breach_schema = pa.schema(
            [
                pa.field("model_name", pa.string(), nullable=False),
                pa.field("trade_num", pa.int64(), nullable=False),
                pa.field("freeze_date", pa.string(), nullable=False),
                pa.field("entry_moc_date", pa.string(), nullable=False),
                pa.field("funding_breach", pa.bool_(), nullable=False),
                pa.field("funding_deficit_dollars", pa.float64(), nullable=False),
                pa.field("post_cash", pa.float64(), nullable=False),
            ]
        )
        breach_log_path = out_dir / "funding_breach_log.parquet"
        pq.write_table(pa.Table.from_pylist(breach_rows, schema=breach_schema), breach_log_path, compression="snappy")

        econ_fs_5 = compute_economics_and_turnover(
            sim_c_fs["daily_ledger"],
            sim_r_fs["daily_ledger"],
            trade_log_chal=sim_c_fs["trade_log"],
            trade_log_ref=sim_r_fs["trade_log"],
            cost_bps=ecfg.baseline_one_way_cost_bps,
            lock=lock,
        )
        econ_moc_5 = k0_cost_grid_econ[ecfg.baseline_one_way_cost_bps]
        fixed_share_sens = {
            "confirmatory": False,
            "execution_mode": fixed_share_mode,
            "cost_bps": ecfg.baseline_one_way_cost_bps,
            "by_model": fs_by_model,
            "economics_fixed_share_5bps": econ_fs_5,
            "comparison_vs_idealized_moc": {
                "delta_net_sharpe_diff": float(econ_fs_5["net_sharpe_diff"] - econ_moc_5["net_sharpe_diff"]),
                "delta_chal_net_sharpe": float(
                    econ_fs_5["chal"]["ann_net_excess_sharpe"] - econ_moc_5["chal"]["ann_net_excess_sharpe"]
                ),
                "delta_ref_net_sharpe": float(
                    econ_fs_5["ref"]["ann_net_excess_sharpe"] - econ_moc_5["ref"]["ann_net_excess_sharpe"]
                ),
                "delta_incremental_turnover_ratio": float(
                    econ_fs_5["incremental_turnover_ratio"] - econ_moc_5["incremental_turnover_ratio"]
                ),
            },
        }
        fixed_share_path = _write_json(out_dir / "fixed_share_sensitivity.json", fixed_share_sens)
        emitted_paths.extend([breach_log_path, fixed_share_path])

        # Primary k=0, 8.0%, 5 bps bootstrap (10,000 replicates, L=6 + sensitivities L in {4, 12}) with persisted draw indices.
        gross_c_0 = reshape_daily_ledger_by_period(k0_chal_5bps["daily_ledger"], "gross_return")
        gross_r_0 = reshape_daily_ledger_by_period(k0_ref_5bps["daily_ledger"], "gross_return")
        net_c_0 = reshape_daily_ledger_by_period(k0_chal_5bps["daily_ledger"], "net_return")
        net_r_0 = reshape_daily_ledger_by_period(k0_ref_5bps["daily_ledger"], "net_return")
        cash_g_0 = reshape_daily_ledger_by_period(k0_ref_5bps["daily_ledger"], "cash_growth")

        boot_result = run_paired_block_bootstrap(
            y_true=k0_y_arr,
            h_chal=k0_chal_fc["h_t"].to_numpy(dtype=float),
            h_ref=k0_ref_fc["h_t"].to_numpy(dtype=float),
            gross_daily_returns_chal=gross_c_0,
            gross_daily_returns_ref=gross_r_0,
            net_daily_returns_chal=net_c_0,
            net_daily_returns_ref=net_r_0,
            cash_daily_growth=cash_g_0,
            vol_target=ecfg.primary_vol_target,
            save_indices_dir=out_dir,
            lock=lock,
        )
        for saved in boot_result["saved_indices_files"].values():
            emitted_paths.append(Path(saved["path"]))

        tracking_audit_0 = compute_tracking_rmse_and_cap_audit(
            gross_c_0,
            gross_r_0,
            k0_chal_fc["cap_flag"].to_numpy(dtype=bool),
            k0_ref_fc["cap_flag"].to_numpy(dtype=bool),
            k0_y_arr,
            vol_target=ecfg.primary_vol_target,
            lock=lock,
        )
        five_phase_sens = summarize_five_phase_sensitivity(phase_effects, lock=lock)
        waterfall = build_reporting_waterfall(
            boot_result,
            tracking_audit_0,
            k0_cost_grid_econ,
            vol_target_sensitivity=vol_target_10_sens,
            five_phase_sensitivity=five_phase_sens,
            fixed_share_sensitivity=fixed_share_sens,
            lock=lock,
        )
        gate_verdict = evaluate_promotion_gates(
            boot_result,
            k0_cost_grid_econ[ecfg.baseline_one_way_cost_bps],
            economics_0bps=k0_cost_grid_econ[0.0],
            lock=lock,
        )
        verify_gate_verdict(gate_verdict)

        verdict_path = _write_json(out_dir / "gate_verdict.json", gate_verdict)
        waterfall_path = _write_json(out_dir / "waterfall_summary.json", waterfall)
        emitted_paths.extend([verdict_path, waterfall_path])

        # Conformal defensive diagnostics & correlation attribution on k=0.
        y_map_k0 = dict(zip(k0_ref_fc["freeze_date"].astype(str), k0_y_arr))
        combined_k0_fc = pd.concat([k0_ref_fc, k0_chal_fc], ignore_index=True)
        conf_df = apply_conformal_defensive_policy(combined_k0_fc, y_by_freeze_date=y_map_k0, lock=lock)
        conf_path = out_dir / "conformal_defensive.parquet"
        conf_df.to_parquet(conf_path, index=False, compression="snappy")
        conf_summary = {
            m: summarize_conformal_diagnostics(conf_df.loc[conf_df["model_name"] == m])
            for m in (ref_name, chal_name)
        }
        conf_summary_path = _write_json(out_dir / "conformal_summary.json", conf_summary)
        emitted_paths.extend([conf_path, conf_summary_path])

        attr_out = run_correlation_attribution(
            inputs["SPY"],
            inputs["TLT"],
            eval_freeze_dates=k0_ref_fc["freeze_date"].astype(str).tolist(),
            lock=lock,
        )
        attr_path = _write_json(out_dir / "attribution_summary.json", attr_out["summary"])
        emitted_paths.append(attr_path)

        # Anonymous Phase 6 audit packets (REF / CHAL only).
        packet_paths = _build_anonymous_audit_packets(
            output_dir=out_dir,
            ref_forecasts_k0=k0_ref_fc,
            chal_forecasts_k0=k0_chal_fc,
            ref_sim_5bps=k0_ref_5bps,
            chal_sim_5bps=k0_chal_5bps,
            y_k0=k0_y_arr,
            spy_df=inputs["SPY"],
            tlt_df=inputs["TLT"],
            dtb3_df=inputs["DTB3"],
            vol_target=ecfg.primary_vol_target,
            bootstrap_saved_files=boot_result["saved_indices_files"],
        )
        emitted_paths.extend(packet_paths)

        artifact_records = [
            {
                "path": str(p.relative_to(out_dir)).replace("\\", "/"),
                "sha256": sha256_file(p),
                "bytes": int(p.stat().st_size),
            }
            for p in sorted(set(emitted_paths), key=lambda x: str(x))
        ]

        receipt["status"] = "COMPLETED"
        receipt["finished_at_utc"] = _utc_now_iso()
        receipt["timings"] = {
            "total_seconds": round(time.perf_counter() - t_total, 6),
            "by_model": model_out["timings_by_model"],
            "by_phase": by_phase_sec,
            "by_year": model_out["timings_by_year"],
            "by_model_and_year": model_out["timings_by_model_and_year"],
        }
        receipt["model_diagnostics"] = model_out["diagnostics"]
        receipt["gate_verdict_sha256"] = gate_verdict["verdict_sha256"]
        receipt["decision"] = gate_verdict["decision"]
        receipt["shipped_model"] = gate_verdict["shipped_model"]
        receipt["artifacts"] = artifact_records
        _write_json(receipt_path, receipt)
        return receipt
    except Exception as exc:
        partial_files = [
            p for p in out_dir.rglob("*") if p.is_file() and p.resolve() != receipt_path.resolve()
        ]
        receipt["artifacts"] = [
            {
                "path": str(p.relative_to(out_dir)).replace("\\", "/"),
                "sha256": sha256_file(p),
                "bytes": int(p.stat().st_size),
            }
            for p in sorted(partial_files, key=lambda x: str(x))
        ]
        receipt["status"] = "FAILED"
        receipt["finished_at_utc"] = _utc_now_iso()
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        _write_json(receipt_path, receipt)
        raise


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Locked Phase 4B confirmatory runner (zero LLM tokens; fail-closed vault isolation)."
    )
    parser.add_argument(
        "--confirm-phase4b-confirmatory-run",
        action="store_true",
        help="Explicit authorization flag required alongside APEX_ENV=confirmatory to read vault_heldout/.",
    )
    parser.add_argument(
        "--synthetic-input-dir",
        type=Path,
        default=None,
        help="Run in dev-safe synthetic dry-run mode against a synthetic fixture directory (never touches vault_heldout/).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for RUN_RECEIPT.json, gate_verdict.json, draw indices, and audit packets.",
    )
    parser.add_argument(
        "--synthetic-fast-gamma",
        action="store_true",
        help="Synthetic dry-run ONLY: compact Gamma HGBR grid for fast unit tests (forbidden in confirmatory mode).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_arg_parser().parse_args(raw_argv)
    out_dir = args.output_dir
    if out_dir is None and args.synthetic_input_dir is None:
        out_dir = REPO_ROOT / "outputs" / "phase4b"
    try:
        receipt = run_phase4b_pipeline(
            output_dir=out_dir,
            synthetic_input_dir=args.synthetic_input_dir,
            confirm_phase4b_confirmatory_run=args.confirm_phase4b_confirmatory_run,
            synthetic_fast_gamma=args.synthetic_fast_gamma,
            cli_args=raw_argv,
        )
    except VaultIsolationError as exc:
        print(f"[ISOLATION HARD-FAIL] {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"[PHASE 4B RUNNER ERROR] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(
        f"Phase 4B runner completed (mode={receipt['mode']}, decision={receipt['decision']}, "
        f"verdict_sha256={receipt['gate_verdict_sha256']})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
