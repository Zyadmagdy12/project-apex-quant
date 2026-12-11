"""Automated failing-on-breach tests for dev/vault isolation and leak scanning."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pandas as pd
import pytest

from apex_quant.isolation import (
    VaultIsolationError,
    assert_dev_path_allowed,
    dev_open,
    dev_read_parquet,
    load_isolation_policy,
    scan_workspace_leaks,
)
from apex_quant.manifest import content_sha256, sha256_bytes
from apex_quant.protocol_loader import REPO_ROOT

_SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import verify_dev_isolation  # noqa: E402


def _make_clean_repo(root: Path) -> Path:
    """Create a minimal clean synthetic workspace mirroring Phase 1 structure."""
    (root / "vault_heldout" / "raw").mkdir(parents=True)
    (root / "vault_heldout" / "README_VAULT_POLICY.md").write_text(
        "# Policy\nSynthetic test policy.\n", encoding="utf-8"
    )
    # Synthetic dummy held-out parquet inside tmp_path vault (never touching real vault)
    pd.DataFrame(
        {"Date": pd.to_datetime(["2018-01-02", "2024-06-18"]), "Close": [100.0, 200.0]}
    ).to_parquet(root / "vault_heldout" / "raw" / "NVDA.parquet", index=False)

    (root / ".gitignore").write_text(
        "vault_heldout/*\n!vault_heldout/README_VAULT_POLICY.md\n",
        encoding="utf-8",
    )

    warmup_dir = root / "data" / "warmup"
    warmup_dir.mkdir(parents=True)
    spy_bytes_df = pd.DataFrame(
        {"Date": pd.to_datetime(["2015-01-02", "2017-12-29"]), "Close": [205.0, 266.0]}
    )
    spy_path = warmup_dir / "SPY_warmup.parquet"
    spy_bytes_df.to_parquet(spy_path, index=False)

    # Calendar schedules legitimately contain 2018-2026 schedule dates (no prices)
    sched_path = warmup_dir / "schedules.parquet"
    pd.DataFrame(
        {
            "phase_k": [0],
            "trade_num": [1],
            "freeze_date": ["2018-01-02"],
            "entry_moc_date": ["2018-01-03"],
            "exit_maturity_date": ["2018-01-10"],
            "return_end_dates": [["2018-01-04", "2018-01-05", "2018-01-08", "2018-01-09", "2018-01-10"]],
            "is_defensive_scheduled": [False],
        }
    ).to_parquet(sched_path, index=False)

    manifest = {
        "schema_version": "1.0.0",
        "project": "Project Apex: Quant Edition",
        "protocol_lock_sha256": sha256_bytes(b"proto"),
        "requirements_lock_sha256": sha256_bytes(b"reqs"),
        "adjustment_settings": "auto_adjust=False",
        "price_provenance": "reconstructed_adj_close",
        "retrieved_at_utc": "2026-12-07T00:00:00Z",
        "files": [
            {
                "path": "data/warmup/SPY_warmup.parquet",
                "sha256": sha256_bytes(spy_path.read_bytes()),
                "bytes": spy_path.stat().st_size,
                "partition": "warmup",
                "ticker": "SPY",
                "row_count": 2,
                "date_start": "2015-01-02",
                "date_end": "2017-12-29",
                "exception_code": "NONE",
            },
            {
                "path": "vault_heldout/raw/NVDA.parquet",
                "sha256": sha256_bytes(b"meta-only-placeholder"),
                "bytes": 123,
                "partition": "vault_heldout",
                "ticker": "NVDA",
                "row_count": 2,
                "date_start": "2014-09-01",
                "date_end": "2026-11-30",
                "exception_code": "NONE",
            },
        ],
    }
    (root / "data" / "data_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    (root / "outputs" / "phase1").mkdir(parents=True)
    (root / "outputs" / "phase1" / "panel_01_template_synthetic.svg").write_text(
        "<svg><text>SYNTHETIC RANDOM WALK TEMPLATE ONLY — REAL NVDA LOCKED UNTIL POST-PHASE 4B</text></svg>",
        encoding="utf-8",
    )

    (root / "reports" / "phase1").mkdir(parents=True)
    (root / "reports" / "phase1" / "DATA_FREEZE_REPORT.md").write_text(
        "# Data Freeze Report\n\n"
        "| Ticker | File | Rows | Start | End | Corp-Action Max Residual |\n"
        "| --- | --- | ---: | --- | --- | --- |\n"
        "| NVDA | `vault_heldout/raw/NVDA.parquet` | 3082 | 2014-09-01 | 2026-11-30 | 1.2e-7 (PASS) |\n\n"
        "No 2018-2026 price/return statistics and no real NVDA metrics are included.\n",
        encoding="utf-8",
    )
    return root


def test_policy_loaded_from_protocol_lock():
    policy = load_isolation_policy()
    assert policy.heldout_vault_dir == "vault_heldout"
    assert policy.dev_read_vault_behavior == "HARD_ERROR"
    assert policy.warmup_end == "2017-12-29"
    assert issubclass(VaultIsolationError, PermissionError)


@pytest.mark.parametrize(
    "rel_target",
    [
        "vault_heldout",
        "vault_heldout/README_VAULT_POLICY.md",
        "vault_heldout/raw/NVDA.parquet",
        "data/../vault_heldout/raw/NVDA.parquet",
        "data/warmup/../../vault_heldout/README_VAULT_POLICY.md",
        "VAULT_HELDOUT/raw/NVDA.parquet",
    ],
)
def test_direct_and_traversal_dev_reads_raise(monkeypatch, tmp_path, rel_target):
    root = _make_clean_repo(tmp_path)
    monkeypatch.delenv("APEX_ENV", raising=False)
    monkeypatch.chdir(root)

    with pytest.raises(VaultIsolationError):
        assert_dev_path_allowed(rel_target, repo_root=root)

    with pytest.raises(VaultIsolationError):
        dev_open(rel_target, "rb", repo_root=root)

    with pytest.raises(VaultIsolationError):
        dev_read_parquet(rel_target, repo_root=root)


def test_windows_extended_prefix_and_empty_env_blocked(tmp_path):
    root = _make_clean_repo(tmp_path)
    target = root / "vault_heldout" / "raw" / "NVDA.parquet"
    if os.name == "nt":
        prefixed = f"\\\\?\\{target}"
        with pytest.raises(VaultIsolationError):
            assert_dev_path_allowed(prefixed, env="", repo_root=root)

    # Wrong env string or uppercase variant must stay fail-closed
    with pytest.raises(VaultIsolationError):
        assert_dev_path_allowed(target, env="HELDOUT_LOCKED_RUNNER", repo_root=root)


def test_symlink_or_junction_into_vault_blocked_and_scanned(tmp_path):
    root = _make_clean_repo(tmp_path)
    vault_dir = root / "vault_heldout"
    link_dir = root / "data" / "sneaky_vault_link"

    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(vault_dir), str(link_dir))
    else:
        os.symlink(vault_dir, link_dir, target_is_directory=True)

    try:
        with pytest.raises(VaultIsolationError):
            dev_read_parquet(link_dir / "raw" / "NVDA.parquet", repo_root=root)

        scan = scan_workspace_leaks(repo_root=root)
        assert not scan.passed
        assert any(f.category == "vault_symlink" for f in scan.findings)
    finally:
        if link_dir.exists() or link_dir.is_symlink():
            if os.name == "nt":
                link_dir.rmdir()
            else:
                link_dir.unlink()


def test_heldout_locked_runner_env_allows_and_dev_warmup_allowed(monkeypatch, tmp_path):
    root = _make_clean_repo(tmp_path)
    monkeypatch.delenv("APEX_ENV", raising=False)

    # Warmup file outside vault is permitted in dev mode
    df_warm = dev_read_parquet(root / "data" / "warmup" / "SPY_warmup.parquet", repo_root=root)
    assert len(df_warm) == 2

    # Vault file is readable ONLY when APEX_ENV == "heldout_locked_runner"
    df_vault = dev_read_parquet(
        root / "vault_heldout" / "raw" / "NVDA.parquet",
        env={"APEX_ENV": "heldout_locked_runner"},
        repo_root=root,
    )
    assert len(df_vault) == 2


def test_clean_synthetic_repo_passes_scanner_and_verifier(monkeypatch, tmp_path):
    root = _make_clean_repo(tmp_path)
    monkeypatch.delenv("APEX_ENV", raising=False)

    scan = scan_workspace_leaks(repo_root=root)
    assert scan.passed, scan.findings
    assert scan.gitignore_ok

    exit_code = verify_dev_isolation.main(["--repo-root", str(root)])
    assert exit_code == 0


def test_leak_scanner_catches_heldout_row_in_warmup(tmp_path):
    root = _make_clean_repo(tmp_path)
    pd.DataFrame(
        {"Date": pd.to_datetime(["2017-12-29", "2018-01-02"]), "Close": [266.0, 268.0]}
    ).to_parquet(root / "data" / "warmup" / "SPY_warmup.parquet", index=False)

    scan = scan_workspace_leaks(repo_root=root)
    assert not scan.passed
    assert any(f.category == "heldout_data_date" for f in scan.findings)
    with pytest.raises(VaultIsolationError):
        scan_workspace_leaks(repo_root=root, raise_on_leak=True)
    assert verify_dev_isolation.main(["--repo-root", str(root)]) == 1


def test_leak_scanner_catches_heldout_csv_and_json_in_data(tmp_path):
    root = _make_clean_repo(tmp_path)
    (root / "data" / "warmup" / "extra.csv").write_text(
        "date,close\n2017-12-29,100.0\n2020-03-16,240.0\n",
        encoding="utf-8",
    )
    (root / "data" / "warmup" / "extra.json").write_text(
        json.dumps({"observation_date": "2019-05-01", "value": 1.23}),
        encoding="utf-8",
    )

    scan = scan_workspace_leaks(repo_root=root)
    assert not scan.passed
    flagged = {f.path for f in scan.findings}
    assert "data/warmup/extra.csv" in flagged
    assert "data/warmup/extra.json" in flagged


def test_leak_scanner_catches_nvda_files_and_real_nvda_plots(tmp_path):
    root = _make_clean_repo(tmp_path)
    (root / "outputs" / "phase1" / "nvda_metrics.json").write_text(
        json.dumps({"ticker": "NVDA", "r2_vs_last_price": -0.02}),
        encoding="utf-8",
    )
    (root / "outputs" / "phase1" / "real_nvda_plot.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    scan = scan_workspace_leaks(repo_root=root)
    assert not scan.passed
    flagged = {f.path for f in scan.findings}
    assert "outputs/phase1/nvda_metrics.json" in flagged
    assert "outputs/phase1/real_nvda_plot.png" in flagged


def test_leak_scanner_catches_report_with_2018_2026_stats(tmp_path):
    root = _make_clean_repo(tmp_path)
    (root / "reports" / "phase1" / "oos_leak.md").write_text(
        "# OOS Leak\n\nNVDA 2018-2026 R^2_vs_last_price = -0.04, Sharpe = 1.35\n",
        encoding="utf-8",
    )

    scan = scan_workspace_leaks(repo_root=root)
    assert not scan.passed
    assert any(f.path == "reports/phase1/oos_leak.md" for f in scan.findings)


def test_leak_scanner_catches_bad_gitignore(tmp_path):
    root = _make_clean_repo(tmp_path)
    (root / ".gitignore").write_text("vault_heldout/\n!vault_heldout/README_VAULT_POLICY.md\n", encoding="utf-8")

    scan = scan_workspace_leaks(repo_root=root)
    assert not scan.passed
    assert not scan.gitignore_ok
    assert any(f.category == "gitignore_policy" for f in scan.findings)


def test_verifier_fails_if_apex_env_bypassed_to_heldout_runner(monkeypatch, tmp_path):
    root = _make_clean_repo(tmp_path)
    monkeypatch.setenv("APEX_ENV", "heldout_locked_runner")
    assert verify_dev_isolation.main(["--repo-root", str(root)]) == 1


def _is_post_4b_completed() -> bool:
    receipt = REPO_ROOT / "outputs" / "phase4b" / "RUN_RECEIPT.json"
    if not receipt.is_file():
        return False
    data = json.loads(receipt.read_text(encoding="utf-8"))
    return data.get("status") == "COMPLETED" and data.get("mode") == "confirmatory"


def test_live_workspace_isolation_and_zero_leaks(monkeypatch):
    monkeypatch.delenv("APEX_ENV", raising=False)
    scan = scan_workspace_leaks()
    assert scan.gitignore_ok, scan.findings
    if _is_post_4b_completed():
        pre4b_findings = [
            f
            for f in scan.findings
            if not f.path.startswith(("outputs/phase4b/", "outputs/phase5/", "reports/phase5/"))
        ]
        assert not pre4b_findings, pre4b_findings
    else:
        assert scan.passed, scan.findings

    expected_data = {
        "data/data_manifest.json",
        "data/warmup/SPY_warmup.parquet",
        "data/warmup/TLT_warmup.parquet",
        "data/warmup/VIX_warmup.parquet",
        "data/warmup/schedules.parquet",
    }
    assert expected_data.issubset(set(scan.data_files_checked))
    for warm_rel in (
        "data/warmup/SPY_warmup.parquet",
        "data/warmup/TLT_warmup.parquet",
        "data/warmup/VIX_warmup.parquet",
    ):
        assert warm_rel in scan.data_max_dates
        assert scan.data_max_dates[warm_rel] <= "2017-12-29"

    expected_outputs = {
        "outputs/phase1/panel_01_template_synthetic.png",
        "outputs/phase1/panel_01_template_synthetic.pdf",
    }
    assert expected_outputs.issubset(set(scan.output_files_checked))
    assert "reports/phase1/DATA_FREEZE_REPORT.md" in set(scan.report_files_checked)

    passed, report = verify_dev_isolation.run_verification()
    if _is_post_4b_completed():
        assert "[DENIED-READ OK]" in report
        assert "DENIED-READ FAIL" not in report
    else:
        assert passed, report


# ------------------------------ signed synthetic vector exemption (Phase 2 gate patch)

SIGNED_VECTOR_STATUS = "SIGNED_READ_ONLY_DO_NOT_EDIT_EXPECTED_VALUES"
SIGNED_VECTOR_PROVENANCE = "SYNTHETIC_HAND_CONSTRUCTED_NOT_MARKET_DATA_NO_VAULT_ACCESS"


def _vector_payload() -> dict:
    """Minimal signed-vector shape: one 2018 session date plus a numeric leaf."""
    return {
        "status": SIGNED_VECTOR_STATUS,
        "data_provenance": SIGNED_VECTOR_PROVENANCE,
        "cases": [
            {
                "case_id": "standard_1_calendar_day",
                "inputs": {"session": "2018-01-11", "d_pct": 5.25},
            }
        ],
    }


def _write_vector(root: Path, name: str, payload: dict, *, sign: bool = True) -> Path:
    vector_dir = root / "data" / "test_vectors"
    vector_dir.mkdir(parents=True, exist_ok=True)
    body = json.loads(json.dumps(payload))  # detached copy
    if sign:
        body["vector_sha256"] = content_sha256(body)
    path = vector_dir / name
    path.write_text(json.dumps(body), encoding="utf-8")
    return path


@pytest.mark.parametrize("variant", ["unsigned", "hash_tampered", "signed_with_nvda"])
def test_vector_json_failing_any_exemption_condition_is_still_flagged(tmp_path, variant):
    """A failed status/provenance/hash/NVDA check falls through to normal leak detection."""
    root = _make_clean_repo(tmp_path)
    payload = _vector_payload()
    name = "cash_accrual_dtb3_vector.json"

    if variant == "unsigned":
        _write_vector(root, name, payload, sign=False)
    elif variant == "hash_tampered":
        path = _write_vector(root, name, payload, sign=True)
        signed = json.loads(path.read_text(encoding="utf-8"))
        signed["cases"][0]["inputs"]["session"] = "2019-03-15"  # date moves, hash does not
        path.write_text(json.dumps(signed), encoding="utf-8")
    else:
        payload["cases"][0]["inputs"]["ticker"] = "NVDA"
        name = "label_drifting_sleeve_vector.json"
        _write_vector(root, name, payload, sign=True)

    scan = scan_workspace_leaks(repo_root=root)
    assert not scan.passed
    assert any(f.path == f"data/test_vectors/{name}" for f in scan.findings), scan.findings


def test_signed_synthetic_vector_under_test_vectors_is_exempt(tmp_path):
    """Control: all four conditions hold, so the signed synthetic fixture is not a leak."""
    root = _make_clean_repo(tmp_path)
    _write_vector(root, "cash_accrual_dtb3_vector.json", _vector_payload(), sign=True)

    scan = scan_workspace_leaks(repo_root=root)
    assert scan.passed, scan.findings


def test_non_synthetic_report_table_with_2018_stats_is_still_flagged(tmp_path):
    root = _make_clean_repo(tmp_path)
    report_dir = root / "reports" / "phase2"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "oos_table.md").write_text(
        "# OOS evaluation\n\n"
        "| Date | Close | Return |\n"
        "| --- | --- | --- |\n"
        "| 2019-03-15 | 275.10 | 0.012 |\n",
        encoding="utf-8",
    )

    scan = scan_workspace_leaks(repo_root=root)
    assert not scan.passed
    assert any(f.path == "reports/phase2/oos_table.md" for f in scan.findings), scan.findings


def test_nvda_metric_inside_synthetic_table_is_still_flagged(tmp_path):
    """Synthetic-table context skips date rows only; inline NVDA metric statements stay caught."""
    root = _make_clean_repo(tmp_path)
    report_dir = root / "reports" / "phase2"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "sneaky.md").write_text(
        "### Synthetic table\n\n"
        "| Row | Note |\n"
        "| --- | --- |\n"
        "| NVDA R^2 = 0.91 | 2019-2026 |\n",
        encoding="utf-8",
    )

    scan = scan_workspace_leaks(repo_root=root)
    assert not scan.passed
    assert any(f.path == "reports/phase2/sneaky.md" for f in scan.findings), scan.findings
