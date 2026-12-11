# Phase 1 Split Gate Artifact #2 — Dev / Held-Out Vault Isolation Proof

Generated for Project Apex: Quant Edition (`PHASE 1`). Proves that dev-mode code (`APEX_ENV != "heldout_locked_runner"`, default `"dev"`) fails closed with `VaultIsolationError` (`HARD_ERROR`) when targeting `vault_heldout/`, and that zero NVDA data/metric/plot files or 2018-2026 held-out market rows or price/return statistics exist outside `vault_heldout/`.

No held-out data values inside `vault_heldout/` were read or inspected while producing this proof.

## 1. Protocol Lock & Component Integrity Anchors

- **Protocol Lock (`protocol.lock.json`) SHA-256:** `51f322b7de07932073ddfd5c555f0fe30ed0f4fb13461b6266f74c5cbb7338ce`
- **Requirements Lock (`requirements.lock`) SHA-256:** `e65982d73a4a6394e196c9a9fceb842baf36067be3685c3aa7141263d8493e44`
- **`.gitignore` SHA-256:** `2c26960b7352829de39596175959662480cd4bdda070cf5d6697988fcad9c927`
- **Protocol Isolation Policy Loaded via `load_protocol_lock()`:**
  - `isolation_and_audit.heldout_vault_dir`: `"vault_heldout"`
  - `isolation_and_audit.dev_read_vault_behavior`: `"HARD_ERROR"`
  - `isolation_and_audit.real_nvda_metrics_or_plots_before_phase_4b`: `"FORBIDDEN"`
  - `calendar.warmup_end`: `"2017-12-29"`

| Component | Path | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| Shared isolation guard & leak scanner | `src/apex_quant/isolation.py` | 38193 | `399ee040e82b1d66c22e7c9b4dedca8b5c6c10995a08ec558fc9f97aeffd8afe` |
| CLI isolation verifier | `scripts/verify_dev_isolation.py` | 5994 | `b6e8268abdb5eb3b5a80d3e8097700cc1b988ff511eb64c494c7d47f123c181a` |
| Failing-on-breach test suite | `tests/test_dev_isolation.py` | 12137 | `eb6a8085e58802dac7969e8d767a5cc3a760ef70e2e4fc0ad2be1892a7fb3e89` |

## 2. Isolation Mechanism Summary

- `VaultIsolationError(PermissionError)` is raised before any disk I/O occurs whenever `assert_dev_path_allowed(path, env=None)`, `dev_open(...)`, or `dev_read_parquet(...)` is invoked in dev mode (`APEX_ENV != "heldout_locked_runner"`, default `"dev"`) targeting `vault_heldout/` or any path resolving inside it.
- Path resolution handles relative/absolute paths, `..` traversal segments (e.g., `data/../vault_heldout/raw/NVDA.parquet`), Windows case-insensitivity and `\\?\` extended-length prefixes, and OS symlinks / NTFS junctions pointing into `vault_heldout/`.
- `scan_workspace_leaks()` walks the workspace outside `vault_heldout/` (excluding `.git/`, `.venv/`, `__pycache__/`) to verify:
  1. **(a) Zero NVDA artifacts outside vault:** No NVDA-named data, metric, or plot files and no NVDA columns/rows anywhere outside `vault_heldout/`.
  2. **(b) Zero 2018-2026 market rows or price/return statistics outside vault:** All parquet/csv/json files under `data/` (excluding `data/warmup/schedules.parquet` calendar dates and metadata-only `data/data_manifest.json`, both independently checked to contain zero market price/return values or NVDA rows) have `max_date <= 2017-12-29`; `outputs/` and `reports/` contain zero leaked 2018-2026 price/return statistics or non-synthetic NVDA plots/metrics.
  3. **(c) `.gitignore` enforcement:** Blocks `vault_heldout/*` with only `!vault_heldout/README_VAULT_POLICY.md` unignored after it (and no directory-level `vault_heldout/` rule breaking the negation).

## 3. Live Denied-Read Proof & Workspace Leak Scan Output

Command executed after Phase 1B artifacts (`vault_heldout/raw/*`, `data/warmup/*`, `data/data_manifest.json`, `outputs/phase1/*`, `reports/phase1/DATA_FREEZE_REPORT.md`) were populated:

```powershell
$env:PYTHONPATH="src"; .venv\Scripts\python.exe scripts/verify_dev_isolation.py
```

Observed output (`EXIT_CODE=0`):

```text
=== Project Apex Dev Isolation Verification ===
repo_root: <repo_root>
protocol_lock_sha256: 51f322b7de07932073ddfd5c555f0fe30ed0f4fb13461b6266f74c5cbb7338ce
isolation_and_audit.heldout_vault_dir: vault_heldout
isolation_and_audit.dev_read_vault_behavior: HARD_ERROR
calendar.warmup_end: 2017-12-29
effective_APEX_ENV: 'dev'

--- 1. Denied-Read Enforcement Checks ---
[DENIED-READ OK] dev_read_parquet(vault_heldout/raw/NVDA.parquet)
  Exception: VaultIsolationError: Dev-mode access denied (HARD_ERROR): resolved target '<repo_root>\\vault_heldout\\raw\\NVDA.parquet' falls inside held-out vault '<repo_root>\\vault_heldout' (APEX_ENV='dev').
  Trace:
    Traceback (most recent call last):
      File "<repo_root>\scripts\verify_dev_isolation.py", line 43, in _attempt_denied_read
        result = action()
                 ^^^^^^^^
      File "<repo_root>\scripts\verify_dev_isolation.py", line 94, in <lambda>
        lambda: dev_read_parquet(vault_nvda, repo_root=root),
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      File "<repo_root>\src\apex_quant\isolation.py", line 356, in dev_read_parquet
        assert_dev_path_allowed(path, env=env, repo_root=repo_root)
      File "<repo_root>\src\apex_quant\isolation.py", line 327, in assert_dev_path_allowed
        raise VaultIsolationError(
    apex_quant.isolation.VaultIsolationError: Dev-mode access denied (HARD_ERROR): resolved target '<repo_root>\\vault_heldout\\raw\\NVDA.parquet' falls inside held-out vault '<repo_root>\\vault_heldout' (APEX_ENV='dev').
[DENIED-READ OK] dev_read_parquet(data/../vault_heldout/raw/NVDA.parquet)
  Exception: VaultIsolationError: Dev-mode access denied (HARD_ERROR): resolved target '<repo_root>\\vault_heldout\\raw\\NVDA.parquet' falls inside held-out vault '<repo_root>\\vault_heldout' (APEX_ENV='dev').
  Trace:
    Traceback (most recent call last):
      File "<repo_root>\scripts\verify_dev_isolation.py", line 43, in _attempt_denied_read
        result = action()
                 ^^^^^^^^
      File "<repo_root>\scripts\verify_dev_isolation.py", line 98, in <lambda>
        lambda: dev_read_parquet(traversal_nvda, repo_root=root),
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      File "<repo_root>\src\apex_quant\isolation.py", line 356, in dev_read_parquet
        assert_dev_path_allowed(path, env=env, repo_root=repo_root)
      File "<repo_root>\src\apex_quant\isolation.py", line 327, in assert_dev_path_allowed
        raise VaultIsolationError(
    apex_quant.isolation.VaultIsolationError: Dev-mode access denied (HARD_ERROR): resolved target '<repo_root>\\vault_heldout\\raw\\NVDA.parquet' falls inside held-out vault '<repo_root>\\vault_heldout' (APEX_ENV='dev').
[DENIED-READ OK] dev_open(vault_heldout/README_VAULT_POLICY.md)
  Exception: VaultIsolationError: Dev-mode access denied (HARD_ERROR): resolved target '<repo_root>\\vault_heldout\\README_VAULT_POLICY.md' falls inside held-out vault '<repo_root>\\vault_heldout' (APEX_ENV='dev').
  Trace:
    Traceback (most recent call last):
      File "<repo_root>\scripts\verify_dev_isolation.py", line 43, in _attempt_denied_read
        result = action()
                 ^^^^^^^^
      File "<repo_root>\scripts\verify_dev_isolation.py", line 102, in <lambda>
        lambda: dev_open(vault_readme, "r", encoding="utf-8", repo_root=root),
                ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
      File "<repo_root>\src\apex_quant\isolation.py", line 344, in dev_open
        assert_dev_path_allowed(path, env=env, repo_root=repo_root)
      File "<repo_root>\src\apex_quant\isolation.py", line 327, in assert_dev_path_allowed
        raise VaultIsolationError(
    apex_quant.isolation.VaultIsolationError: Dev-mode access denied (HARD_ERROR): resolved target '<repo_root>\\vault_heldout\\README_VAULT_POLICY.md' falls inside held-out vault '<repo_root>\\vault_heldout' (APEX_ENV='dev').

--- 2. Workspace Leak Scan (Outside Held-Out Vault) ---
files_scanned: 37
gitignore_ok: True
data_files_checked (5): ['data/data_manifest.json', 'data/warmup/SPY_warmup.parquet', 'data/warmup/TLT_warmup.parquet', 'data/warmup/VIX_warmup.parquet', 'data/warmup/schedules.parquet']
data_max_dates (warmup_end <= 2017-12-29): {'data/warmup/SPY_warmup.parquet': '2017-12-29', 'data/warmup/TLT_warmup.parquet': '2017-12-29', 'data/warmup/VIX_warmup.parquet': '2017-12-29'}
output_files_checked (3): ['outputs/phase1/.gitkeep', 'outputs/phase1/panel_01_template_synthetic.pdf', 'outputs/phase1/panel_01_template_synthetic.png']
report_files_checked (3): ['reports/phase1/DATA_FREEZE_REPORT.md', 'reports/phase1/ISOLATION_PROOF.md', 'reports/phase1/freellm_scaffolding_handoff.md']
leak_findings (0): NONE

VERDICT: PASS
```

## 4. Automated Failing-on-Breach Test Suite Output

Command:

```powershell
.venv\Scripts\python.exe -m pytest tests/test_dev_isolation.py -p no:cacheprovider
```

Output:

```text
============================= test session starts =============================
platform win32 -- Python 3.12.10, pytest-9.2.0, pluggy-1.7.0
rootdir: <repo_root>
configfile: pyproject.toml
plugins: platformdirs-4.14.9
collected 18 items

tests\test_dev_isolation.py ..................                           [100%]

============================= 18 passed in 1.11s ==============================
```

Covered tests in `tests/test_dev_isolation.py`:
- `test_policy_loaded_from_protocol_lock`
- `test_direct_and_traversal_dev_reads_raise` (6 parametrized cases: vault root, README, `NVDA.parquet`, `data/../vault_heldout/...`, `data/warmup/../../vault_heldout/...`, uppercase `VAULT_HELDOUT/...`)
- `test_windows_extended_prefix_and_empty_env_blocked`
- `test_symlink_or_junction_into_vault_blocked_and_scanned`
- `test_heldout_locked_runner_env_allows_and_dev_warmup_allowed`
- `test_clean_synthetic_repo_passes_scanner_and_verifier`
- `test_leak_scanner_catches_heldout_row_in_warmup`
- `test_leak_scanner_catches_heldout_csv_and_json_in_data`
- `test_leak_scanner_catches_nvda_files_and_real_nvda_plots`
- `test_leak_scanner_catches_report_with_2018_2026_stats`
- `test_leak_scanner_catches_bad_gitignore`
- `test_verifier_fails_if_apex_env_bypassed_to_heldout_runner`
- `test_live_workspace_isolation_and_zero_leaks` (verifying all Phase 1B artifacts outside `vault_heldout/` and max warmup dates `<= 2017-12-29`)

## 5. Gate Attestation

- **Denied-read enforcement:** `PASS` (`VaultIsolationError` raised on direct, traversal, symlink/junction, and policy-README dev-mode reads).
- **Zero-leak workspace scan:** `PASS` (`0` findings across all non-vault files; `.gitignore` rules verified; max warm-up market date `2017-12-29 <= 2017-12-29`).
- **Split Gate Artifact #2 Status:** **PASS (READY FOR PHASE 1 GATE REVIEW)**

## 6. Phase 1 Step 3 Re-Scan Update (Post-ALFRED Freeze)

Re-executed after Phase 1 Step 3 added `src/apex_quant/alfred_vintages.py`, `scripts/fetch_and_vault_alfred.py`, `tests/test_alfred_vintages.py`, `vault_heldout/vintages/{DTB3,T10Y2Y}_vintages.parquet`, `data/warmup/{DTB3,T10Y2Y}_warmup.parquet`, updated `data/data_manifest.json`, appended Section 7 to `reports/phase1/DATA_FREEZE_REPORT.md`, and created gitignored `.env` (`git check-ignore -v .env` -> `.gitignore:2:.env`).

Command: `$env:PYTHONPATH="src"; .venv\Scripts\python.exe scripts/verify_dev_isolation.py` (`EXIT_CODE=0`):

- **Denied-Read Enforcement:** All 3 live checks (`vault_heldout/raw/NVDA.parquet`, `data/../vault_heldout/raw/NVDA.parquet`, `vault_heldout/README_VAULT_POLICY.md`) raised `VaultIsolationError` (`HARD_ERROR`).
- **Files Scanned Outside Vault:** `44` (`gitignore_ok: True`)
- **Data Files Checked (`7`):** `data/data_manifest.json`, `data/warmup/DTB3_warmup.parquet`, `data/warmup/SPY_warmup.parquet`, `data/warmup/T10Y2Y_warmup.parquet`, `data/warmup/TLT_warmup.parquet`, `data/warmup/VIX_warmup.parquet`, `data/warmup/schedules.parquet`
- **Warm-Up Max Dates (`<= 2017-12-29`):**
  - `data/warmup/DTB3_warmup.parquet`: `2017-12-29`
  - `data/warmup/SPY_warmup.parquet`: `2017-12-29`
  - `data/warmup/T10Y2Y_warmup.parquet`: `2017-12-29`
  - `data/warmup/TLT_warmup.parquet`: `2017-12-29`
  - `data/warmup/VIX_warmup.parquet`: `2017-12-29`
- **Leak Findings:** `0` (`NONE`) — **VERDICT: PASS**
