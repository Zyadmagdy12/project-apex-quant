# Project Apex: Quant Edition

<p align="left">
  <img src="https://img.shields.io/badge/Confirmatory_Verdict-SHIP__EWMA-1f6feb?style=flat-square" alt="Confirmatory Verdict: SHIP_EWMA" />
  <img src="https://img.shields.io/badge/Phase_6_Blind_Audit-PASS_(0_discrepancies)-238636?style=flat-square" alt="Phase 6 Blind Audit: PASS" />
  <img src="https://img.shields.io/badge/Tests-265_passing-238636?style=flat-square" alt="Tests: 265 passing" />
  <img src="https://img.shields.io/badge/Protocol-SHA--256_Locked-6e7681?style=flat-square" alt="Protocol: SHA-256 Locked" />
  <img src="https://img.shields.io/badge/Python-3.12-3776ab?style=flat-square" alt="Python 3.12" />
</p>

> [!IMPORTANT]
> **Locked Confirmatory Verdict:** **ML did not earn promotion under the prespecified criteria.**  
> **Decision:** `SHIP_EWMA` (`shipped_model: QLIKE_Tuned_EWMA`) — *Phase 4B Confirmatory Run (`k=0`, `tau = 8.0%`, `5 bps` one-way, `447` paired 5-day trades / `2,235` daily sessions).*  
> **Phase 6 Blind Audit:** **`PASS`** (`0` blocking discrepancies; anonymous `REF`/`CHAL` digests, 10,000-replicate bootstrap replays across `L in {6, 4, 12}`, ledger/turnover identities, and `RETAIN REF` / `SHIP_EWMA` verdict matched to machine precision — see [phase6_blind_audit.md](reports/phase6/phase6_blind_audit.md)).

---

## Why This Project Exists

Most public finance ML repositories only show the backtest where the tree model wins. This study was built to make cherry-picking impossible.

Every date boundary, formula, hyperparameter grid, conformal rank, bootstrap seed, and promotion threshold was frozen ex ante in [PROJECT_SPEC.md](PROJECT_SPEC.md) and [protocol.lock.json](protocol.lock.json). All `2018–2026` market and ALFRED macro vintage data sat inside a hard-isolated vault (`vault_heldout/`) until a single locked confirmatory run tested a regularized Gamma-loss Gradient Boosted Tree (`Gamma_Boosted_Tree`) against a causally tuned EWMA benchmark (`QLIKE_Tuned_EWMA`) on a drifting 60/40 `SPY`/`TLT` sleeve with point-in-time `DTB3` cash accrual (`2018-01-02` through `2026-11-30`).

The tree challenger lost cleanly. It kept a positive net Sharpe spread even at `20 bps` one-way, yet failed promotion because it degraded out-of-sample variance accuracy, added tracking noise around the `8.0%` risk target, and generated excess trading churn well past the preset turnover cap.

---

## 1. Confirmatory Waterfall (`Sleeve QLIKE -> Gross Tracking RMSE -> Net Economics`)

Promotion required `Gamma_Boosted_Tree` to clear all three gates in strict order. Clearing Gate 3A alone was never enough.

| Gate | Prespecified Rule (`k=0`, `N=447`, `B=10,000`, `L=6`) | Point Estimate | 95% Block-Bootstrap CI | Verdict |
| :--- | :--- | ---: | :--- | :---: |
| **1. Sleeve QLIKE** | `ci95_upper(QLIKE_ML - QLIKE_EWMA) < 0.0` | `+0.0518` | `[-0.0767, +0.2966]` | **FAIL** |
| **2. Gross Tracking RMSE** | `ci95_upper(RMSE_ML - RMSE_EWMA) < 0.0` | `+0.0057` | `[-0.0020, +0.0167]` | **FAIL** |
| **3A. Net Sharpe LCB (5 bps)** | `p05(Sharpe_ML - Sharpe_EWMA) >= -0.10` | `+0.0546` | `p05 = -0.0648` | **PASS** |
| **3B. Incremental Turnover (5 bps)** | `Ann. Traded$/Mean NAV (ML - EWMA) <= 1.0` | `+1.3693` | `3.789x` vs `2.420x` | **FAIL** |

- **No fee excuse (`costs_erased_gross_advantage = false`):** ML's gross Sharpe edge (`+0.0605` at `0 bps`) stayed positive across `{0, 2, 5, 10, 20}` bps. Transaction fees did not defeat ML—noisier variance forecasts (Gate 1), wider volatility-target error (Gate 2), and excessive rebalancing churn (Gate 3B) did.
- **Simpler baselines beat ML too:** Both `Direct_HAR_RV` (`-7.3218`) and `Fixed_EWMA_094` (`-7.2905`) recorded lower (better) mean sleeve QLIKE than `Gamma_Boosted_Tree` (`-7.1929`).
- **Zero sign reversals across phases:** Repeating the comparison across all five overlapping execution offsets (`k in {0, 1, 2, 3, 4}`) produced the exact same directional signs on every gate metric.

![Gate 3 Net Economics, Cost Sensitivity Grid, and Cumulative Net NAV](outputs/phase5/panel_04_gate3_economics_cost_grid.png)
*Panel 04 — Net Sharpe lower-confidence bound, incremental turnover breach (`3.789x` vs `2.420x`), `{0, 2, 5, 10, 20}` bps cost grid, and cumulative net NAV (`2018–2026`).*

---

## 2. Hard Vault Isolation & Confirmatory Architecture

```mermaid
flowchart LR
    A["Frozen Contract<br/>PROJECT_SPEC.md + protocol.lock.json<br/>(SHA-256 Verified)"] --> B["Dev Mode (Phases 1-4A)<br/>Warmup <= 2017-12-29 + Synthetic Fixtures"]
    V[("Held-Out Vault<br/>vault_heldout/ (Gitignored)<br/>2018-2026 SPY, TLT, VIX, NVDA, ALFRED")] -. "Dev Read -> VaultIsolationError" .-x B
    B --> C["Phase 4B Locked Runner<br/>Single Confirmatory Pass (nvda_touched: false)"]
    V --> C
    C --> D["Signed Receipts & Gates<br/>gate_verdict.json + 10k Block Bootstrap"]
    D --> E["Phase 6 Blind Audit<br/>Anonymous REF / CHAL Packets -> PASS"]
    D --> F["Phase 5 Publication<br/>Panels 01-06 + Post-4B NVDA Release"]
```

- **Frozen Specifications:** [PROJECT_SPEC.md](PROJECT_SPEC.md) and [protocol.lock.json](protocol.lock.json) (`protocol_lock_sha256: 51f322b7de07932073ddfd5c555f0fe30ed0f4fb13461b6266f74c5cbb7338ce`) lock every date, formula, grid, conformal rank, bootstrap seed, and gate ex ante.
- **Fail-Closed Vault (`vault_heldout/`):** Gitignored raw market and ALFRED vintage tables (`SPY`, `TLT`, `VIX`, `NVDA`, `DTB3`, `T10Y2Y`). Whenever `APEX_ENV != "heldout_locked_runner"`, any read inside `vault_heldout/` raises `VaultIsolationError` before disk I/O occurs (see [ISOLATION_PROOF.md](reports/phase1/ISOLATION_PROOF.md)).
- **Post-4B `NVDA` Release:** Real `NVDA` Exhibit 0 metrics and plots remained sealed until `outputs/phase4b/RUN_RECEIPT.json` logged `status: COMPLETED`, `mode: confirmatory`, and `nvda_touched: false`.

---

## 3. Publication Panels (`outputs/phase5/`)

### Gate 1 — Forecast Accuracy & 10,000-Replicate Block Bootstrap
`Gamma_Boosted_Tree` trailed `QLIKE_Tuned_EWMA`, `Fixed_EWMA_094`, and `Direct_HAR_RV` across `L in {6, 4, 12}` ([PNG](outputs/phase5/panel_02_gate1_sleeve_qlike_bootstrap.png) · [PDF](outputs/phase5/panel_02_gate1_sleeve_qlike_bootstrap.pdf)).

![Gate 1 Sleeve QLIKE and Paired Block Bootstrap](outputs/phase5/panel_02_gate1_sleeve_qlike_bootstrap.png)

### Gate 2 — Gross Tracking RMSE & 2×2 Leverage-Cap Audit
When neither model hit the `1.0x` allocation cap (`286` trades), ML tracking RMSE jumped to `4.90%` versus EWMA's `3.88%` ([PNG](outputs/phase5/panel_03_gate2_tracking_rmse_cap_audit.png) · [PDF](outputs/phase5/panel_03_gate2_tracking_rmse_cap_audit.pdf)).

![Gate 2 Gross Tracking RMSE and Cap Audit](outputs/phase5/panel_03_gate2_tracking_rmse_cap_audit.png)

<details>
<summary><strong>View Additional Panels: Panel 01 (Real NVDA Exhibit 0), Panel 05 (Covariance Attribution & 5-Phase Stability), Panel 06 (Conformal & Fixed-Share)</strong></summary>

#### Panel 01 — Real `NVDA` Exhibit 0 Release & Market Regime Overview
Demonstrates why tree models fail to extrapolate at running record highs (`100.00%` pullback predictions on `329` record-high events) alongside `SPY`/`TLT`/`VIX`/`DTB3` regime context ([PNG](outputs/phase5/panel_01_exhibit0_nvda_regime_overview.png) · [PDF](outputs/phase5/panel_01_exhibit0_nvda_regime_overview.pdf)).

![Panel 01 Real NVDA Exhibit 0 and Regime Overview](outputs/phase5/panel_01_exhibit0_nvda_regime_overview.png)

#### Panel 05 — Covariance Attribution ($w^\top \Sigma_t w$) & Five-Phase Stability (`k=0..4`)
Replacing expanding correlation with a 63-day rolling correlation window captures almost the entire direct sleeve EWMA gain during the 2022 stock-bond regime flip ([PNG](outputs/phase5/panel_05_covariance_and_five_phase.png) · [PDF](outputs/phase5/panel_05_covariance_and_five_phase.pdf)).

![Panel 05 Covariance Attribution and Five-Phase Stability](outputs/phase5/panel_05_covariance_and_five_phase.png)

#### Panel 06 — Conformal Defensive Sizing & Prior-Close Fixed-Share Sensitivity
Rolling `104`-score one-sided conformal scaling (rank `95`, active from trade `#106`) plus funding-breach sensitivity under prior-close fixed-share execution ([PNG](outputs/phase5/panel_06_conformal_and_fixed_share.png) · [PDF](outputs/phase5/panel_06_conformal_and_fixed_share.pdf)).

![Panel 06 Conformal Defensive Sizing and Fixed-Share Sensitivity](outputs/phase5/panel_06_conformal_and_fixed_share.png)

</details>

---

## 4. Pipeline & Verification Summary (`Phases 1–6`)

| Phase | Status | Scope | Core Code | Primary Artifacts |
| :---: | :---: | :--- | :--- | :--- |
| **1** | **PASS** | NYSE calendar, data freeze, vault isolation, synthetic Exhibit 0 | `protocol_loader.py`, `calendar_utils.py`, `isolation.py`, `exhibit0_protocol.py` | [data_manifest.json](data/data_manifest.json), [DATA_FREEZE_REPORT.md](reports/phase1/DATA_FREEZE_REPORT.md), [ISOLATION_PROOF.md](reports/phase1/ISOLATION_PROOF.md) |
| **2** | **PASS** | ALFRED `t-2` PIT vintages, drifting sleeve labels, post-cost NAV fixed-point solver, `DTB3` cash accrual | `alfred_vintages.py`, `accounting.py`, `features.py` | `data/test_vectors/*_vector.json` |
| **3** | **PASS** | Walk-forward models (`QLIKE_Tuned_EWMA`, `Fixed_EWMA_094`, `Direct_HAR_RV`, `Gamma_Boosted_Tree`), conformal sizing, covariance attribution | `models.py`, `conformal.py`, `attribution.py` | `tests/test_phase3_modeling_conformal.py` |
| **4A/4B** | **PASS** (`SHIP_EWMA`) | Blind confirmatory evaluator, 10k moving-block bootstrap, locked confirmatory run | `evaluator.py`, [run_phase4b_confirmatory.py](scripts/run_phase4b_confirmatory.py) | `outputs/phase4b/gate_verdict.json`, `RUN_RECEIPT.json`, `waterfall_summary.json` *(gitignored)* |
| **5** | **PASS** | Publication Panels 01–06 (incl. post-4B `NVDA` unlock), final results report | `reporting.py`, [generate_phase5_panels.py](scripts/generate_phase5_panels.py) | `outputs/phase5/panel_01..06.*`, [phase5_final_results.md](reports/phase5/phase5_final_results.md) |
| **6** | **PASS** | Independent clean-room blind audit on anonymized `REF`/`CHAL` packets (`RETAIN REF` / `SHIP_EWMA`) | `AUDIT_PACKET_*.parquet` *(gitignored)* | [phase6_blind_audit.md](reports/phase6/phase6_blind_audit.md) |

---

## 5. Quickstart & Reproduction

```powershell
# 1. Create and activate environment (or activate existing .venv)
.venv\Scripts\activate
$env:PYTHONPATH = "src"

# 2. Run the full 265-test verification suite (isolation, signed accounting vectors, purged CV, evaluator, reporting)
.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q

# 3. Regenerate Phase 5 publication panels (01-06, PNG + PDF) from locked Phase 4B outputs
.venv\Scripts\python.exe scripts/generate_phase5_panels.py
```

---

## 6. Reports & Repository Map

- **Research Contract:** [PROJECT_SPEC.md](PROJECT_SPEC.md) · [protocol.lock.json](protocol.lock.json)
- **Final Results Report:** [phase5_final_results.md](reports/phase5/phase5_final_results.md)
- **Independent Blind Audit:** [phase6_blind_audit.md](reports/phase6/phase6_blind_audit.md) (**`PHASE 6 BLIND AUDIT: PASS`**)
- **Data Custody & Isolation Proofs:** [DATA_FREEZE_REPORT.md](reports/phase1/DATA_FREEZE_REPORT.md) · [ISOLATION_PROOF.md](reports/phase1/ISOLATION_PROOF.md)
- **Core Package:** `src/apex_quant/` (`accounting.py`, `alfred_vintages.py`, `attribution.py`, `calendar_utils.py`, `conformal.py`, `evaluator.py`, `exhibit0_protocol.py`, `features.py`, `isolation.py`, `manifest.py`, `models.py`, `protocol_loader.py`, `reporting.py`, `schemas.py`)
- **Test Suite (`265` tests):** `tests/` (signed accounting vectors, zero-leakage mutation tests, vault isolation, purged/embargoed CV, evaluator gates, reporting anti-spin guards)
- **Gitignored Local Custody:** `vault_heldout/` (policy only in [README_VAULT_POLICY.md](vault_heldout/README_VAULT_POLICY.md)) and `outputs/phase4b/` (`AUDIT_PACKET_*.parquet`, `AUDIT_PACKET_MANIFEST.json`, `gate_verdict.json`, `RUN_RECEIPT.json`).
