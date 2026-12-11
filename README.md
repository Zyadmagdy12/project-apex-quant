# Project Apex: Quant Edition

> **Confirmatory Verdict:** **ML did not earn promotion under the prespecified criteria.**  
> **Decision:** `SHIP_EWMA` (`shipped_model: QLIKE_Tuned_EWMA`) — *Phase 4B Confirmatory Run (`k=0`, `tau = 8.0%`, `5 bps` one-way, `447` paired 5-day trades / `2,235` daily sessions).*  
> **Phase 6 Blind Audit:** **`PASS`** (`0` blocking discrepancies; anonymous `REF`/`CHAL` digests, 10,000-replicate bootstrap replays across `L in {6, 4, 12}`, ledger/turnover identities, and `RETAIN REF` / `SHIP_EWMA` verdict matched to machine precision — see [phase6_blind_audit.md](reports/phase6/phase6_blind_audit.md)).

---

## 1. Overview

This repository holds a protocol-locked, walk-forward quantitative study testing whether a regularized Gamma-loss Gradient Boosted Tree (`Gamma_Boosted_Tree`) improves 5-day portfolio variance forecasting, `8.0%` volatility-target tracking, and net implementation economics over a causally tuned EWMA benchmark (`QLIKE_Tuned_EWMA`). Everything runs on a drifting 60/40 `SPY`/`TLT` sleeve with ALFRED point-in-time `DTB3` cash accrual from `2018-01-02` through `2026-11-30`.

Short version: the tree model did not clear the bar. Although its net Sharpe stayed positive across tested fee levels, it lost on out-of-sample forecast accuracy, added tracking noise around the volatility target, and generated excess trading churn well past the preset turnover cap.

### Confirmatory Waterfall (`Sleeve QLIKE -> Gross Tracking RMSE -> Net Economics`)

| Gate | Rule (`k=0`, `N=447`, `B=10,000`, `L=6`) | Result | Verdict |
| :--- | :--- | :--- | :--- |
| **1. Sleeve QLIKE** | `ci95_upper(QLIKE_ML - QLIKE_EWMA) < 0.0` | `+0.0518` (`95% CI [-0.0767, +0.2966]`) | **FAIL** |
| **2. Gross Tracking RMSE** | `ci95_upper(RMSE_ML - RMSE_EWMA) < 0.0` | `+0.0057` (`95% CI [-0.0020, +0.0167]`) | **FAIL** |
| **3A. Net Sharpe LCB (5 bps)** | `p05(Sharpe_ML - Sharpe_EWMA) >= -0.10` | `+0.0546` (`p05 = -0.0648`) | **PASS** |
| **3B. Incremental Turnover (5 bps)** | `Ann. Traded$/Mean NAV (ML - EWMA) <= 1.0` | `+1.3693` (`3.789x` vs `2.420x`) | **FAIL** |

- `costs_erased_gross_advantage = false`: ML's gross Sharpe edge (`+0.0605` at `0 bps`) held up across `{0, 2, 5, 10, 20}` bps, so trading fees did not sink it. Promotion failed because the tree model degraded forecast accuracy (Gate 1), widened risk-target tracking error (Gate 2), and exceeded the incremental turnover limit (Gate 3B).

---

## 2. Architecture & Vault Isolation (`dev` vs. `confirmatory`)

- **Frozen Specifications:** [PROJECT_SPEC.md](PROJECT_SPEC.md) and [protocol.lock.json](protocol.lock.json) (`protocol_lock_sha256: 51f322b7de07932073ddfd5c555f0fe30ed0f4fb13461b6266f74c5cbb7338ce`) lock every date boundary, formula, model grid, conformal rank, bootstrap seed, and promotion gate ex ante.
- **Held-Out Vault (`vault_heldout/`):** Gitignored raw market and ALFRED vintage series (`SPY`, `TLT`, `VIX`, `NVDA`, `DTB3`, `T10Y2Y`). Whenever `APEX_ENV != "heldout_locked_runner"`, any disk read inside `vault_heldout/` fails closed with `VaultIsolationError`.
- **Post-4B NVDA Release:** Real `NVDA` Exhibit 0 numbers and charts remained sealed until `outputs/phase4b/RUN_RECEIPT.json` recorded `status: COMPLETED`, `mode: confirmatory`, and `nvda_touched: false`.

---

## 3. Pipeline (`Phases 1–6`)

| Phase | Status | Scope | Key Modules / Scripts | Key Artifacts |
| :---: | :---: | :--- | :--- | :--- |
| **1** | **PASS** | Infrastructure, NYSE calendar, data freeze, vault isolation, synthetic Exhibit 0 | `protocol_loader.py`, `calendar_utils.py`, `isolation.py`, `exhibit0_protocol.py` | [data_manifest.json](data/data_manifest.json), [DATA_FREEZE_REPORT.md](reports/phase1/DATA_FREEZE_REPORT.md), [ISOLATION_PROOF.md](reports/phase1/ISOLATION_PROOF.md), `outputs/phase1/panel_01_template_synthetic.*` |
| **2** | **PASS** | ALFRED `t-2` PIT vintage joins, drifting sleeve labels, post-cost NAV & cash accrual | `alfred_vintages.py`, `accounting.py`, `features.py` | `data/test_vectors/*_vector.json` |
| **3** | **PASS** | Walk-forward models (`QLIKE_Tuned_EWMA`, `Fixed_EWMA_094`, `Direct_HAR_RV`, `Gamma_Boosted_Tree`), conformal defensive sizing, covariance attribution | `models.py`, `conformal.py`, `attribution.py` | `tests/test_phase3_modeling_conformal.py` |
| **4A/4B** | **PASS** (`SHIP_EWMA`) | Blind confirmatory evaluator, 10k block-bootstrap, locked confirmatory execution | `evaluator.py`, [run_phase4b_confirmatory.py](scripts/run_phase4b_confirmatory.py) | `outputs/phase4b/gate_verdict.json`, `RUN_RECEIPT.json`, `waterfall_summary.json` *(gitignored)* |
| **5** | **PASS** | Publication Panels 01–06 (incl. real `NVDA` Exhibit 0 release), final results report, `README.md` | `reporting.py`, [generate_phase5_panels.py](scripts/generate_phase5_panels.py) | `outputs/phase5/panel_01..06.*`, [phase5_final_results.md](reports/phase5/phase5_final_results.md) |
| **6** | **PASS** | Independent blind audit on anonymous `REF`/`CHAL` packets (`RETAIN REF` / `SHIP_EWMA`) | `AUDIT_PACKET_*.parquet` (in `outputs/phase4b/`, gitignored) | [phase6_blind_audit.md](reports/phase6/phase6_blind_audit.md), `outputs/phase4b/AUDIT_PACKET_MANIFEST.json` *(gitignored)* |

---

## 4. Reproduction Commands

```powershell
# 1. Activate environment
.venv\Scripts\activate
$env:PYTHONPATH = "src"

# 2. Run full test suite
.venv\Scripts\python.exe -m pytest -p no:cacheprovider -q

# 3. Regenerate Phase 5 publication panels (01-06, PNG + PDF) from locked Phase 4B outputs
.venv\Scripts\python.exe scripts/generate_phase5_panels.py
```

---

## 5. Phase 5 & Phase 6 Artifact Guide

- **Phase 5 Publication Panels (`outputs/phase5/`):**
  - `panel_01_exhibit0_nvda_regime_overview`: [PNG](outputs/phase5/panel_01_exhibit0_nvda_regime_overview.png) · [PDF](outputs/phase5/panel_01_exhibit0_nvda_regime_overview.pdf) — Real `NVDA` Exhibit 0 release + `SPY`/`TLT`/`VIX`/`DTB3` regime context.
  - `panel_02_gate1_sleeve_qlike_bootstrap`: [PNG](outputs/phase5/panel_02_gate1_sleeve_qlike_bootstrap.png) · [PDF](outputs/phase5/panel_02_gate1_sleeve_qlike_bootstrap.pdf) — 4-model QLIKE, 10,000-replicate paired block-bootstrap (`L=6`, `L in {4,12}`), EWMA $\lambda$ audit.
  - `panel_03_gate2_tracking_rmse_cap_audit`: [PNG](outputs/phase5/panel_03_gate2_tracking_rmse_cap_audit.png) · [PDF](outputs/phase5/panel_03_gate2_tracking_rmse_cap_audit.pdf) — Gross tracking RMSE vs. `8.0%` target, signed bias, 2×2 cap audit, hindsight attainability split.
  - `panel_04_gate3_economics_cost_grid`: [PNG](outputs/phase5/panel_04_gate3_economics_cost_grid.png) · [PDF](outputs/phase5/panel_04_gate3_economics_cost_grid.pdf) — Gate 3 Sharpe LCB & turnover ratio, `{0,2,5,10,20}` bps cost grid, cumulative net NAV.
  - `panel_05_covariance_and_five_phase`: [PNG](outputs/phase5/panel_05_covariance_and_five_phase.png) · [PDF](outputs/phase5/panel_05_covariance_and_five_phase.pdf) — $w^\top \Sigma_t w$ correlation attribution & overlapping 5-phase (`k=0..4`) stability check.
  - `panel_06_conformal_and_fixed_share`: [PNG](outputs/phase5/panel_06_conformal_and_fixed_share.png) · [PDF](outputs/phase5/panel_06_conformal_and_fixed_share.pdf) — Conformal defensive sizing (trade `#106`, `104` scores, rank `95`) & prior-close fixed-share funding breach sensitivity.
- **Phase 5 Final Report:** [phase5_final_results.md](reports/phase5/phase5_final_results.md)
- **Phase 6 Blind Audit Report:** [phase6_blind_audit.md](reports/phase6/phase6_blind_audit.md) (**`PHASE 6 BLIND AUDIT: PASS`**)
- **Phase 6 Anonymous Audit Packets (`outputs/phase4b/`, gitignored):** `AUDIT_PACKET_LEDGER.parquet`, `AUDIT_PACKET_METRICS.parquet`, `AUDIT_PACKET_ENTRY_CLOSES.parquet`, `AUDIT_PACKET_MANIFEST.json` (blinded to `REF` / `CHAL` only).
