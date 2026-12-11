# Project Apex: Quant Edition — Phase 6 Independent Blind Audit Report

> **Audit Verdict:** **`PHASE 6 BLIND AUDIT: PASS`** (`0` blocking discrepancies)  
> **Blind Decision:** **`RETAIN REF`** *(unblinded mapping: `SHIP_EWMA` / `shipped_model: QLIKE_Tuned_EWMA`)*  
> **Locked Headline:** *"ML did not earn promotion under the prespecified criteria."*  
> **Confirmatory Scope:** `phase_k = 0`, `vol_target = 0.08`, `cost_bps = 5.0`, `N = 447` paired 5-day trades (`2,235` daily sessions, `2018-01-04` to `2026-11-24`; entry MOC dates `2018-01-03` to `2026-11-17`), `B = 10,000` non-wrapping paired moving-block bootstrap replicates (`seed = 42`, primary `L = 6`, sensitivities `L in {4, 12}`).

---

## 1. Digest & Blinding Verification

Every file inside the anonymized Phase 6 packet under `outputs/phase4b/` matched `AUDIT_PACKET_MANIFEST.json` and `RUN_RECEIPT.json` bit for bit. No model names or `NVDA` identifiers leaked into schemas, columns, or string labels.

| Artifact / Check | Scope | Expected SHA-256 / Constraint | Verification |
| :--- | :--- | :--- | :---: |
| `AUDIT_PACKET_LEDGER.parquet` | `4,470 × 23` (`2,235` rows × `REF`/`CHAL`) | `52e651d0e036985719911d2428550de682a442b86af639c84be37055f09ad648` | **MATCH** |
| `AUDIT_PACKET_METRICS.parquet` | `894 × 30` (`447` trades × `REF`/`CHAL`) | `b407880ec8d44b63f26cb7998436205119ca948deb4d5e41c75ca1923e1a800b` | **MATCH** |
| `AUDIT_PACKET_ENTRY_CLOSES.parquet` | `447 × 9` (entry MOC closes & `DTB3`) | `4f8e30c4470e738f1e2e4321d06008d99942a0b1c67bf1f3826fa276dc74f2a0` | **MATCH** |
| `AUDIT_PACKET_MANIFEST.json` | Receipt integrity | `7dccdb06db9d49a95984f7b0ecada47b8199cfb46b22c7901bef7e451eff233f` | **MATCH** |
| `bootstrap_draw_indices_L6.npz` (file) | `(10000, 75)` `int32`, range `[0, 441]` | `554223c5834a47a096113d2359353cfddbe957bc0706c8beef3bed7ed05af125` | **MATCH** |
| `bootstrap_draw_indices_L6.npz` (`draw_indices`) | Raw contiguous `int32` bytes | `50ac0282150b30b45411883a56ccd08fb773a6499ae75ca4a60bf9ca9f08a019` | **MATCH** |
| `bootstrap_draw_indices_L4.npz` (file) | `(10000, 112)` `int32`, range `[0, 443]` | `0b62416237c8eaea8d0d673b11bb2ed8af0b0bd3ce241ffea4d2e65f6dcd8384` | **MATCH** |
| `bootstrap_draw_indices_L4.npz` (`draw_indices`) | Raw contiguous `int32` bytes | `2af7e4470397f21864ccadb2f29f6140d02ac02fdfd82653649bbb8ad437ca28` | **MATCH** |
| `bootstrap_draw_indices_L12.npz` (file) | `(10000, 38)` `int32`, range `[0, 435]` | `f368e4ea3e857e40e50111ffca5e9e7d4dcc24c7b30e9a606d6db8503fa81c42` | **MATCH** |
| `bootstrap_draw_indices_L12.npz` (`draw_indices`) | Raw contiguous `int32` bytes | `df0bc6e2ca48ea66e7d181e0356720f57c0d813a7b5924f5acc925bdf742cc45` | **MATCH** |
| `gate_verdict.json` (file) | Receipt integrity | `cf8f53c444429cd23d9623f4cc6e8eb1cf486117721a6d79ca6651ad9cd563bd` | **MATCH** |
| `gate_verdict.json` (`verdict_sha256`) | Canonical sorted-key JSON digest | `fe08f0317714427d8d5c0b8f9f404657529e4da2d8ea2f666299158829914828` | **MATCH** |
| `waterfall_summary.json` (file) | Receipt integrity | `d96b1950b7231a78dbeccea9f55dc1332cea767fd98f16299d9a27095c28afac` | **MATCH** |
| Blinding & Pairing Audit | `anonymous_id` set, column names, labels | Only `{"REF", "CHAL"}`; identical `447` `trade_num`, `entry_moc_date`, and `y_t`; zero model-name or `NVDA` tokens | **PASS** |

---

## 2. Recomputed Point Estimates & 10,000-Replicate Bootstrap CIs (`L in {6, 4, 12}`)

Recomputing point metrics and 10,000-replicate paired moving-block bootstrap distributions directly from `AUDIT_PACKET_METRICS.parquet`, `AUDIT_PACKET_LEDGER.parquet`, and `bootstrap_draw_indices_L{6,4,12}.npz` reproduced `waterfall_summary.json` and `gate_verdict.json` to IEEE-754 machine precision.

### 2.1 Confirmatory Point Estimates (`k = 0`, `tau = 0.08`, `5 bps`)

| Metric | `REF` | `CHAL` | Paired Diff (`CHAL - REF`) | Max Abs Error vs. Phase 4B |
| :--- | ---: | ---: | ---: | ---: |
| **Sleeve QLIKE** (`N = 447`, $\varepsilon = 10^{-12}$) | `-7.244725` | `-7.192908` | `+0.051817` | `0.000e+00` |
| **Gross Tracking RMSE** (`N = 447`, $\tau = 0.08$) | `0.039594` | `0.045338` | `+0.005744` | `0.000e+00` |
| **Net Excess Sharpe** (`2,235` daily sessions, `5 bps`) | `0.324658` | `0.379223` | `+0.054565` | `5.551e-17` |
| **Annualized ETF Turnover Ratio** (`5 bps`) | `2.419767` | `3.789111` | `+1.369344` | `0.000e+00` |

### 2.2 Bootstrap Replays Across Block Lengths (`B = 10,000`, `seed = 42`, non-wrapping, truncated to `447` periods)

| Metric (`CHAL - REF`) | Block Length | Boot Mean | Boot Std | Median (`p50`) | `p05` | 95% CI `[p2.5, p97.5]` | Max Abs Error vs. Phase 4B |
| :--- | :---: | ---: | ---: | ---: | ---: | :--- | ---: |
| **Sleeve QLIKE Diff** | **`L = 6` (Primary)** | `+0.058610` | `0.102903` | `+0.047490` | `-0.067700` | `[-0.076735, +0.296615]` | `9.506e-16` |
| **Sleeve QLIKE Diff** | `L = 4` | `+0.056997` | `0.099509` | `+0.045087` | `-0.069653` | `[-0.080826, +0.288688]` | `5.967e-16` |
| **Sleeve QLIKE Diff** | `L = 12` | `+0.059930` | `0.101635` | `+0.051079` | `-0.065511` | `[-0.073662, +0.288466]` | `1.249e-15` |
| **Gross Tracking RMSE Diff** | **`L = 6` (Primary)** | `+0.005464` | `0.005372` | `+0.005613` | `-0.001691` | `[-0.002029, +0.016675]` | `0.000e+00` |
| **Gross Tracking RMSE Diff** | `L = 4` | `+0.005428` | `0.005197` | `+0.005415` | `-0.001774` | `[-0.002201, +0.016183]` | `0.000e+00` |
| **Gross Tracking RMSE Diff** | `L = 12` | `+0.005567` | `0.005426` | `+0.005899` | `-0.001580` | `[-0.001919, +0.016424]` | `0.000e+00` |
| **Net Excess Sharpe Diff (`5 bps`)** | **`L = 6` (Primary)** | `+0.056860` | `0.073360` | `+0.056875` | **`-0.064794`** | `[-0.086983, +0.197438]` | `1.110e-16` |
| **Net Excess Sharpe Diff (`5 bps`)** | `L = 4` | `+0.059762` | `0.078894` | `+0.059876` | `-0.068819` | `[-0.092767, +0.215234]` | `1.110e-16` |
| **Net Excess Sharpe Diff (`5 bps`)** | `L = 12` | `+0.058332` | `0.068848` | `+0.057479` | `-0.055189` | `[-0.075428, +0.194998]` | `1.665e-16` |

---

## 3. Turnover, Cash-Flow & Ledger Reconciliation Summary

Cross-checking `AUDIT_PACKET_LEDGER.parquet` (`2,235` daily rows per strategy), `AUDIT_PACKET_METRICS.parquet` (`447` trade rows per strategy), and `AUDIT_PACKET_ENTRY_CLOSES.parquet` (`447` entry MOC close rows) verified every daily balance-sheet, return-chain, and trade-cost identity down to machine precision:

| Reconciliation Check | `REF` | `CHAL` | Status |
| :--- | :--- | :--- | :---: |
| **Initial NAV (`N_pre[0]`) -> Ending NAV** | `$100,000.00` -> `$157,262.04` | `$100,000.00` -> `$167,447.52` | **PASS** |
| **Total Traded Dollars (`ledger` vs. `metrics`)** | `$2,746,455.82` (`diff = 0.000e+00`) | `$4,506,899.42` (`diff = 0.000e+00`) | **PASS** |
| **Total Cost Dollars (`5 bps * traded`, `ledger` vs. `metrics`)** | `$1,373.23` (`max_err = 0.000e+00`, `m_diff = 2.274e-13`) | `$2,253.45` (`max_err = 0.000e+00`, `m_diff = 0.000e+00`) | **PASS** |
| **Mean Daily NAV & Ann. Turnover Ratio** | `$127,974.10` / `2.419767x` (`wf_err = 0.000e+00`) | `$134,110.75` / `3.789111x` (`wf_err = 0.000e+00`) | **PASS** |
| **Daily Balance Sheet (`spy_value + tlt_value + cash == nav`)** | `max_err = 0.000e+00` | `max_err = 0.000e+00` | **PASS** |
| **Daily Net Return Chain (`nav_t / nav_{t-1} - 1 == net_return`)** | `max_err = 0.000e+00` | `max_err = 0.000e+00` | **PASS** |
| **Ledger vs. Metrics Daily Arrays (`net_return`, `cash_growth`)** | `max_err = 0.000e+00` | `max_err = 0.000e+00` | **PASS** |
| **Entry MOC Rebalance (`N_post == N_pre - cost_dollars`)** | `max_err = 2.910e-11` | `max_err = 5.821e-11` | **PASS** |
| **Entry MOC Share-Change Turnover Reconstruction (with `hold_day=1` in-kind dist adjustment)** | `max_err = 1.819e-11` | `max_err = 1.819e-11` | **PASS** |
| **Entry MOC Target Weights (`60% a_t` SPY / `40% a_t` TLT of `N_post`)** | `max_err = 1.110e-16` / `1.110e-16` | `max_err = 1.110e-16` / `5.551e-17` | **PASS** |
| **Allocation Sizing Formula (`a_t = min(1, 0.08 / sqrt((252/5)*h_t))`)** | `max_err = 0.000e+00` | `max_err = 0.000e+00` | **PASS** |
| **Period Realized Vol (`vol_i = sqrt((252/5) * sum(gross_r_d^2))`)** | `max_err = 0.000e+00` | `max_err = 0.000e+00` | **PASS** |
| **Non-Rebalance Session Turnover & Cost (`hold_day in {2,3,4,5}`)** | `0.000e+00` / `0.000e+00` | `0.000e+00` / `0.000e+00` | **PASS** |

---

## 4. Blind Gate Evaluation Table

Applying the locked promotion rules strictly to the blinded `REF` and `CHAL` packets reproduces the Phase 4B verdict without exception across every block length:

| Gate | Prespecified Promotion Rule | Recomputed Value (`L = 6`) | Sensitivity Stability (`L = 4`, `L = 12`) | Threshold | Blind Gate Verdict |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **Gate 1: Forecast Accuracy** | `ci95_upper(QLIKE_CHAL - QLIKE_REF) < 0.0` | `+0.296615` *(point `+0.051817`)* | `L=4`: `+0.288688` (FAIL); `L=12`: `+0.288466` (FAIL) | `< 0.0` | **FAIL** |
| **Gate 2: Risk-Target Tracking** | `ci95_upper(RMSE_CHAL - RMSE_REF) < 0.0` | `+0.016675` *(point `+0.005744`)* | `L=4`: `+0.016183` (FAIL); `L=12`: `+0.016424` (FAIL) | `< 0.0` | **FAIL** |
| **Gate 3A: Net Excess Sharpe LCB** | `p05(Sharpe_CHAL - Sharpe_REF) >= -0.10` (`5 bps`) | `-0.064794` *(point `+0.054565`)* | `L=4`: `-0.068819` (PASS); `L=12`: `-0.055189` (PASS) | `>= -0.10` | **PASS** |
| **Gate 3B: Incremental Turnover** | `Ann. Traded$/Mean NAV (CHAL - REF) <= 1.0` (`5 bps`) | `+1.369344` (`3.7891x` vs. `2.4198x`) | Deterministic ledger ratio (invariant to `L`) | `<= 1.0` | **FAIL** |
| **Composite Gate 3** | `Gate 3A AND Gate 3B` | `TRUE AND FALSE` | `FALSE` across all `L` | `PASS` | **FAIL** |
| **Final Blind Decision** | `Promote CHAL iff Gate 1 AND Gate 2 AND Gate 3` | **`RETAIN REF`** | **`RETAIN REF`** across all `L` | All 3 PASS | **`RETAIN REF` (`SHIP_EWMA`)** |

---

## 5. Non-Blocking Notes

1. **Ledger Rebalance Date Convention & `hold_day = 1` Ex-Dividend Adjustment:** In `AUDIT_PACKET_LEDGER.parquet`, `rebalance_occurred == True`, `turnover_dollars`, and `cost_dollars` appear on `hold_day = 1` (the session right after `entry_moc_date`), while entry MOC closes sit in `AUDIT_PACKET_ENTRY_CLOSES.parquet`. Across the `447` trades, `29` trades hit an ex-dividend event on `hold_day = 1`; backing out the protocol in-kind reinvestment factor `Close_entry / (Close_entry - Dist_h1)` restores exact entry-MOC share counts, target weights (`max_err <= 1.11e-16`), and traded dollars (`max_err = 1.82e-11`).
2. **Floating-Point Rounding Floor:** Differences between blind recomputation and locked Phase 4B JSON outputs sit strictly at floating-point rounding limits (`<= 1.25e-15` for dimensionless ratios and bootstraps; `<= 5.82e-11` on `$10^5`-scale NAV dollar balances), leaving zero blocking discrepancies.
3. **Vault & Data-Hygiene Scope:** Held-out market data (`vault_heldout/`) and Phase 4B binary artifacts (`outputs/phase4b/`, including the anonymous parquet packets and `.npz` bootstrap arrays) remain strictly gitignored under `.gitignore`, so this report exposes aggregate verification figures only.
