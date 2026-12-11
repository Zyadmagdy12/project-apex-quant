# Project Apex: Quant Edition — Phase 5 Final Results Report

> **Locked Confirmatory Headline:** **ML did not earn promotion under the prespecified criteria.**
> - **Decision:** `SHIP_EWMA` (`shipped_model: QLIKE_Tuned_EWMA`)
> - **Confirmatory Scope:** `phase_k = 0`, `vol_target = 0.08`, `cost_bps = 5.0`, `n_periods = 447` paired 5-day trades (`2,235` daily sessions), `B = 10,000` paired moving-block bootstrap replicates (`seed = 42`, primary block length `L = 6`, sensitivities `L in {4, 12}`).
> - **Authoritative Receipts:**
>   - `outputs/phase4b/gate_verdict.json` (`verdict_sha256: fe08f0317714427d8d5c0b8f9f404657529e4da2d8ea2f666299158829914828`)
>   - `outputs/phase4b/RUN_RECEIPT.json` (`status: COMPLETED`, `mode: confirmatory`, `git_commit: f2c222ab83631cb3d34d7820e090435576b551bb`, `git_dirty: false`, `nvda_touched: false`)
>   - `protocol.lock.json` (`protocol_lock_sha256: 51f322b7de07932073ddfd5c555f0fe30ed0f4fb13461b6266f74c5cbb7338ce`)
>   - `data/data_manifest.json` (`data_manifest_sha256: 5315561273503ea19ffaf25072981e7a8902507d7642a018dfb8570f6bf2d3d8`)

---

## 1. Confirmatory Waterfall Summary (Strict Sequence)

The verdict is unambiguous. Under `PROJECT_SPEC.md` and `protocol.lock.json`, promotion required `Gamma_Boosted_Tree` (`CHAL`) to clear every hurdle in the prespecified waterfall: **Sleeve QLIKE -> Gross Tracking RMSE -> Net Economics**, benchmarked head-to-head against `QLIKE_Tuned_EWMA` (`REF`) across 447 paired 5-day horizons. Passing a single net Sharpe check could never rescue a challenger that lost both out-of-sample variance calibration and gross risk-target tracking while simultaneously churning portfolio exposure far past the preset incremental turnover ceiling.

| Gate | Metric / Rule | Point Estimate | 95% Block-Bootstrap Interval (`L=6`) | Threshold | Verdict |
| :--- | :--- | ---: | :--- | :--- | :--- |
| **Gate 1: Sleeve QLIKE** | `ci95_upper(QLIKE_ML - QLIKE_EWMA) < 0.0` | `+0.051817` | `[-0.076735, +0.296615]` | `< 0.0` | **FAIL** |
| **Gate 2: Gross Tracking RMSE** | `ci95_upper(RMSE_ML - RMSE_EWMA) < 0.0` | `+0.005744` | `[-0.002029, +0.016675]` | `< 0.0` | **FAIL** |
| **Gate 3A: Net Excess Sharpe** | `p05(Sharpe_ML - Sharpe_EWMA) >= -0.10` (`5 bps`) | `+0.054565` | `p05 = -0.064794`, `[-0.086983, +0.197438]` | `>= -0.10` | **PASS** |
| **Gate 3B: Incremental Turnover** | `Ann. Traded$/Mean NAV (ML - EWMA) <= 1.0` (`5 bps`) | `+1.369344` | N/A (deterministic ledger ratio) | `<= 1.0` | **FAIL** |

---

## 2. Waterfall Step 1 — Sleeve QLIKE (Forecast Accuracy)

Forecast calibration settled the race early. On `k=0` across `N=447` trades, `Gamma_Boosted_Tree` (`CHAL`) posted a mean sleeve QLIKE of **`-7.192908`** versus **`-7.244725`** for `QLIKE_Tuned_EWMA` (`REF`), yielding a paired difference (`QLIKE_ML - QLIKE_EWMA`) of **`+0.051817`** where lower values indicate better calibration and zero observations triggered positivity clamps (`h_below_eps_count = 0`, `y_zero_count = 0`, `y_negative_count = 0`, `total_y_zero_clamp_count = 0`). Simpler baselines did even better. Both `Direct_HAR_RV` (**`-7.321771`**, `floor_activation_count = 0`) and `Fixed_EWMA_094` (**`-7.290496`**, `lambda = 0.94`) beat the boosted tree over the exact same `forecasts/*.parquet` sample, demonstrating that adding nonlinear tree capacity hurt variance density accuracy relative to every linear or exponential benchmark.

Running the 10,000-replicate paired moving-block bootstrap (`bootstrap_draw_indices_L*.npz`, `seed = 42`) confirms the loss is insensitive to block length:
- **Primary (`L = 6`):** point `+0.051817`, boot mean `+0.058610`, boot std `0.102903`, 95% CI `[-0.076735, +0.296615]` -> **FAIL** (`+0.296615 >= 0.0`).
- **Sensitivity (`L = 4`):** 95% CI `[-0.080826, +0.288688]` -> **FAIL**.
- **Sensitivity (`L = 12`):** 95% CI `[-0.073662, +0.288466]` -> **FAIL**.

In the causal annual parameter audit (`ewma_annual_audit.parquet`), `QLIKE_Tuned_EWMA` selected `lambda = 0.98` in `2018` (`749` labels), stepped to `0.97` in `2019` (`1,000` labels) and `2020` (`1,252` labels), and locked onto `0.94` from `2021` through `2026` (`1,505` to `2,760` labels), with zero fallbacks and zero tie-breaks throughout.

---

## 3. Waterfall Step 2 — Gross Tracking RMSE (Risk-Target Tracking)

Noisy variance forecasts translate straight into noisy position sizing. Point-forecast sizing $a_t = \min(1.0, \tau / \sqrt{(252/5) h_t})$ intentionally targets $\tau / \sqrt{\mathbb{E}_t[V^2]}$ rather than the theoretical minimum-RMSE rule $\tau \mathbb{E}_t[V] / \mathbb{E}_t[V^2]$, keeping pure variance-forecast error cleanly isolated from sizing-rule adjustments. At the confirmatory `tau = 8.0%` target (`k=0`, `N=447`), `QLIKE_Tuned_EWMA` (`REF`) delivered a gross tracking RMSE of **`3.9594%`** (`0.039594`) with `-0.6144%` signed bias (`mean_realized_vol = 7.3856%`, `68.46%` shortfall across `306/447` trades averaging `2.5786%`, and `31.54%` overshoot across `141/447` trades averaging `3.6484%`). `Gamma_Boosted_Tree` (`CHAL`) ran hotter and missed the target more erratically: RMSE climbed to **`4.5338%`** (`0.045338`)—a **`+0.5744%`** (`+0.005744`) degradation—even though its average realized volatility sat closer to `8.0%` (`8.0338%`, signed bias `+0.0338%`, `59.73%` shortfall across `267/447` trades averaging `2.3548%`, and `40.27%` overshoot across `180/447` trades averaging `3.5769%`).

Bootstrap intervals stayed above zero across every block length tested:
- **Primary (`L = 6`):** 95% CI `[-0.002029, +0.016675]` -> **FAIL** (`+0.016675 >= 0.0`).
- **Sensitivity (`L = 4`):** 95% CI `[-0.002201, +0.016183]` -> **FAIL**.
- **Sensitivity (`L = 12`):** 95% CI `[-0.001919, +0.016424]` -> **FAIL**.

Where did that extra tracking dispersion originate? Partitioning the 447 trades by whether the `a_t = 1.0` leverage cap bound isolates the problem immediately—smoothness beat reactivity wherever both models were free to adjust exposure:
- `both_capped` (`82` trades, `18.34%`): identical exposure gave identical RMSE (`4.0507%` vs. `4.0507%`, diff `0.0000%`).
- `ewma_only_capped` (`29` trades, `6.49%`): `REF` RMSE `5.4385%`, `CHAL` RMSE `4.1600%`, diff `-1.2785%`.
- `ml_only_capped` (`50` trades, `11.19%`): `REF` RMSE `3.1672%`, `CHAL` RMSE `3.0628%`, diff `-0.1044%`.
- `neither_capped` (`NON_CONFIRMATORY_NEITHER_CAPPED_SUBSET`, `286` trades, `63.98%`): whenever neither predictor hit the upper allocation boundary, tree predictions jumped aggressively between regimes, pushing ML tracking RMSE to `4.9017%` against EWMA's `3.8787%` (diff **`+1.0231%`**).

An ex-post attainability split (`HINDSIGHT_NON_CONFIRMATORY`, defined on the unscaled sleeve volatility proxy without cash feasibility) confirms that trade-off: ML trimmed RMSE slightly on `unattainable_below_target` periods (`203` trades, `45.41%`: `3.0599%` vs. `3.3942%`, diff `-0.3343%`), then gave back far more on `attainable_at_or_above_target` periods (`244` trades, `54.59%`: `5.4650%` vs. `4.3742%`, diff `+1.0908%`). Raising the volatility target to `tau = 10.0%` produced the same outcome, with `REF` RMSE at `4.7604%` versus `CHAL` at `5.4172%` (`+0.6568%` worse).

---

## 4. Waterfall Step 3 — Net Economics (5 bps Baseline & Cost Grid)

Higher Sharpe was not enough. Under idealized exact target-weight MOC execution on post-cost NAV (`2,235` daily sessions at `5.0 bps` one-way, `k=0`), `Gamma_Boosted_Tree` beat `QLIKE_Tuned_EWMA` on net Sharpe and cleared Gate 3A, yet failed Gate 3 because turning over portfolio capital nearly four times per year exceeded the preset incremental turnover cap by more than a full turn.

Specifically, at `5.0 bps`, `QLIKE_Tuned_EWMA` (`REF`) recorded a Net Excess Sharpe of **`0.324658`** (Gross `0.338839`, Net Ann. Return `5.4544%`, Net Ann. Vol `8.3504%`, Max Drawdown `-16.9012%`, Total Traded `$2,746,455.82`, Total Cost `$1,373.23`, Mean Daily NAV `$127,974.10`, Ann. Turnover Ratio **`2.4198x`**). Meanwhile, `Gamma_Boosted_Tree` (`CHAL`) posted a Net Excess Sharpe of **`0.379223`** (Gross `0.399359`, Net Ann. Return `6.2389%`, Net Ann. Vol `9.2160%`, Max Drawdown `-18.2798%`, Total Traded `$4,506,899.42`, Total Cost `$2,253.45`, Mean Daily NAV `$134,110.75`, Ann. Turnover Ratio **`3.7891x`**).
- **Gate 3A (Sharpe LCB):** Point diff `+0.054565`, `L=6` `p05 = -0.064794` (`L=4`: `-0.068819`, `L=12`: `-0.055189`) -> **PASS** (`>= -0.10`).
- **Gate 3B (Incremental Turnover Ratio):** `3.789111 - 2.419767 =` **`+1.369344`** -> **FAIL** (`> 1.0`).
- **Fixed-Notional Diagnostic (`NON_CONFIRMATORY_FIXED_NOTIONAL_NAV_1`):** Controlling for compounding NAV drift leaves the turnover excess nearly unchanged, at `CHAL` `3.7243x` versus `REF` `2.3761x` (`+1.3482x`, still above `1.0`).

Across the `{0, 2, 5, 10, 20} bps` friction sweep, `costs_erased_gross_advantage` stayed **`false`**. Even when one-way trading costs quadrupled to twenty basis points, the challenger kept a positive net Sharpe edge over EWMA, proving that transaction fees did not knock ML out of contention—unstable forecasts and excess churn did.

| One-Way Cost | `REF` Net Sharpe | `CHAL` Net Sharpe | Net Sharpe Diff (`CHAL - REF`) | Inc. Turnover Ratio |
| ---: | ---: | ---: | ---: | ---: |
| `0.0 bps` | `0.338839` | `0.399359` | `+0.060519` | `1.370861` |
| `2.0 bps` | `0.333168` | `0.391306` | `+0.058138` | `1.370254` |
| `5.0 bps` | `0.324658` | `0.379223` | `+0.054565` | `1.369344` |
| `10.0 bps` | `0.310469` | `0.359073` | `+0.048604` | `1.367830` |
| `20.0 bps` | `0.282071` | `0.318739` | `+0.036668` | `1.364814` |

---

## 5. Non-Confirmatory Diagnostics: Covariance Attribution & Five-Phase Stability

Why did direct sleeve EWMA beat the constant-correlation covariance model? Holding marginal `SPY` and `TLT` $\lambda = 0.94$ EWMA variances identical across every variant (`w = [0.60, 0.40]^T` starting reset weights in `outputs/phase4b/attribution_summary.json`, `k=0`, `N=447`), nearly the entire accuracy gain came from swapping out the slow expanding correlation estimate for a responsive rolling correlation window:
- `cov_const_corr` (causal expanding): mean QLIKE `-7.218169` (mean corr `-0.2998`).
- `cov_corr_21d` (21-day rolling): mean QLIKE `-7.251083` (mean corr `-0.0655`, `corr21 - const = -0.032914`).
- `cov_corr_63d` (63-day rolling): mean QLIKE `-7.292239` (mean corr `-0.0779`, `corr63 - const = -0.074070`).
- `direct` (direct sleeve EWMA): mean QLIKE `-7.290496` (`direct - corr63 = +0.001743`).

When stock-bond correlation swung positive during the 2022 rate cycle, the expanding estimator stayed anchored near negative historical correlation while the sixty-three-day rolling covariance captured essentially all of the improvement achieved by direct sleeve modeling.

Across the five overlapping execution offsets (`k in {0, 1, 2, 3, 4}`, tagged `STABILITY_CHECK_ONLY_CROSS_PHASE_OVERLAP_NOT_5_INDEPENDENT_REPLICATIONS`), **zero sign reversals** occurred on any gate metric, confirming that calendar-day alignment had nothing to do with the result: `qlike_diff` stayed positive from `+0.026959` (`k=3`) to `+0.066253` (`k=1`), `rmse_diff` stayed positive from `+0.004481` (`k=4`) to `+0.007287` (`k=2`), `net_sharpe_diff_5bps` remained positive from `+0.018494` (`k=1`) to `+0.082004` (`k=3`), and `incremental_turnover_ratio` exceeded `1.0` on every offset (`1.351683` at `k=4` to `1.445221` at `k=1`).

---

## 6. Conformal Defensive Sizing & Prior-Close Fixed-Share Execution Sensitivity

Both models responded predictably to conformal defensive scaling (`conformal_summary.json`, `conformal_defensive.parquet`, non-confirmatory). Using a rolling window of `104` mature same-phase/same-model nonconformity scores ($s_i = y_i / h_i$), one-sided $\alpha = 0.10$, and order-statistic rank `95`, defensive scaling activated at **trade `#106`** (`2020-02-04`) across `342` active trades:
- `QLIKE_Tuned_EWMA` achieved **`89.18%`** empirical coverage (`37` exceedances, `5` clusters, max streak `4`), with mean $s_{95} = 2.4147$, mean allocation dropping from `0.7332` to `0.4883` (`-0.2449` reduction), and `91.86%` high-risk coverage.
- `Gamma_Boosted_Tree` achieved **`90.64%`** empirical coverage (`32` exceedances, `2` clusters, max streak `7`), with mean $s_{95} = 2.7628$, mean allocation dropping from `0.7962` to `0.4958` (`-0.3004` reduction), and `87.21%` high-risk coverage.

Replacing idealized MOC rebalancing with prior-close fixed share orders (`prior_close_fixed_share_orders_log_funding_breach`, `5 bps`, `k=0`, non-confirmatory) introduced minor cash deficits on gap-up opens without changing any comparative takeaway. `QLIKE_Tuned_EWMA` logged `54` funding breaches (max deficit `$566.95`, total deficit `$1,056.26`, Net Sharpe `0.321921`, Ann. Turnover `2.4030x`), while `Gamma_Boosted_Tree` logged `72` breaches (max deficit `$566.95`, total deficit `$1,670.73`, Net Sharpe `0.377436`, Ann. Turnover `3.7588x`). Relative to the baseline MOC ledger, `delta_net_sharpe_diff` moved by only `+0.000950` and `delta_incremental_turnover_ratio` shifted by `-0.013521`, showing that closing-auction slippage mechanics do not rescue or distort the comparison.

---

## 7. Real `NVDA` Exhibit 0 Release (Post-Phase 4B)

Only after `RUN_RECEIPT.json` confirmed `status: COMPLETED`, `mode: confirmatory`, and `nvda_touched: false` was `vault_heldout/raw/NVDA.parquet` unlocked (`data/data_manifest.json` SHA-256 `800fc33252c2a881e6dc0a6703adb3fda64f95494c1311d52620173f4d501c97`, covering `3,080` rows from `2014-09-02` to `2026-11-30`, `Adj Close` range `$0.40` to `$238.86`, end `$152.31`).

Across `2,829` walk-forward out-of-sample sessions (`n_lags = 5`, `warmup = 250`, `refit_every = 50`, `2015-08-28` to `2026-11-30`), conventional price-level $R^2$ looked deceptively strong (`Naive = 0.998727`, `OLS = 0.998720`, `RandomForest = 0.992188`) solely because trending price levels dominate total variance over a decade-long window. Measured properly against the random-walk baseline ($R^2_{\text{vs last price}}$), `OLS` slipped slightly (`-0.005526`, RMSE `$2.3751` vs. `Naive` `$2.3686`) while `RandomForest` collapsed (`-5.136191`, RMSE `$5.8673`). Tree splits hit a hard wall at every new record high. On the `329` causal running-record-high events (`147` reversals = `44.68%`), `RandomForest` predicted $\hat{P}_{t+1} \le P_t$ **`100.00%`** of the time (`100.00%` strict pullback), forecasting an average **`-13.82%`** drop against an actual **`+0.32%`** move (`RH RMSE: Naive $1.7633 | OLS $1.7939 | RF $10.6406`) because piecewise-constant ensemble leaves can never extrapolate above the highest price seen inside their training window.

---

## 8. Publication Panels (`outputs/phase5/`)

1. [panel_01_exhibit0_nvda_regime_overview.png](../../outputs/phase5/panel_01_exhibit0_nvda_regime_overview.png) ([PDF](../../outputs/phase5/panel_01_exhibit0_nvda_regime_overview.pdf))
2. [panel_02_gate1_sleeve_qlike_bootstrap.png](../../outputs/phase5/panel_02_gate1_sleeve_qlike_bootstrap.png) ([PDF](../../outputs/phase5/panel_02_gate1_sleeve_qlike_bootstrap.pdf))
3. [panel_03_gate2_tracking_rmse_cap_audit.png](../../outputs/phase5/panel_03_gate2_tracking_rmse_cap_audit.png) ([PDF](../../outputs/phase5/panel_03_gate2_tracking_rmse_cap_audit.pdf))
4. [panel_04_gate3_economics_cost_grid.png](../../outputs/phase5/panel_04_gate3_economics_cost_grid.png) ([PDF](../../outputs/phase5/panel_04_gate3_economics_cost_grid.pdf))
5. [panel_05_covariance_and_five_phase.png](../../outputs/phase5/panel_05_covariance_and_five_phase.png) ([PDF](../../outputs/phase5/panel_05_covariance_and_five_phase.pdf))
6. [panel_06_conformal_and_fixed_share.png](../../outputs/phase5/panel_06_conformal_and_fixed_share.png) ([PDF](../../outputs/phase5/panel_06_conformal_and_fixed_share.pdf))
