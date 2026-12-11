# PROJECT APEX: QUANT EDITION — PRE-REGISTERED SPECIFICATION (v1.0 FROZEN)

> **Status:** FROZEN EX ANTE (No Out-of-Sample portfolio scores inspected prior to freeze).
> **Machine-Readable Contract:** `protocol.lock.json` (authoritative for all numerical tolerances, date indices, and formulas).
> **Primary Research Question:** *Can a machine learning forecast of five-session portfolio variance improve risk-target tracking over a QLIKE-tuned EWMA benchmark, under identical execution rules, cash accrual, and trading costs?*

---

## 1. Confirmatory Scope & Core Mandate

* **Risky Sleeve:** Fixed **60% SPY / 40% TLT** (US Equity / Long-Duration Treasury) reset to 60/40 at each scheduled rebalance and allowed to drift naturally (self-financing, no daily rebalancing) over the 5-session holding period.
* **Decision Variable:** Single scalar allocation $a_t \in [0, 1]$ to the risky sleeve for the next 5 trading sessions, with the balance held in a synthetic cash account.
* **Annualized Volatility Target ($\tau$):** **8.0%** primary confirmatory mandate (**10.0%** prespecified sensitivity).
* **Leverage Cap:** Hard **100%** cap on risky-sleeve exposure ($a_t \le 1.0$).
* **Confirmatory Head-to-Head:** **Gamma-Loss Boosted Tree** vs. **Expanding-Window QLIKE-Tuned EWMA**, evaluated under **point-forecast sizing**, **8% target**, primary schedule **$k=0$**.
* **Default Decision Rule:** **Ship EWMA** unless the challenger clears all three prespecified promotion gates simultaneously.
* **Explicitly Deferred Scope:** HMM regime models and cross-sectional allocators are deferred until a simpler rule is beaten.

---

## 2. Exhibit 0 — The Retail ML Trap (Debunking Raw-Price Prediction)

Standalone diagnostic exhibit isolating why retail stock-price prediction models mislead:

1. **Known-Null Random Walk Simulation:** Simulate 50 synthetic GBM / pure random-walk price paths (1,500 sessions each, deterministic `seed=42`) where next-day innovations are strictly unpredictable by construction. Walk forward using (a) `Last-Price Naive` ($\hat{P}_{t+1} = P_t$), (b) `OLS`, and (c) standard `RandomForestRegressor`. Report conventional price-level $R^2$ alongside relative skill against the last-price baseline:
   $$R^2_{\text{vs last price}} = 1 - \frac{\sum_t (P_{t+1} - \hat{P}_{t+1})^2}{\sum_t (P_{t+1} - P_t)^2}$$
   (The naive last-price forecast scores exactly `0.000` when the denominator is positive, even when conventional $R^2 > 0.99$.)
2. **NVDA Historical Case Study:** Run the identical walk-forward protocol on `NVDA` and publish the outcome regardless of result. *(Isolation rule: raw `NVDA` data is frozen in `vault_heldout/` in Phase 1, while real `NVDA` metrics and plots remain withheld until after the Phase 4B primary verdict.)*
3. **Actionable Extrapolation Audit:** Condition strictly on dates where *today's* price $P_t = \max_{s \le t} P_s$ sets a running record high using information available at $t$, then score *all* next-day outcomes (including reversals) to test Random Forest leaf-averaging upper-bound truncation vs. OLS extrapolation without hindsight selection bias.

---

## 3. Sample, NYSE Calendar & Regression Milestones

* **Exchange Calendar:** Official NYSE trading calendar (`XNYS` via `pandas_market_calendars`), including early closes and exceptional mourning closures (`2018-12-05` and `2025-01-09`).
* **Frozen Data Span:** `2015-01-02` through `2026-11-30` (download buffer starting `2014-09-01` for 63-session rolling features).
* **Initial Warm-Up:** `2015-01-02` to `2017-12-29` (**755 NYSE sessions**) for initial EWMA state stabilization, initial $\lambda$ tuning, and initial HAR/Tree fitting.
* **Primary Non-Overlapping Schedule ($k=0$):** **447 complete 5-session trades**, tiling cleanly into exactly **2,235** close-to-close daily portfolio returns with zero missing or duplicated intervals from first entry close to last exit close.

| $k=0$ Milestone | Signal Freeze (17:00 ET) | MOC Entry ($t+1$) | Exit / Label Maturity ($t+6$) |
| :--- | :--- | :--- | :--- |
| **#1** · First primary trade | `2018-01-02` | `2018-01-03` | `2018-01-10` |
| **#104** · Supplies 104th calibration score | `2020-01-21` | `2020-01-22` | `2020-01-29` |
| **#105** · Only 103 scores mature at freeze | `2020-01-28` | `2020-01-29` | `2020-02-05` |
| **#106** · **First defensive conformal trade** | **`2020-02-04`** | **`2020-02-05`** | **`2020-02-12`** |
| **#447** · Last complete primary trade | `2026-11-16` | `2026-11-17` | `2026-11-24` |

* **Defensive Conformal Window:** **342 scheduled trades** (#106 through #447), governed at runtime by the rule *"104 mature same-phase scores from forecasts actually issued"*.
* **Five-Phase Sensitivity:** Run phases $k \in \{0, 1, 2, 3, 4\}$ over common evaluation boundaries with complete labels; publish all 5 paired effects, range, and sign reversals (explicitly noting cross-phase overlap — stability check, not 5 independent replications).

---

## 4. Execution Clock, Target Definition & Accounting Ledger

* **Signal Cutoff:** `17:00 America/New_York` on session $t$ (strictly after Cboe regular-session VIX final dissemination at `16:15 ET`).
* **Execution Clock (Next-Session Close / MOC):**
  * Freeze inputs at `17:00 ET` on session $t$.
  * Execute rebalance at **session $t+1$ Close (MOC)**; old holdings own the entire $t \to t+1$ return.
  * Hold from $t+1$ Close to $t+6$ Close (5 trading sessions).
* **Variance Target ($y_t$) & Canonical Indexing:**
  $$y_t = \sum_{j=1}^{5} r_{p,t+1+j}^2$$
  where $r_{p,s}$ is the close-to-close simple total return ending at session $s$ of the unscaled, self-financing, share-based drifting 60/40 sleeve initialized to 60% SPY / 40% TLT at $t+1$ Close (no daily rebalancing during the 5-session hold).
  * **Canonical Trade #1 Example:** Freeze `2018-01-02`, MOC entry `2018-01-03`. The label uses the five sleeve returns ending on `2018-01-04`, `2018-01-05`, `2018-01-08`, `2018-01-09`, and `2018-01-10`. It strictly excludes the `2018-01-02 -> 2018-01-03` execution-gap return.
* **Point-Forecast Sizing Policy:**
  $$a_t = \min\left(1.0,\ \frac{\tau}{\sqrt{(252/5)\, h_t}}\right)$$
  *(Explicitly document in the waterfall analysis that $a_t = \tau / \sqrt{\mathbb{E}_t[V^2]}$ differs from the theoretical minimum-RMSE rule $a^* = \tau \mathbb{E}_t[V] / \mathbb{E}_t[V^2]$, so forecast gains and sizing-rule effects remain separable.)*
* **Primary Execution Ledger (Idealized Target-Weight MOC on Post-Cost NAV):**
  * Compute total returns from `Adj Close` relatives; audit share counts and dollar turnover using unadjusted closes (verifying vendor split basis explicitly); apply dividends **exactly once** across P&L and share audits.
  * Target weights are defined against **post-cost NAV** ($N_{\text{post}}$), requiring a deterministic fixed-point / piecewise-linear solver (tolerance $10^{-10}$) solving:
    $$N_{\text{post}} = N_{\text{pre}} - c \sum_{i \in \{\text{SPY},\text{TLT}\}} \left|w_i N_{\text{post}} - x_{0,i}\right|$$
  * Debit trading costs **once** per dollar of SPY and TLT bought/sold (never double-charging the balancing cash leg); embed the rebalance cost hit cleanly in the first holding-day net return (no artificial zero-time return); strictly enforce `Shares_Value + Cash == N_post` after every rebalance.
  * Explicit disclosure: exact target weights at the eventual MOC auction price are an idealization.
* **Execution Sensitivity (Prior-Close Fixed-Share Orders):** Fix share quantities using session $t$ close prices prior to submission, carry the 1-day price gap drift into the holding period, and explicitly log any cash deficit as a **funding breach** rather than silently resizing at $t+1$ close.
* **Synthetic Cash Account (`ALFRED DTB3`):**
  * Let the lagged ALFRED `DTB3` bank-discount quote (in percent) be $d_{\text{pct}}$. Convert deterministically:
    $$d = \frac{d_{\text{pct}}}{100}, \quad P = 100\left(1 - d\cdot\frac{91}{360}\right), \quad r_{\text{cash,1cal}} = \left(\frac{100}{P}\right)^{1/91} - 1$$
  * Between consecutive NYSE sessions $s-1$ and $s$ separated by $\Delta_s$ actual calendar days (including weekends and holidays), cash grows by $(1 + r_{\text{cash,1cal}})^{\Delta_s} - 1$ using the latest PIT-available quote as of the ledger date (sizing forecasts never access future cash rates). Use this identical accrual series for excess Sharpe calculations.
* **Trading Cost Grid:** Baseline **5 bps** one-way per dollar of ETF buys/sells, plus sensitivity grid $\{0, 2, 5, 10, 20\}$ bps.

---

## 5. Features, Data Hygiene, Missing-Data Policy & Model Roster

* **Reproducibility & Frozen Snapshots:** Freeze raw downloads, retrieval UTC timestamps, dependency lock (`requirements.lock`), adjustment settings, and deterministic SHA-256 hashes (excluding runtime timestamps) in `data/data_manifest.json`. Reconcile splits and distributions against `Adj Close` relatives (tolerance `1e-4`); explicitly distinguish reconstructed price histories from true historical vendor vintages.
* **Missing-Data Policy (No Silent Imputation):**
  * ETF OHLCV missing on an official `XNYS` session: **HARD FAIL**.
  * `^VIX` missing on an official `XNYS` session: **HARD FAIL** (no silent forward-fill; `^VIX` must align strictly to `XNYS` session dates).
  * `ALFRED` missing release: **Carry forward** latest eligible PIT vintage.
  * Corporate-action reconciliation mismatch exceeding `1e-4`: **HARD FAIL**.
* **Zero-Leakage Feature Set (all frozen at 17:00 ET on session $t$, using only returns ending $\le t$):**
  * **Common 60/40 Reference Sleeve:** Realized variance proxies over 1d, 5d, 21d, 63d; 21d downside semi-variance; 63d rolling drawdown.
  * **Component Assets (SPY & TLT):** Individual 5d and 21d realized variance; 5d and 21d Garman-Klass range variance (strictly as features, never as target); rolling 21d and 63d SPY–TLT return correlation.
  * **Market & Point-in-Time Macro:** Same-day `^VIX` close + VIX ratio (`5d trailing mean / 21d trailing mean`); genuine **ALFRED vintages** for `DTB3` and `T10Y2Y` selecting the latest observation satisfying BOTH `observation_date <= NYSE(t-2)` AND `vintage_date <= NYSE(t-2)` (where `NYSE(t-2)` strictly means **two prior NYSE trading sessions**, not calendar days). **Hard fail rule:** shifting a current FRED download by 2 rows is an automatic gate failure.
* **Strict Label-Maturity Gating & Purged/Embargoed Inner CV:**
  * Daily origins permitted for training; at every fit, inner CV fold, early-stopping check, and calibration update at freeze $t$, admit **only** training rows whose exit date satisfies `exit_date <= t`.
  * In chronological inner validation and early stopping, **purge** any training origin whose 5-session label window overlaps the validation label window, with a minimum **5-session embargo** around validation boundaries.
* **Evaluation QLIKE & Zero-Label Protocol:**
  * Frozen evaluation QLIKE for annual EWMA selection, Gate 1, and all bootstrap draws:
    $$\text{QLIKE} = \text{mean}\left(\log(\max(h, \varepsilon)) + \frac{y}{\max(h, \varepsilon)}\right), \quad \varepsilon = 10^{-10}$$
  * Any $y < 0$ is a **HARD FAIL**. Exact $y = 0$ is preserved raw in evaluation QLIKE; for Gamma training only, if the solver requires strictly positive targets, clamp `y_train_gamma = max(y, 1e-10)` and log every activation count. Always audit and report counts of $h < \varepsilon$, $y = 0$, and $y < 0$.
* **Model Roster (Lean & Disciplined — RidgeCV & ADF Cliché Dropped):**
  1. **Primary Benchmark — Expanding QLIKE-Tuned EWMA:** Daily decay grid $\lambda \in \{0.90, 0.94, 0.97, 0.98, 0.99\}$ updated every session on the 60/40 reference squared return $r_t^2$, issuing $h_t = 5 v_t$. Select $\lambda$ once per calendar year $Y$ using only mature historical walk-forward QLIKE losses with freeze dates prior to the first NYSE session of year $Y$ (for 2018, use eligible warm-up origins ending on or before `2017-12-29`; if fewer than `104` mature labels exist, fall back to `0.94`; break exact ties involving `0.94` in favor of `0.94`). Emit a full annual selection audit table.
  2. **Secondary Reference — Fixed EWMA ($\lambda = 0.94$):** Published alongside tuned EWMA (never substituted retrospectively).
  3. **Econometric Challenger — Direct HAR-RV:** Daily/weekly/monthly variance proxy linear model with non-negative constraints and purged chronological validation.
  4. **Primary ML Challenger — Gamma-Loss Boosted Tree:** Locked to `sklearn.ensemble.HistGradientBoostingRegressor(loss="gamma")` (no post-hoc library switching to LightGBM after viewing OOS behavior). Log-link strictly positive conditional mean directly aligned with QLIKE; purged/embargoed chronological inner folds and mature-label early stopping; no economic 1st-percentile floor. Persist every actually issued forecast record (`freeze_date`, `feature_hash`, `train_cutoff`, `label_cutoff`, `model_config_hash`, `h_t`, `a_t`, `cap_flag`).
* **Separate Attribution Experiment (Covariance vs. Direct Variance):** Hold marginal SPY and TLT variance forecasts fixed and vary **only** the correlation estimate (training-period constant vs. rolling correlation) inside $w^\top \Sigma_t w$ (disclosing the starting-weight approximation) to quantify how much forecast error during stock–bond selloffs came from correlation breakdown.

---

## 6. Secondary Defensive Policy — One-Sided 90% Multiplicative Conformal Bound

* **Nonconformity Score:** $s_i = y_i / h_i$ computed strictly from forecasts actually issued by the same model class at its own freeze date.
* **Calibration Window:** Latest **104 mature, same-phase ($k$), non-overlapping scores** satisfying `exit_date <= current_freeze_date` (respecting the 1-session feedback delay; thus starting at trade #106 on $k=0$).
* **90% One-Sided Upper Bound:** $h_t^{\text{upper}} = h_t \cdot s_{(95)}$, where $\lceil (104 + 1) \times 0.90 \rceil = 95$.
* **Audits:** Compare point sizing vs. upper-bound sizing (plus optional delayed ACI sensitivity respecting the 1-session delay). Report exceedance frequency, exceedance clustering, average bound width, coverage in ex-ante high-risk periods, cash drag, missed rebounds, and two mandatory case studies: **(1) Worst Missed Risk Spike** and **(2) Most Expensive False Alarm** (with bounded SHAP explanations).

---

## 7. Pre-Registered Promotion Gates & Paired Block-Bootstrap

* **Bootstrap Protocol:** Paired Moving Block Bootstrap, $B = 10,000$ replicates, `seed = 42`, primary block length **$L = 6$** periods (~30 sessions / ~6 calendar weeks), sensitivities **$L \in \{4, 12\}$**.
  * Sample contiguous **non-wrapping** block start indices uniformly from $[0, N - L]$ with replacement using identical indices for both models; concatenate full blocks and truncate to **447 periods**; persist exact draw indices to disk for Phase 6 audit.
  * Each sampled period carries its original 5 daily returns (tiling the 2,235-session ledger) and booked costs (avoiding artificial trades/costs at block boundaries).
  * Recompute full annualized net excess Sharpe from daily returns and tracking RMSE from period errors inside every draw. Report percentile intervals (5th percentile for the one-sided Sharpe lower bound).
* **Reporting Waterfall:** Always report in sequence: **Sleeve QLIKE $\to$ Gross Tracking RMSE $\to$ Net Economics**.
* **Gate 2 (Tracking RMSE) Exact Definition:** For each trade $i \in \{1, \dots, 447\}$, compute the 5 **gross** daily portfolio returns (including risky allocation and cash accrual, before ETF trading costs), $\text{VOL}_i = \sqrt{(252/5) \sum_{d=1}^{5} r_{i,d}^2}$, tracking error $e_i = \text{VOL}_i - \tau$, and $\text{RMSE} = \sqrt{\text{mean}(e_i^2)}$.
* **All Three Gates Required to Promote ML over Tuned EWMA ($k=0$, 8% Target, 447 Trades):**
  1. **Gate 1 (Forecast Accuracy):** Upper endpoint of paired 95% block-bootstrap CI for $\text{QLIKE}_{\text{ML}} - \text{QLIKE}_{\text{EWMA}} < 0$.
  2. **Gate 2 (Risk-Target Tracking):** Upper endpoint of paired 95% block-bootstrap CI for $\text{RMSE}_{\text{ML}} - \text{RMSE}_{\text{EWMA}} < 0$ across **all 447 primary dates**. Accompany with the 2×2 common-date cap diagnostic (*Both Capped / EWMA-Only / ML-Only / Neither*), non-confirmatory *Neither-Capped* diagnostic, and signed bias (*shortfall vs. overshoot*); any ex-post attainability split is labeled strictly as hindsight.
  3. **Gate 3 (Implementation / Economics at 5 bps):** One-sided 95% lower confidence bound (5th bootstrap percentile) for $\text{Sharpe}_{\text{ML}} - \text{Sharpe}_{\text{EWMA}} \ge -0.10$ annualized, **AND** incremental annualized ETF turnover ratio:
     $$\frac{\text{Annualized Traded}\$_{\text{ML}}}{\text{Mean Daily NAV}_{\text{ML}}} - \frac{\text{Annualized Traded}\$_{\text{EWMA}}}{\text{Mean Daily NAV}_{\text{EWMA}}} \le 1.0$$
     *(Accompanied by a non-confirmatory fixed-notional NAV = 1 turnover/cost sanity diagnostic.)*
* **Headline & Post-4B Discipline:** If any gate fails or is inconclusive, retain EWMA and report *"ML did not earn promotion under the prespecified criteria."* Reserve *"after trading costs"* strictly for cases where gross-to-net comparisons prove costs erased a gross advantage. After Phase 4B executes, strictly forbid new headline metrics, new model variants, new cost assumptions, or sample exclusions.

---

## 8. Diagnostic Visual Suite (Project Apex Dark Broadcast Aesthetic)

Six publication-grade dark-mode panels (`outputs/`):
1. **Panel 01 — Exhibit 0 (The Retail ML Trap):** Random Walk null simulation + NVDA $R^2$ vs. $R^2_{\text{vs last price}}$ + actionable record-high extrapolation audit *(real NVDA unlocked only after Phase 4B)*.
2. **Panel 02 — Confirmatory Waterfall & Promotion Gates:** Sleeve QLIKE $\to$ Gross Tracking RMSE $\to$ Net Economics across cost grid + 10,000-replicate block-bootstrap CIs + 5-phase sensitivity.
3. **Panel 03 — Risk-Target Tracking & 2×2 Cap Audit:** Realized vs. 8% target volatility over 2018–2026, signed shortfall/overshoot, allocation trajectories, and common-date cap diagnostics.
4. **Panel 04 — Stock–Bond Correlation Breakdown Attribution:** Measured SPY/TLT correlation regime transition + direct variance vs. fixed-marginal $w^\top \Sigma_t w$ error decomposition.
5. **Panel 05 — Conformal 90% Defensive Sizing & Crisis Case Studies:** Exceedance clustering, bound width, cash drag vs. point sizing, and deep-dive SHAP audits of the *Worst Missed Spike* & *Most Expensive False Alarm*.
6. **Panel 06 — Execution Ledger & Cash Audit:** Idealized MOC vs. Prior-Close Fixed-Share funding breach log, turnover breakdown, and ALFRED `DTB3` synthetic cash accrual reconciliation.
