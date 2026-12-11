"""Phase 5 publication-grade Dark Broadcast panels (Panels 01-06) and post-4B NVDA Exhibit 0.

Reads locked Phase 4B outputs (``outputs/phase4b/``) and post-4B held-out market data
(``vault_heldout/``) after verifying ``RUN_RECEIPT.json`` confirmatory completion and
``data/data_manifest.json`` SHA-256 integrity. Never modifies Phase 1-4B inputs.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .exhibit0_protocol import (
    ACCENT_AMBER,
    ACCENT_CORAL,
    ACCENT_CYAN,
    ACCENT_EMERALD,
    CARD_BG,
    CARD_BORDER,
    DARK_BG,
    GRID_COLOR,
    TEXT_MUTED,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WalkForwardConfig,
    _add_card_backdrop,
    _style_dark_axis,
    compute_extrapolation_audit,
    run_exhibit0_synthetic_protocol,
    run_path_walk_forward,
)
from .protocol_loader import REPO_ROOT

LOCKED_HEADLINE = "ML did not earn promotion under the prespecified criteria."
PHASE5_PANEL_STEMS: tuple[str, ...] = (
    "panel_01_exhibit0_nvda_regime_overview",
    "panel_02_gate1_sleeve_qlike_bootstrap",
    "panel_03_gate2_tracking_rmse_cap_audit",
    "panel_04_gate3_economics_cost_grid",
    "panel_05_covariance_and_five_phase",
    "panel_06_conformal_and_fixed_share",
)


@dataclass(frozen=True)
class Phase5Inputs:
    """Read-only bundle of locked Phase 4B artifacts and verified post-4B market data."""

    repo_root: Path
    gate_verdict: dict[str, Any]
    run_receipt: dict[str, Any]
    waterfall: dict[str, Any]
    attribution: dict[str, Any]
    conformal_summary: dict[str, Any]
    fixed_share: dict[str, Any]
    conformal_df: pd.DataFrame
    ewma_audit_df: pd.DataFrame
    funding_breach_df: pd.DataFrame
    audit_metrics_df: pd.DataFrame
    audit_ledger_df: pd.DataFrame
    nvda_df: pd.DataFrame
    spy_df: pd.DataFrame
    tlt_df: pd.DataFrame
    vix_df: pd.DataFrame
    dtb3_df: pd.DataFrame
    nvda_sha256: str


def _verify_sha256(path: Path, expected_sha256: str) -> str:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected_sha256}")
    return actual


def load_phase5_inputs(repo_root: str | Path | None = None) -> Phase5Inputs:
    """Load and verify all locked Phase 4B outputs and post-4B held-out market files."""
    root = Path(REPO_ROOT if repo_root is None else repo_root)
    p4b = root / "outputs" / "phase4b"

    run_receipt = json.loads((p4b / "RUN_RECEIPT.json").read_text(encoding="utf-8"))
    if run_receipt.get("status") != "COMPLETED" or run_receipt.get("mode") != "confirmatory":
        raise RuntimeError(
            "Real NVDA release and Phase 5 panels require COMPLETED confirmatory Phase 4B RUN_RECEIPT.json"
        )

    gate_verdict = json.loads((p4b / "gate_verdict.json").read_text(encoding="utf-8"))
    if gate_verdict.get("headline") != LOCKED_HEADLINE:
        raise ValueError(f"Unexpected gate_verdict headline: {gate_verdict.get('headline')!r}")

    manifest = json.loads((root / "data" / "data_manifest.json").read_text(encoding="utf-8"))
    manifest_map = {entry["path"]: entry["sha256"] for entry in manifest["files"]}

    nvda_path = root / "vault_heldout" / "raw" / "NVDA.parquet"
    nvda_sha = _verify_sha256(nvda_path, manifest_map["vault_heldout/raw/NVDA.parquet"])
    _verify_sha256(root / "vault_heldout" / "raw" / "SPY.parquet", manifest_map["vault_heldout/raw/SPY.parquet"])
    _verify_sha256(root / "vault_heldout" / "raw" / "TLT.parquet", manifest_map["vault_heldout/raw/TLT.parquet"])
    _verify_sha256(root / "vault_heldout" / "raw" / "VIX.parquet", manifest_map["vault_heldout/raw/VIX.parquet"])
    _verify_sha256(
        root / "vault_heldout" / "vintages" / "DTB3_vintages.parquet",
        manifest_map["vault_heldout/vintages/DTB3_vintages.parquet"],
    )

    return Phase5Inputs(
        repo_root=root,
        gate_verdict=gate_verdict,
        run_receipt=run_receipt,
        waterfall=json.loads((p4b / "waterfall_summary.json").read_text(encoding="utf-8")),
        attribution=json.loads((p4b / "attribution_summary.json").read_text(encoding="utf-8")),
        conformal_summary=json.loads((p4b / "conformal_summary.json").read_text(encoding="utf-8")),
        fixed_share=json.loads((p4b / "fixed_share_sensitivity.json").read_text(encoding="utf-8")),
        conformal_df=pd.read_parquet(p4b / "conformal_defensive.parquet"),
        ewma_audit_df=pd.read_parquet(p4b / "ewma_annual_audit.parquet"),
        funding_breach_df=pd.read_parquet(p4b / "funding_breach_log.parquet"),
        audit_metrics_df=pd.read_parquet(p4b / "AUDIT_PACKET_METRICS.parquet"),
        audit_ledger_df=pd.read_parquet(p4b / "AUDIT_PACKET_LEDGER.parquet"),
        nvda_df=pd.read_parquet(nvda_path),
        spy_df=pd.read_parquet(root / "vault_heldout" / "raw" / "SPY.parquet"),
        tlt_df=pd.read_parquet(root / "vault_heldout" / "raw" / "TLT.parquet"),
        vix_df=pd.read_parquet(root / "vault_heldout" / "raw" / "VIX.parquet"),
        dtb3_df=pd.read_parquet(root / "vault_heldout" / "vintages" / "DTB3_vintages.parquet"),
        nvda_sha256=nvda_sha,
    )


def _init_dark_figure(
    title: str,
    badge_text: str,
    badge_color: str,
    right_top: str,
    right_bot: str,
    footer_left: str,
    footer_right: str,
    *,
    dpi: int = 300,
) -> tuple[Any, Any]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "figure.facecolor": DARK_BG,
            "savefig.facecolor": DARK_BG,
        }
    )

    fig = plt.figure(figsize=(16.5, 10.2), dpi=dpi, facecolor=DARK_BG)
    fig.text(0.035, 0.958, title, fontsize=14.6, fontweight="bold", color=TEXT_PRIMARY, ha="left", va="top")
    fig.text(
        0.035,
        0.922,
        badge_text,
        fontsize=9.2,
        fontweight="bold",
        color=badge_color,
        ha="left",
        va="top",
        bbox=dict(
            boxstyle="round,pad=0.35,rounding_size=0.18",
            facecolor="#131b2b",
            edgecolor=badge_color,
            linewidth=1.1,
        ),
    )
    fig.text(0.965, 0.954, right_top, fontsize=8.8, color=TEXT_MUTED, ha="right", va="top")
    fig.text(0.965, 0.924, right_bot, fontsize=8.4, color=TEXT_MUTED, ha="right", va="top")

    # 2x2 Dark Broadcast card backdrops
    for rect in (
        (0.035, 0.495, 0.450, 0.375),
        (0.515, 0.495, 0.450, 0.375),
        (0.035, 0.065, 0.450, 0.375),
        (0.515, 0.065, 0.450, 0.375),
    ):
        _add_card_backdrop(fig, rect)

    fig.text(0.035, 0.022, footer_left, fontsize=8.0, color=TEXT_MUTED, ha="left", va="bottom")
    fig.text(0.965, 0.022, footer_right, fontsize=8.0, color=TEXT_MUTED, ha="right", va="bottom")
    return plt, fig


def _save_figure(plt: Any, fig: Any, out_dir: Path, stem: str, dpi: int) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    try:
        fig.savefig(png_path, dpi=dpi, facecolor=DARK_BG)
        fig.savefig(pdf_path, facecolor=DARK_BG)
    finally:
        plt.close(fig)
    return png_path, pdf_path


def _card_header(fig: Any, x: float, y: float, title: str, subtitle: str) -> None:
    fig.text(x, y, title, fontsize=10.8, fontweight="bold", color=TEXT_PRIMARY, va="top")
    fig.text(x, y - 0.028, subtitle, fontsize=8.1, color=TEXT_MUTED, va="top")


def _compute_4model_qlike(inputs: Phase5Inputs) -> dict[str, float]:
    eps = 1e-10
    ref_m = inputs.audit_metrics_df[inputs.audit_metrics_df["anonymous_id"] == "REF"].sort_values("trade_num")
    chal_m = inputs.audit_metrics_df[inputs.audit_metrics_df["anonymous_id"] == "CHAL"].sort_values("trade_num")
    out: dict[str, float] = {}
    for name, df_m in (("QLIKE_Tuned_EWMA", ref_m), ("Gamma_Boosted_Tree", chal_m)):
        h = np.maximum(df_m["h_t"].to_numpy(dtype=np.float64), eps)
        y = df_m["y_t"].to_numpy(dtype=np.float64)
        out[name] = float(np.mean(np.log(h) + y / h))
    for name in ("Fixed_EWMA_094", "Direct_HAR_RV"):
        fc = pd.read_parquet(inputs.repo_root / "outputs" / "phase4b" / "forecasts" / f"{name}_tau8.parquet")
        fc0 = fc[fc["phase_k"] == 0].sort_values("freeze_date")
        merged = pd.merge(ref_m[["freeze_date", "y_t"]], fc0[["freeze_date", "h_t"]], on="freeze_date", how="inner")
        h = np.maximum(merged["h_t"].to_numpy(dtype=np.float64), eps)
        y = merged["y_t"].to_numpy(dtype=np.float64)
        out[name] = float(np.mean(np.log(h) + y / h))
    return out


def render_panel_01(inputs: Phase5Inputs, out_dir: Path, *, dpi: int = 300) -> tuple[Path, Path]:
    """Panel 01: Exhibit 0 (Real NVDA Post-4B Release) & Sample / Regime Overview."""
    import matplotlib.dates as mdates

    nvda_prices = inputs.nvda_df["Adj Close"].to_numpy(dtype=np.float64)
    nvda_dates = pd.to_datetime(inputs.nvda_df.index)
    nvda_res = run_path_walk_forward(nvda_prices, config=WalkForwardConfig(n_jobs=1), path_index=0)
    nvda_audit = compute_extrapolation_audit([nvda_res])
    synth = run_exhibit0_synthetic_protocol(config=WalkForwardConfig(n_jobs=-1))

    plt, fig = _init_dark_figure(
        "PROJECT APEX  |  PANEL 01: EXHIBIT 0 (REAL NVDA RELEASE) & SAMPLE / REGIME OVERVIEW",
        f"POST-PHASE 4B RELEASE: REAL NVDA UNLOCKED  |  {LOCKED_HEADLINE}",
        ACCENT_CYAN,
        "NVDA: 2014-09-02 to 2026-11-30 (3,080 sessions)  |  Warm-up: 2015–2017  |  Confirmatory OOS: 2018–2026",
        f"NVDA SHA-256: {inputs.nvda_sha256[:16]}...  |  Shipped: {inputs.gate_verdict['shipped_model']}",
        "Project Apex: Quant Edition  |  Panel 01: Exhibit 0 Post-4B Release + Sample/Regime Context",
        "decision = SHIP_EWMA  |  confirmatory = True",
        dpi=dpi,
    )

    # (a) Real NVDA R^2 vs R^2_vs_last_price
    _card_header(
        fig,
        0.050,
        0.854,
        "(a) Real NVDA Exhibit 0: Price-Level R² vs. Skill Over Last Price",
        f"2,829 OOS sessions (2015-08-28 to 2026-11-30) vs. 50-path synthetic median",
    )
    ax_a1 = fig.add_axes([0.072, 0.542, 0.175, 0.248])
    ax_a2 = fig.add_axes([0.292, 0.542, 0.178, 0.248])
    _style_dark_axis(ax_a1)
    _style_dark_axis(ax_a2)

    models = ["Naive", "OLS", "RF"]
    cols = [ACCENT_CYAN, ACCENT_EMERALD, ACCENT_CORAL]
    r2_real = [nvda_res.metrics.r2_naive, nvda_res.metrics.r2_ols, nvda_res.metrics.r2_rf]
    r2lp_real = [nvda_res.metrics.r2_vs_last_naive, nvda_res.metrics.r2_vs_last_ols, nvda_res.metrics.r2_vs_last_rf]
    r2lp_syn = [
        synth.summary["r2_vs_last_naive"]["median"],
        synth.summary["r2_vs_last_ols"]["median"],
        synth.summary["r2_vs_last_rf"]["median"],
    ]

    x = np.arange(3)
    ax_a1.bar(x, [v - 0.98 for v in r2_real], bottom=0.98, width=0.52, color=cols, alpha=0.75, edgecolor=cols)
    for i, v in enumerate(r2_real):
        ax_a1.text(i, v + 0.0007, f"{v:.4f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=cols[i])
    ax_a1.set_xticks(x)
    ax_a1.set_xticklabels(models, fontsize=8.0, color=TEXT_SECONDARY)
    ax_a1.set_ylim(0.98, 1.003)
    ax_a1.set_title("Conventional Price R²", fontsize=9.0, color=TEXT_PRIMARY, pad=6)
    ax_a1.set_ylabel("R² (Level)", fontsize=8.2, color=TEXT_SECONDARY)

    ax_a2.axhline(0.0, color=ACCENT_CYAN, linestyle="--", linewidth=1.1, alpha=0.85)
    w = 0.34
    ax_a2.bar(x - w / 2, r2lp_real, width=w, color=cols, alpha=0.85, label="Real NVDA")
    ax_a2.bar(x + w / 2, r2lp_syn, width=w, color=cols, alpha=0.30, edgecolor=cols, linestyle="--", label="Synth Med")
    for i, v in enumerate(r2lp_real):
        va = "bottom" if v >= 0 else "top"
        off = 0.12 if v >= 0 else -0.15
        ax_a2.text(i - w / 2, v + off, f"{v:.3f}", ha="center", va=va, fontsize=7.4, fontweight="bold", color=cols[i])
    ax_a2.set_xticks(x)
    ax_a2.set_xticklabels(models, fontsize=8.0, color=TEXT_SECONDARY)
    ax_a2.set_ylim(-6.1, 0.9)
    ax_a2.set_title("R² vs. Last Price", fontsize=9.0, color=TEXT_PRIMARY, pad=6)
    ax_a2.set_ylabel("Skill vs. Naive", fontsize=8.2, color=TEXT_SECONDARY)
    ax_a2.legend(loc="lower left", fontsize=7.0, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (b) Real NVDA Walk-Forward Trace & Record-High Audit
    _card_header(
        fig,
        0.530,
        0.854,
        "(b) Real NVDA Walk-Forward Trace & Record-High Extrapolation Audit",
        (
            f"{nvda_audit.n_record_highs} record highs ({nvda_audit.reversal_rate:.1%} reversals)  |  "
            f"RF pred ≤ P_t: {nvda_audit.rf_non_extrapolation_rate:.1%} (mean {nvda_audit.mean_rf_pred_pct_move:+.2f}%)"
        ),
    )
    ax_b = fig.add_axes([0.560, 0.542, 0.388, 0.248])
    _style_dark_axis(ax_b)
    t_oos_dates = nvda_dates[nvda_res.origins + 1]
    ax_b.plot(nvda_dates, nvda_prices, color=TEXT_PRIMARY, linewidth=1.2, label="NVDA Adj Close")
    ax_b.plot(t_oos_dates, nvda_res.pred_ols, color=ACCENT_EMERALD, linewidth=0.95, linestyle="--", label="OLS Forecast")
    ax_b.plot(t_oos_dates, nvda_res.pred_rf, color=ACCENT_CORAL, linewidth=1.15, label="RF Forecast")
    ax_b.plot(t_oos_dates, nvda_res.rf_train_max, color=ACCENT_AMBER, linewidth=0.9, linestyle=":", label="max(y_train)")
    ax_b.set_ylabel("Price ($)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_b.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_b.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_b.legend(loc="upper left", ncol=2, fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)
    ax_b.text(
        0.02,
        0.58,
        (
            f"Record-High RMSE:\n"
            f"  Naive: ${nvda_audit.rmse_naive:.2f}\n"
            f"  OLS:   ${nvda_audit.rmse_ols:.2f}\n"
            f"  RF:    ${nvda_audit.rmse_rf:.2f}"
        ),
        transform=ax_b.transAxes,
        fontsize=7.3,
        color=TEXT_SECONDARY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#334155", alpha=0.92),
    )

    # (c) SPY & TLT Normalized Trajectories (Warm-up vs OOS)
    _card_header(
        fig,
        0.050,
        0.424,
        "(c) Core Universe: SPY & TLT Total-Return Context (2015–2026)",
        "Indexed to 100 on 2018-01-02 (k=0 OOS start)  |  Warm-up 2015–2017 shaded",
    )
    ax_c = fig.add_axes([0.075, 0.112, 0.390, 0.246])
    _style_dark_axis(ax_c)
    spy_s = inputs.spy_df["Adj Close"].loc["2015-01-02":]
    tlt_s = inputs.tlt_df["Adj Close"].loc["2015-01-02":]
    base_dt = pd.Timestamp("2018-01-02")
    spy_idx = 100.0 * spy_s / float(spy_s.loc[base_dt])
    tlt_idx = 100.0 * tlt_s / float(tlt_s.loc[base_dt])
    ax_c.axvspan(pd.Timestamp("2015-01-02"), pd.Timestamp("2017-12-29"), color="#1e293b", alpha=0.55, label="Warm-up")
    ax_c.axvline(base_dt, color="#475569", linestyle=":", linewidth=1.0)
    ax_c.plot(spy_idx.index, spy_idx.values, color=ACCENT_CYAN, linewidth=1.25, label="SPY (60% reset)")
    ax_c.plot(tlt_idx.index, tlt_idx.values, color=ACCENT_AMBER, linewidth=1.25, label="TLT (40% reset)")
    ax_c.set_ylabel("Index (2018-01-02 = 100)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_c.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_c.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax_c.legend(loc="upper left", fontsize=7.4, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (d) VIX & ALFRED DTB3 Macro Regime Context
    _card_header(
        fig,
        0.530,
        0.424,
        "(d) Macro & Volatility Regime: VIX & ALFRED DTB3 (2015–2026)",
        f"VIX range 9.15–82.69  |  ALFRED DTB3 (PIT t-2 vintage) cash accrual basis",
    )
    ax_d = fig.add_axes([0.560, 0.112, 0.375, 0.246])
    _style_dark_axis(ax_d)
    vix_s = inputs.vix_df["Close"].loc["2015-01-02":]
    ax_d.axvspan(pd.Timestamp("2015-01-02"), pd.Timestamp("2017-12-29"), color="#1e293b", alpha=0.55)
    ax_d.plot(vix_s.index, vix_s.values, color=ACCENT_CORAL, linewidth=0.95, alpha=0.9, label="VIX Close (left)")
    ax_d.set_ylabel("VIX Index", fontsize=8.2, color=ACCENT_CORAL)
    ax_d.xaxis.set_major_locator(mdates.YearLocator(2))
    ax_d.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    dtb = inputs.dtb3_df.copy()
    dtb["obs_dt"] = pd.to_datetime(dtb["observation_date"])
    dtb_latest = dtb.sort_values(["obs_dt", "vintage_date"]).groupby("obs_dt").last()
    dtb_latest = dtb_latest.loc["2015-01-02":, "value"].dropna()
    ax_d2 = ax_d.twinx()
    ax_d2.plot(dtb_latest.index, dtb_latest.values, color=ACCENT_EMERALD, linewidth=1.2, label="DTB3 % (right)")
    ax_d2.set_ylabel("DTB3 (%)", fontsize=8.2, color=ACCENT_EMERALD)
    ax_d2.tick_params(colors=ACCENT_EMERALD, labelsize=8.0)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_color("#334155")

    return _save_figure(plt, fig, out_dir, PHASE5_PANEL_STEMS[0], dpi)


def render_panel_02(inputs: Phase5Inputs, out_dir: Path, *, dpi: int = 300) -> tuple[Path, Path]:
    """Panel 02: Gate 1 — Sleeve QLIKE Accuracy & 10,000-Replicate Paired Block-Bootstrap CIs."""
    wf = inputs.waterfall["sleeve_qlike"]
    gv_g1 = inputs.gate_verdict["gates"]["gate_1_forecast_accuracy"]
    qlikes = _compute_4model_qlike(inputs)

    plt, fig = _init_dark_figure(
        "PROJECT APEX  |  PANEL 02: GATE 1 — SLEEVE QLIKE ACCURACY & BLOCK-BOOTSTRAP CIs",
        f"WATERFALL STEP 1: SLEEVE QLIKE  |  GATE 1: FAIL (ci95_upper = {gv_g1['ci95_upper']:+.4f} >= 0.0)",
        ACCENT_CORAL,
        "k=0 Confirmatory (447 paired 5-day trades)  |  B = 10,000 paired moving-block replicates",
        "Primary L = 6  |  Sensitivities L in {4, 12}  |  Lower QLIKE is better",
        f"Project Apex: Quant Edition  |  Panel 02: Gate 1 Sleeve QLIKE  |  {LOCKED_HEADLINE}",
        "h_below_eps = 0, y_zero = 0, y_neg = 0",
        dpi=dpi,
    )

    # (a) 4-Model Mean Sleeve QLIKE
    _card_header(
        fig,
        0.050,
        0.854,
        "(a) 4-Model Mean Sleeve QLIKE (k=0, N=447 Trades)",
        "All three simpler baselines outperform Gamma_Boosted_Tree (lower QLIKE = better)",
    )
    ax_a = fig.add_axes([0.082, 0.542, 0.382, 0.248])
    _style_dark_axis(ax_a)
    names = ["Direct_HAR_RV", "Fixed_EWMA_094", "QLIKE_Tuned_EWMA\n(REF / Shipped)", "Gamma_Boosted_Tree\n(CHAL)"]
    vals = [qlikes["Direct_HAR_RV"], qlikes["Fixed_EWMA_094"], qlikes["QLIKE_Tuned_EWMA"], qlikes["Gamma_Boosted_Tree"]]
    cols = [ACCENT_EMERALD, TEXT_SECONDARY, ACCENT_CYAN, ACCENT_CORAL]
    y = np.arange(4)
    ax_a.barh(y, vals, height=0.55, color=cols, alpha=0.82)
    ax_a.set_xlim(-7.38, -7.14)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(names, fontsize=8.0, color=TEXT_SECONDARY)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Mean Sleeve QLIKE (lower is better)", fontsize=8.2, color=TEXT_SECONDARY)
    for i, v in enumerate(vals):
        ax_a.text(v + 0.003, i, f"{v:.4f}", va="center", ha="left", fontsize=8.2, fontweight="bold", color=cols[i])

    # (b) 10,000-Replicate Bootstrap Distribution (L=6)
    _card_header(
        fig,
        0.530,
        0.854,
        "(b) 10,000-Replicate Paired Block-Bootstrap (L=6): QLIKE_ML - QLIKE_EWMA",
        f"Point diff = {wf['qlike_diff']:+.4f}  |  95% CI = [{wf['bootstrap_primary']['ci95_lower']:+.4f}, {wf['bootstrap_primary']['ci95_upper']:+.4f}]",
    )
    ax_b = fig.add_axes([0.560, 0.542, 0.385, 0.248])
    _style_dark_axis(ax_b)
    eps = 1e-10
    ref_m = inputs.audit_metrics_df[inputs.audit_metrics_df["anonymous_id"] == "REF"].sort_values("trade_num")
    chal_m = inputs.audit_metrics_df[inputs.audit_metrics_df["anonymous_id"] == "CHAL"].sort_values("trade_num")
    q_ref = np.log(np.maximum(ref_m["h_t"].to_numpy(), eps)) + ref_m["y_t"].to_numpy() / np.maximum(ref_m["h_t"].to_numpy(), eps)
    q_chal = np.log(np.maximum(chal_m["h_t"].to_numpy(), eps)) + chal_m["y_t"].to_numpy() / np.maximum(chal_m["h_t"].to_numpy(), eps)
    d_q = q_chal - q_ref

    npz6 = np.load(inputs.repo_root / "outputs" / "phase4b" / "bootstrap_draw_indices_L6.npz")
    starts6 = npz6["draw_indices"]  # shape (10000, 75), block length L=6
    offsets = np.arange(6, dtype=starts6.dtype)
    flat_idx = (starts6[:, :, None] + offsets[None, None, :]).reshape(starts6.shape[0], -1)[:, :447]
    boot_q = d_q[flat_idx].mean(axis=1)
    ax_b.hist(boot_q, bins=45, color=ACCENT_CORAL, alpha=0.55, edgecolor=ACCENT_CORAL, linewidth=0.5)
    ax_b.axvline(0.0, color=ACCENT_CYAN, linestyle="--", linewidth=1.4, label="Gate Threshold (0.0)")
    ax_b.axvline(wf["qlike_diff"], color=TEXT_PRIMARY, linewidth=1.5, label=f"Point ({wf['qlike_diff']:+.4f})")
    ax_b.axvline(wf["bootstrap_primary"]["ci95_lower"], color=ACCENT_AMBER, linestyle=":", linewidth=1.3, label="95% CI bounds")
    ax_b.axvline(wf["bootstrap_primary"]["ci95_upper"], color=ACCENT_AMBER, linestyle=":", linewidth=1.3)
    ax_b.set_xlabel("Bootstrap Paired QLIKE Diff (ML - EWMA)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_b.set_ylabel("Replicates", fontsize=8.2, color=TEXT_SECONDARY)
    ax_b.legend(loc="upper right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (c) Block-Length Sensitivities L in {6, 4, 12}
    _card_header(
        fig,
        0.050,
        0.424,
        "(c) Block-Length Sensitivity Forest Plot (L in {6, 4, 12})",
        "Gate 1 requires ci95_upper < 0.0; all block lengths fail decisively",
    )
    ax_c = fig.add_axes([0.085, 0.112, 0.380, 0.246])
    _style_dark_axis(ax_c)
    b_rows = [
        ("L = 6 (Primary)", wf["bootstrap_primary"], ACCENT_CYAN),
        ("L = 4 (Sens.)", wf["bootstrap_sensitivities"]["4"], TEXT_SECONDARY),
        ("L = 12 (Sens.)", wf["bootstrap_sensitivities"]["12"], ACCENT_AMBER),
    ]
    ax_c.axvline(0.0, color=ACCENT_EMERALD, linestyle="--", linewidth=1.3, label="Pass Cutoff (< 0.0)")
    for i, (lbl, stats, col) in enumerate(b_rows):
        lo, pt, hi = stats["ci95_lower"], stats["point"], stats["ci95_upper"]
        ax_c.errorbar(pt, i, xerr=[[pt - lo], [hi - pt]], fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=5, markersize=6)
        ax_c.text(hi + 0.008, i, f"[{lo:+.3f}, {hi:+.3f}]", va="center", ha="left", fontsize=7.8, color=col)
    ax_c.set_yticks([0, 1, 2])
    ax_c.set_yticklabels([r[0] for r in b_rows], fontsize=8.2, color=TEXT_SECONDARY)
    ax_c.invert_yaxis()
    ax_c.set_xlim(-0.12, 0.44)
    ax_c.set_xlabel("QLIKE_ML - QLIKE_EWMA (95% Percentile CI)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_c.legend(loc="lower right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (d) EWMA Annual Lambda Selection & Cumulative QLIKE Diff
    _card_header(
        fig,
        0.530,
        0.424,
        "(d) Cumulative Paired QLIKE Diff & Annual Tuned EWMA λ",
        "Positive slope = ML worse QLIKE than EWMA  |  Tuned EWMA λ: 0.98 (2018) → 0.97 → 0.94 (2021–26)",
    )
    ax_d = fig.add_axes([0.560, 0.112, 0.385, 0.246])
    _style_dark_axis(ax_d)
    cum_dq = np.cumsum(d_q)
    ax_d.axhline(0.0, color=ACCENT_CYAN, linestyle="--", linewidth=1.0)
    ax_d.plot(np.arange(1, len(cum_dq) + 1), cum_dq, color=ACCENT_CORAL, linewidth=1.4, label="Cumulative Σ(QLIKE_ML - QLIKE_EWMA)")
    ax_d.set_xlabel("Confirmatory Trade Index (1..447)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_d.set_ylabel("Cumulative QLIKE Diff", fontsize=8.2, color=TEXT_SECONDARY)
    ax_d.legend(loc="upper left", fontsize=7.4, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    ewma_rows = "\n".join(
        f"{int(r.year)}: λ={r.selected_lambda:.2f}" for r in inputs.ewma_audit_df.itertuples()
    )
    ax_d.text(
        0.02,
        0.82,
        ewma_rows,
        transform=ax_d.transAxes,
        fontsize=6.9,
        va="top",
        color=TEXT_SECONDARY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#334155", alpha=0.92),
    )

    return _save_figure(plt, fig, out_dir, PHASE5_PANEL_STEMS[1], dpi)


def render_panel_03(inputs: Phase5Inputs, out_dir: Path, *, dpi: int = 300) -> tuple[Path, Path]:
    """Panel 03: Gate 2 — Gross Tracking RMSE, Signed Bias & 2x2 Common-Date Cap Audit."""
    tr = inputs.waterfall["gross_tracking_rmse"]
    gv_g2 = inputs.gate_verdict["gates"]["gate_2_risk_target_tracking"]

    plt, fig = _init_dark_figure(
        "PROJECT APEX  |  PANEL 03: GATE 2 — GROSS TRACKING RMSE, SIGNED BIAS & 2×2 CAP AUDIT",
        f"WATERFALL STEP 2: GROSS TRACKING RMSE  |  GATE 2: FAIL (ci95_upper = {gv_g2['ci95_upper']:+.4f} >= 0.0)",
        ACCENT_CORAL,
        f"Target τ = 8.0%  |  REF RMSE = {tr['ref']['rmse']:.2%}  |  CHAL RMSE = {tr['chal']['rmse']:.2%}  |  Diff = {tr['rmse_diff']:+.2%}",
        f"Primary L=6 95% CI: [{tr['bootstrap_primary']['ci95_lower']:+.4f}, {tr['bootstrap_primary']['ci95_upper']:+.4f}]  |  τ=10% sens diff: {inputs.waterfall['vol_target_sensitivity']['tracking_audit']['rmse_diff']:+.2%}",
        f"Project Apex: Quant Edition  |  Panel 03: Gate 2 Tracking RMSE  |  {LOCKED_HEADLINE}",
        "447 paired primary dates (k=0)  |  Non-confirmatory subsets explicitly tagged",
        dpi=dpi,
    )

    # (a) Realized 5-day Gross Portfolio Vol vs 8% Target
    _card_header(
        fig,
        0.050,
        0.854,
        "(a) Realized 5-Day Gross Portfolio Volatility vs. 8.0% Target",
        "All 447 paired k=0 trades (gross returns including cash, before ETF costs)",
    )
    ax_a = fig.add_axes([0.075, 0.542, 0.390, 0.248])
    _style_dark_axis(ax_a)
    ref_m = inputs.audit_metrics_df[inputs.audit_metrics_df["anonymous_id"] == "REF"].sort_values("trade_num")
    chal_m = inputs.audit_metrics_df[inputs.audit_metrics_df["anonymous_id"] == "CHAL"].sort_values("trade_num")
    ax_a.axhline(0.08, color=ACCENT_EMERALD, linestyle="--", linewidth=1.3, label="8.0% Target")
    ax_a.plot(ref_m["trade_num"], ref_m["vol_i"], color=ACCENT_CYAN, linewidth=0.95, alpha=0.88, label=f"REF EWMA (RMSE {tr['ref']['rmse']:.2%})")
    ax_a.plot(chal_m["trade_num"], chal_m["vol_i"], color=ACCENT_CORAL, linewidth=0.85, alpha=0.72, label=f"CHAL ML (RMSE {tr['chal']['rmse']:.2%})")
    ax_a.set_xlabel("Confirmatory Trade Index (1..447)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_a.set_ylabel("Realized 5d Ann. Vol", fontsize=8.2, color=TEXT_SECONDARY)
    ax_a.legend(loc="upper right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (b) Signed Bias & Shortfall vs Overshoot
    _card_header(
        fig,
        0.530,
        0.854,
        "(b) Signed Bias & Shortfall vs. Overshoot Decomposition",
        f"REF bias {tr['ref']['signed_bias']:+.2%} (shortfall {tr['ref']['shortfall_rate']:.1%})  |  CHAL bias {tr['chal']['signed_bias']:+.2%} (shortfall {tr['chal']['shortfall_rate']:.1%})",
    )
    ax_b = fig.add_axes([0.565, 0.542, 0.380, 0.248])
    _style_dark_axis(ax_b)
    cats = ["Signed Bias\n(VOL - 8%)", "Mean Shortfall\n(when < 8%)", "Mean Overshoot\n(when > 8%)"]
    ref_b = [100 * tr["ref"]["signed_bias"], 100 * tr["ref"]["mean_shortfall"], 100 * tr["ref"]["mean_overshoot"]]
    chal_b = [100 * tr["chal"]["signed_bias"], 100 * tr["chal"]["mean_shortfall"], 100 * tr["chal"]["mean_overshoot"]]
    x = np.arange(3)
    w = 0.34
    ax_b.axhline(0.0, color="#475569", linewidth=1.0)
    ax_b.bar(x - w / 2, ref_b, width=w, color=ACCENT_CYAN, alpha=0.85, label="REF (EWMA)")
    ax_b.bar(x + w / 2, chal_b, width=w, color=ACCENT_CORAL, alpha=0.85, label="CHAL (ML)")
    for i in range(3):
        ax_b.text(i - w / 2, ref_b[i] + (0.12 if ref_b[i] >= 0 else -0.25), f"{ref_b[i]:+.2f}%", ha="center", fontsize=7.3, color=ACCENT_CYAN)
        ax_b.text(i + w / 2, chal_b[i] + (0.12 if chal_b[i] >= 0 else -0.25), f"{chal_b[i]:+.2f}%", ha="center", fontsize=7.3, color=ACCENT_CORAL)
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(cats, fontsize=8.0, color=TEXT_SECONDARY)
    ax_b.set_ylim(-1.3, 4.4)
    ax_b.set_ylabel("Volatility Points (%)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_b.legend(loc="upper left", fontsize=7.4, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (c) 2x2 Common-Date Cap Audit
    _card_header(
        fig,
        0.050,
        0.424,
        "(c) 2×2 Common-Date Cap Audit (a_t = 1.0 Leverage Cap)",
        "NON_CONFIRMATORY_NEITHER_CAPPED_SUBSET (n=286, 64.0%): ML RMSE 4.90% vs EWMA 3.88%",
    )
    ax_c = fig.add_axes([0.082, 0.112, 0.385, 0.246])
    _style_dark_axis(ax_c)
    cells = tr["cap_audit_2x2"]["cells"]
    c_keys = ["both_capped", "ewma_only_capped", "ml_only_capped", "neither_capped"]
    c_lbls = [
        f"Both Capped\n(n={cells['both_capped']['count']})",
        f"EWMA Only\n(n={cells['ewma_only_capped']['count']})",
        f"ML Only\n(n={cells['ml_only_capped']['count']})",
        f"Neither Capped*\n(n={cells['neither_capped']['count']})",
    ]
    r_ref_c = [100 * cells[k]["rmse_ref"] for k in c_keys]
    r_chal_c = [100 * cells[k]["rmse_chal"] for k in c_keys]
    x4 = np.arange(4)
    ax_c.bar(x4 - w / 2, r_ref_c, width=w, color=ACCENT_CYAN, alpha=0.85, label="REF (EWMA)")
    ax_c.bar(x4 + w / 2, r_chal_c, width=w, color=ACCENT_CORAL, alpha=0.85, label="CHAL (ML)")
    for i in range(4):
        ax_c.text(i - w / 2, r_ref_c[i] + 0.12, f"{r_ref_c[i]:.2f}%", ha="center", fontsize=7.0, color=ACCENT_CYAN)
        ax_c.text(i + w / 2, r_chal_c[i] + 0.12, f"{r_chal_c[i]:.2f}%", ha="center", fontsize=7.0, color=ACCENT_CORAL)
    ax_c.set_xticks(x4)
    ax_c.set_xticklabels(c_lbls, fontsize=7.5, color=TEXT_SECONDARY)
    ax_c.set_ylim(0, 6.4)
    ax_c.set_ylabel("Subgroup Tracking RMSE (%)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_c.legend(loc="upper left", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (d) HINDSIGHT_NON_CONFIRMATORY Ex-Post Attainability Split + Bootstrap CIs
    _card_header(
        fig,
        0.530,
        0.424,
        "(d) HINDSIGHT_NON_CONFIRMATORY Attainability Split & Bootstrap CIs",
        "Ex-post sleeve vol proxy without cash feasibility — strictly non-confirmatory",
    )
    ax_d = fig.add_axes([0.565, 0.112, 0.380, 0.246])
    _style_dark_axis(ax_d)
    att = tr["ex_post_attainability_split"]
    s_lbls = [
        f"Unattainable < 8%\n(n={att['unattainable_below_target']['count']}, 45.4%)",
        f"Attainable >= 8%\n(n={att['attainable_at_or_above_target']['count']}, 54.6%)",
    ]
    s_ref = [100 * att["unattainable_below_target"]["rmse_ref"], 100 * att["attainable_at_or_above_target"]["rmse_ref"]]
    s_chal = [100 * att["unattainable_below_target"]["rmse_chal"], 100 * att["attainable_at_or_above_target"]["rmse_chal"]]
    x2 = np.arange(2)
    ax_d.bar(x2 - w / 2, s_ref, width=w, color=ACCENT_CYAN, alpha=0.85, label="REF (EWMA)")
    ax_d.bar(x2 + w / 2, s_chal, width=w, color=ACCENT_CORAL, alpha=0.85, label="CHAL (ML)")
    for i in range(2):
        ax_d.text(i - w / 2, s_ref[i] + 0.12, f"{s_ref[i]:.2f}%", ha="center", fontsize=7.5, color=ACCENT_CYAN)
        ax_d.text(i + w / 2, s_chal[i] + 0.12, f"{s_chal[i]:.2f}%", ha="center", fontsize=7.5, color=ACCENT_CORAL)
    ax_d.set_xticks(x2)
    ax_d.set_xticklabels(s_lbls, fontsize=7.8, color=TEXT_SECONDARY)
    ax_d.set_ylim(0, 6.8)
    ax_d.set_ylabel("Tracking RMSE (%)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_d.legend(loc="upper left", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)
    ax_d.text(
        0.02,
        0.72,
        (
            "Gate 2 95% CI (RMSE_ML - RMSE_EWMA):\n"
            f"  L=6:  [{tr['bootstrap_primary']['ci95_lower']:+.4f}, {tr['bootstrap_primary']['ci95_upper']:+.4f}]\n"
            f"  L=4:  [{tr['bootstrap_sensitivities']['4']['ci95_lower']:+.4f}, {tr['bootstrap_sensitivities']['4']['ci95_upper']:+.4f}]\n"
            f"  L=12: [{tr['bootstrap_sensitivities']['12']['ci95_lower']:+.4f}, {tr['bootstrap_sensitivities']['12']['ci95_upper']:+.4f}]"
        ),
        transform=ax_d.transAxes,
        fontsize=6.9,
        va="top",
        color=TEXT_SECONDARY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#0f172a", edgecolor="#334155", alpha=0.92),
    )

    return _save_figure(plt, fig, out_dir, PHASE5_PANEL_STEMS[2], dpi)


def render_panel_04(inputs: Phase5Inputs, out_dir: Path, *, dpi: int = 300) -> tuple[Path, Path]:
    """Panel 04: Gate 3 & Cost Grid — Net Excess Sharpe, Turnover Ratio & {0,2,5,10,20} bps Grid."""
    ne = inputs.waterfall["net_economics"]
    gv_g3 = inputs.gate_verdict["gates"]["gate_3_implementation_economics"]
    b5 = ne["baseline_5bps"]

    plt, fig = _init_dark_figure(
        "PROJECT APEX  |  PANEL 04: GATE 3 — NET EXCESS SHARPE, TURNOVER RATIO & COST GRID",
        (
            f"WATERFALL STEP 3: NET ECONOMICS  |  GATE 3: FAIL (Turnover {gv_g3['incremental_turnover_ratio']:.3f} > 1.0)  |  "
            f"costs_erased_gross_advantage = {inputs.gate_verdict['costs_erased_gross_advantage']}"
        ),
        ACCENT_CORAL,
        f"5 bps Net Sharpe: CHAL {b5['chal']['ann_net_excess_sharpe']:.4f} vs REF {b5['ref']['ann_net_excess_sharpe']:.4f} (p05 = {gv_g3['sharpe_diff_p05']:+.4f} >= -0.10 PASS)",
        f"5 bps Ann. Turnover Ratio: CHAL {b5['chal']['ann_turnover_ratio']:.3f} vs REF {b5['ref']['ann_turnover_ratio']:.3f} (inc = {gv_g3['incremental_turnover_ratio']:+.3f} FAIL)",
        f"Project Apex: Quant Edition  |  Panel 04: Gate 3 & Cost Grid  |  {LOCKED_HEADLINE}",
        "2,235 daily sessions (k=0)  |  Idealized MOC execution on post-cost NAV",
        dpi=dpi,
    )

    # (a) Gate 3A: Net Excess Sharpe p05 LCB vs -0.10
    _card_header(
        fig,
        0.050,
        0.854,
        "(a) Gate 3A: 5 bps Net Sharpe Diff & p05 LCB (L in {6, 4, 12})",
        "Sharpe LCB gate (p05 >= -0.10) PASSES across all block lengths",
    )
    ax_a = fig.add_axes([0.085, 0.542, 0.380, 0.248])
    _style_dark_axis(ax_a)
    s_rows = [
        ("L = 6 (Primary)", ne["bootstrap_primary_sharpe_diff_5bps"], ACCENT_CYAN),
        ("L = 4 (Sens.)", ne["bootstrap_sensitivities_sharpe_diff_5bps"]["4"], TEXT_SECONDARY),
        ("L = 12 (Sens.)", ne["bootstrap_sensitivities_sharpe_diff_5bps"]["12"], ACCENT_AMBER),
    ]
    ax_a.axvline(-0.10, color=ACCENT_CORAL, linestyle="--", linewidth=1.3, label="LCB Limit (-0.10)")
    ax_a.axvline(0.0, color="#475569", linestyle=":", linewidth=1.0)
    for i, (lbl, st, col) in enumerate(s_rows):
        ax_a.errorbar(
            st["point"],
            i,
            xerr=[[st["point"] - st["p05"]], [st["p95"] - st["point"]]],
            fmt="o",
            color=col,
            ecolor=col,
            elinewidth=2.0,
            capsize=5,
            markersize=6,
        )
        ax_a.text(st["p95"] + 0.008, i, f"p05={st['p05']:+.4f}", va="center", fontsize=7.6, color=col)
    ax_a.set_yticks([0, 1, 2])
    ax_a.set_yticklabels([r[0] for r in s_rows], fontsize=8.0, color=TEXT_SECONDARY)
    ax_a.invert_yaxis()
    ax_a.set_xlim(-0.14, 0.28)
    ax_a.set_xlabel("Net Sharpe Diff (p05 to p95)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_a.legend(loc="lower right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (b) Gate 3B: Annualized ETF Turnover Ratio & NAV=1 Sanity
    _card_header(
        fig,
        0.530,
        0.854,
        "(b) Gate 3B: Annualized ETF Turnover Ratio (Incremental <= 1.0)",
        "Primary + NON_CONFIRMATORY_FIXED_NOTIONAL_NAV_1 sanity both exceed 1.0 limit",
    )
    ax_b = fig.add_axes([0.565, 0.542, 0.380, 0.248])
    _style_dark_axis(ax_b)
    nav1 = b5["fixed_notional_nav1_sanity"]
    t_cats = ["REF\n(Primary)", "CHAL\n(Primary)", "Incremental\n(Primary)", "Incremental*\n(NAV=1 Sanity)"]
    t_vals = [
        b5["ref"]["ann_turnover_ratio"],
        b5["chal"]["ann_turnover_ratio"],
        b5["incremental_turnover_ratio"],
        nav1["incremental_ann_turnover_nav1"],
    ]
    t_cols = [ACCENT_CYAN, ACCENT_CORAL, ACCENT_AMBER, TEXT_MUTED]
    x4 = np.arange(4)
    ax_b.bar(x4, t_vals, width=0.52, color=t_cols, alpha=0.85)
    ax_b.axhline(1.0, color=ACCENT_EMERALD, linestyle="--", linewidth=1.3, label="Incremental Gate Limit (1.0)")
    for i, v in enumerate(t_vals):
        ax_b.text(i, v + 0.08, f"{v:.3f}x", ha="center", fontsize=8.0, fontweight="bold", color=t_cols[i])
    ax_b.set_xticks(x4)
    ax_b.set_xticklabels(t_cats, fontsize=7.6, color=TEXT_SECONDARY)
    ax_b.set_ylim(0, 4.4)
    ax_b.set_ylabel("Annualized Turnover Ratio", fontsize=8.2, color=TEXT_SECONDARY)
    ax_b.legend(loc="upper right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (c) Cost Sensitivity Grid {0, 2, 5, 10, 20} bps
    _card_header(
        fig,
        0.050,
        0.424,
        "(c) Cost Sensitivity Grid: {0, 2, 5, 10, 20} bps One-Way",
        "Gross-to-net Sharpe diff remains positive at all grid levels (costs did NOT erase advantage)",
    )
    ax_c = fig.add_axes([0.082, 0.112, 0.385, 0.246])
    _style_dark_axis(ax_c)
    bps_list = [0.0, 2.0, 5.0, 10.0, 20.0]
    cg = ne["cost_grid"]
    sh_chal = [cg[f"{b:.1f}bps"]["chal"]["ann_net_excess_sharpe"] for b in bps_list]
    sh_ref = [cg[f"{b:.1f}bps"]["ref"]["ann_net_excess_sharpe"] for b in bps_list]
    sh_diff = [cg[f"{b:.1f}bps"]["net_sharpe_diff"] for b in bps_list]
    ax_c.plot(bps_list, sh_chal, marker="o", color=ACCENT_CORAL, linewidth=1.6, label="CHAL Net Sharpe")
    ax_c.plot(bps_list, sh_ref, marker="s", color=ACCENT_CYAN, linewidth=1.6, label="REF Net Sharpe")
    ax_c.plot(bps_list, sh_diff, marker="^", color=ACCENT_EMERALD, linestyle="--", linewidth=1.4, label="Diff (CHAL - REF)")
    for b, d in zip(bps_list, sh_diff):
        ax_c.text(b, d + 0.015, f"{d:+.3f}", ha="center", fontsize=7.2, color=ACCENT_EMERALD)
    ax_c.set_xticks(bps_list)
    ax_c.set_xlabel("One-Way Transaction Cost (bps)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_c.set_ylabel("Annualized Excess Sharpe", fontsize=8.2, color=TEXT_SECONDARY)
    ax_c.set_ylim(0.0, 0.46)
    ax_c.legend(loc="center right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (d) Cumulative Net NAV Trajectory (5 bps)
    _card_header(
        fig,
        0.530,
        0.424,
        "(d) Cumulative Net NAV Trajectory at 5 bps (2,235 Daily Sessions)",
        f"REF MaxDD {b5['ref']['max_drawdown']:.2%}  |  CHAL MaxDD {b5['chal']['max_drawdown']:.2%}",
    )
    ax_d = fig.add_axes([0.565, 0.112, 0.380, 0.246])
    _style_dark_axis(ax_d)
    led_ref = inputs.audit_ledger_df[inputs.audit_ledger_df["anonymous_id"] == "REF"].sort_values("session_date")
    led_chal = inputs.audit_ledger_df[inputs.audit_ledger_df["anonymous_id"] == "CHAL"].sort_values("session_date")
    dt_ref = pd.to_datetime(led_ref["session_date"])
    dt_chal = pd.to_datetime(led_chal["session_date"])
    ax_d.plot(dt_ref, led_ref["nav"] / 1000.0, color=ACCENT_CYAN, linewidth=1.25, label=f"REF EWMA (${led_ref['nav'].iloc[-1]/1e3:.1f}k)")
    ax_d.plot(dt_chal, led_chal["nav"] / 1000.0, color=ACCENT_CORAL, linewidth=1.25, label=f"CHAL ML (${led_chal['nav'].iloc[-1]/1e3:.1f}k)")
    ax_d.set_ylabel("Portfolio NAV ($k, start $100k)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_d.legend(loc="upper left", fontsize=7.4, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    return _save_figure(plt, fig, out_dir, PHASE5_PANEL_STEMS[3], dpi)


def render_panel_05(inputs: Phase5Inputs, out_dir: Path, *, dpi: int = 300) -> tuple[Path, Path]:
    """Panel 05: Covariance Attribution (w^T Sigma_t w) & Five-Phase Stability Check."""
    att = inputs.attribution
    fp = inputs.waterfall["five_phase_sensitivity"]

    plt, fig = _init_dark_figure(
        "PROJECT APEX  |  PANEL 05: COVARIANCE ATTRIBUTION & FIVE-PHASE STABILITY CHECK",
        "NON-CONFIRMATORY DIAGNOSTICS: w^T Sigma_t w CORRELATION ATTRIBUTION & OVERLAPPING k=0..4 CHECK",
        ACCENT_AMBER,
        f"Attribution (k=0, N=447): marginal SPY/TLT λ=0.94 held identical across correlation variants",
        f"Five-Phase Disclosure: {fp['disclosure']}",
        f"Project Apex: Quant Edition  |  Panel 05: Covariance & 5-Phase Stability  |  {LOCKED_HEADLINE}",
        "STABILITY_CHECK_ONLY_CROSS_PHASE_OVERLAP_NOT_5_INDEPENDENT_REPLICATIONS",
        dpi=dpi,
    )

    # (a) Covariance Variants Mean QLIKE
    _card_header(
        fig,
        0.050,
        0.854,
        "(a) Fixed-Marginal w^T Σ_t w Correlation Variants: Mean QLIKE",
        "Dynamic 63d correlation matches direct sleeve EWMA; constant expanding corr degrades QLIKE",
    )
    ax_a = fig.add_axes([0.085, 0.542, 0.380, 0.248])
    _style_dark_axis(ax_a)
    v_keys = ["cov_const_corr", "cov_corr_21d", "cov_corr_63d", "direct"]
    v_lbls = ["Const Corr\n(expanding)", "21d Rolling\nCorr", "63d Rolling\nCorr", "Direct Sleeve\nEWMA (0.94)"]
    v_vals = [att["variants"][k]["mean_qlike"] for k in v_keys]
    v_cols = [ACCENT_CORAL, ACCENT_AMBER, ACCENT_EMERALD, ACCENT_CYAN]
    y = np.arange(4)
    ax_a.barh(y, v_vals, height=0.52, color=v_cols, alpha=0.85)
    ax_a.set_xlim(-7.33, -7.19)
    ax_a.set_yticks(y)
    ax_a.set_yticklabels(v_lbls, fontsize=7.8, color=TEXT_SECONDARY)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Mean QLIKE (lower is better)", fontsize=8.2, color=TEXT_SECONDARY)
    for i, v in enumerate(v_vals):
        ax_a.text(v + 0.002, i, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold", color=v_cols[i])

    # (b) Paired QLIKE Decomposition & Mean SPY-TLT Correlations
    _card_header(
        fig,
        0.530,
        0.854,
        "(b) Paired QLIKE Decomposition & Mean SPY–TLT Correlations",
        "Mean expanding corr = -0.300 vs. 21d = -0.065 vs. 63d = -0.078 (post-2022 breakdown)",
    )
    ax_b = fig.add_axes([0.565, 0.542, 0.380, 0.248])
    _style_dark_axis(ax_b)
    dec = att["paired_qlike_decomposition"]
    d_lbls = ["21d - Const", "63d - Const", "Direct - Const", "Direct - 21d", "Direct - 63d"]
    d_vals = [
        dec["corr21_minus_const"],
        dec["corr63_minus_const"],
        dec["direct_minus_const"],
        dec["direct_minus_corr21"],
        dec["direct_minus_corr63"],
    ]
    d_cols = [ACCENT_AMBER, ACCENT_EMERALD, ACCENT_CYAN, TEXT_SECONDARY, ACCENT_CORAL]
    x5 = np.arange(5)
    ax_b.axhline(0.0, color="#475569", linewidth=1.0)
    ax_b.bar(x5, d_vals, width=0.52, color=d_cols, alpha=0.85)
    for i, v in enumerate(d_vals):
        va = "top" if v < 0 else "bottom"
        off = -0.003 if v < 0 else 0.003
        ax_b.text(i, v + off, f"{v:+.4f}", ha="center", va=va, fontsize=7.4, fontweight="bold", color=d_cols[i])
    ax_b.set_xticks(x5)
    ax_b.set_xticklabels(d_lbls, fontsize=7.5, color=TEXT_SECONDARY)
    ax_b.set_ylim(-0.092, 0.022)
    ax_b.set_ylabel("Paired QLIKE Difference", fontsize=8.2, color=TEXT_SECONDARY)

    # (c) Five-Phase Forecast & Tracking Stability (k=0..4)
    _card_header(
        fig,
        0.050,
        0.424,
        "(c) Five-Phase (k=0..4) Forecast & Tracking Stability (Overlapping)",
        "0 sign reversals across k=0..4: ML QLIKE & RMSE diffs stay positive on every phase",
    )
    ax_c = fig.add_axes([0.082, 0.112, 0.375, 0.246])
    _style_dark_axis(ax_c)
    ks = [0, 1, 2, 3, 4]
    q_k = [fp["metrics"]["qlike_diff"]["by_phase"][str(k)] for k in ks]
    r_k = [100 * fp["metrics"]["rmse_diff"]["by_phase"][str(k)] for k in ks]
    ax_c.axhline(0.0, color="#475569", linestyle="--", linewidth=1.0)
    ax_c.plot(ks, q_k, marker="o", color=ACCENT_CORAL, linewidth=1.6, label="QLIKE Diff (left)")
    ax_c.set_xticks(ks)
    ax_c.set_xticklabels([f"k={k}" for k in ks], fontsize=8.0, color=TEXT_SECONDARY)
    ax_c.set_ylabel("QLIKE Diff (ML - EWMA)", fontsize=8.2, color=ACCENT_CORAL)
    ax_c.set_ylim(0.0, 0.085)
    ax_c2 = ax_c.twinx()
    ax_c2.plot(ks, r_k, marker="s", color=ACCENT_AMBER, linestyle="--", linewidth=1.5, label="RMSE Diff % (right)")
    ax_c2.set_ylabel("RMSE Diff (%)", fontsize=8.2, color=ACCENT_AMBER)
    ax_c2.set_ylim(0.0, 0.95)
    ax_c2.tick_params(colors=ACCENT_AMBER, labelsize=8.0)
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_color("#334155")

    # (d) Five-Phase Economics Stability (k=0..4)
    _card_header(
        fig,
        0.530,
        0.424,
        "(d) Five-Phase (k=0..4) Economics Stability (Overlapping)",
        "Incremental turnover ratio stays > 1.35 (limit 1.0) on all 5 phases; 0 sign reversals",
    )
    ax_d = fig.add_axes([0.565, 0.112, 0.370, 0.246])
    _style_dark_axis(ax_d)
    t_k = [fp["metrics"]["incremental_turnover_ratio"]["by_phase"][str(k)] for k in ks]
    s_k = [fp["metrics"]["net_sharpe_diff_5bps"]["by_phase"][str(k)] for k in ks]
    ax_d.bar(ks, t_k, width=0.45, color=ACCENT_CORAL, alpha=0.75, label="Inc. Turnover Ratio (left)")
    ax_d.axhline(1.0, color=ACCENT_EMERALD, linestyle="--", linewidth=1.2, label="Turnover Limit (1.0)")
    ax_d.set_xticks(ks)
    ax_d.set_xticklabels([f"k={k}" for k in ks], fontsize=8.0, color=TEXT_SECONDARY)
    ax_d.set_ylabel("Inc. Turnover Ratio", fontsize=8.2, color=ACCENT_CORAL)
    ax_d.set_ylim(0.0, 1.75)
    ax_d2 = ax_d.twinx()
    ax_d2.plot(ks, s_k, marker="o", color=ACCENT_CYAN, linewidth=1.6, label="Net Sharpe Diff (right)")
    ax_d2.set_ylabel("Net Sharpe Diff (5 bps)", fontsize=8.2, color=ACCENT_CYAN)
    ax_d2.set_ylim(0.0, 0.11)
    ax_d2.tick_params(colors=ACCENT_CYAN, labelsize=8.0)
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_color("#334155")

    return _save_figure(plt, fig, out_dir, PHASE5_PANEL_STEMS[4], dpi)


def render_panel_06(inputs: Phase5Inputs, out_dir: Path, *, dpi: int = 300) -> tuple[Path, Path]:
    """Panel 06: Conformal Defensive Sizing & Prior-Close Fixed-Share Execution Sensitivity."""
    cs = inputs.conformal_summary
    fs = inputs.fixed_share
    cd = inputs.conformal_df

    plt, fig = _init_dark_figure(
        "PROJECT APEX  |  PANEL 06: CONFORMAL DEFENSIVE SIZING & FIXED-SHARE EXECUTION",
        "CONFORMAL (104 MATURE SCORES, RANK 95, TRADE #106) & PRIOR-CLOSE FIXED-SHARE SENSITIVITY (NON-CONFIRMATORY)",
        ACCENT_CYAN,
        "Active conformal trades: 342 (2020-02-04 to 2026-11-16)  |  Target 90% one-sided coverage",
        f"Fixed-Share Mode: {fs['execution_mode']}  |  5 bps k=0",
        f"Project Apex: Quant Edition  |  Panel 06: Conformal & Fixed-Share Sensitivity  |  {LOCKED_HEADLINE}",
        "Both modules strictly non-confirmatory diagnostics relative to primary MOC ledger",
        dpi=dpi,
    )

    # (a) Conformal Multiplier s95 Trajectory
    _card_header(
        fig,
        0.050,
        0.854,
        "(a) Conformal Defensive Multiplier s_95 Trajectory (Trade #106 Onward)",
        f"Mean s_95: EWMA {cs['QLIKE_Tuned_EWMA']['mean_s95'] if 'mean_s95' in cs['QLIKE_Tuned_EWMA'] else cs['QLIKE_Tuned_EWMA']['mean_bound_width_s95']:.3f} vs ML {cs['Gamma_Boosted_Tree']['mean_bound_width_s95']:.3f}",
    )
    ax_a = fig.add_axes([0.075, 0.542, 0.390, 0.248])
    _style_dark_axis(ax_a)
    for mname, col, lbl in (
        ("QLIKE_Tuned_EWMA", ACCENT_CYAN, "QLIKE_Tuned_EWMA"),
        ("Gamma_Boosted_Tree", ACCENT_CORAL, "Gamma_Boosted_Tree"),
    ):
        sub = cd[(cd["model_name"] == mname) & (cd["conformal_active"])].sort_values("trade_seq")
        ax_a.plot(sub["trade_seq"], sub["multiplier_s95"], color=col, linewidth=1.25, label=lbl)
    ax_a.axvline(106, color=ACCENT_EMERALD, linestyle=":", linewidth=1.1, label="Activation (#106, 2020-02-04)")
    ax_a.set_xlabel("Trade Sequence (106..447)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_a.set_ylabel("Multiplier s_95 (Rank 95 / 104)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_a.legend(loc="upper right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (b) Conformal Coverage & Allocation Reduction
    _card_header(
        fig,
        0.530,
        0.854,
        "(b) Conformal Empirical Coverage, Clusters & Allocation Reduction",
        "EWMA 89.2% (37 exceedances, 5 clusters)  |  ML 90.6% (32 exceedances, 2 clusters, max streak 7)",
    )
    ax_b = fig.add_axes([0.565, 0.542, 0.380, 0.248])
    _style_dark_axis(ax_b)
    ew_c = cs["QLIKE_Tuned_EWMA"]
    ml_c = cs["Gamma_Boosted_Tree"]
    c_lbls = ["Emp. Coverage\n(%)", "High-Risk Cov.\n(%)", "Mean Alloc\nPoint (%)", "Mean Alloc\nDefensive (%)"]
    ew_vals = [100 * ew_c["empirical_coverage"], 100 * ew_c["ex_ante_high_risk_coverage"], 100 * ew_c["mean_allocation_point"], 100 * ew_c["mean_allocation_defensive"]]
    ml_vals = [100 * ml_c["empirical_coverage"], 100 * ml_c["ex_ante_high_risk_coverage"], 100 * ml_c["mean_allocation_point"], 100 * ml_c["mean_allocation_defensive"]]
    x4 = np.arange(4)
    w = 0.34
    ax_b.bar(x4 - w / 2, ew_vals, width=w, color=ACCENT_CYAN, alpha=0.85, label="EWMA")
    ax_b.bar(x4 + w / 2, ml_vals, width=w, color=ACCENT_CORAL, alpha=0.85, label="ML")
    ax_b.axhline(90.0, color=ACCENT_EMERALD, linestyle="--", linewidth=1.1, label="90% Target")
    for i in range(4):
        ax_b.text(i - w / 2, ew_vals[i] + 1.2, f"{ew_vals[i]:.1f}%", ha="center", fontsize=6.9, color=ACCENT_CYAN)
        ax_b.text(i + w / 2, ml_vals[i] + 1.2, f"{ml_vals[i]:.1f}%", ha="center", fontsize=6.9, color=ACCENT_CORAL)
    ax_b.set_xticks(x4)
    ax_b.set_xticklabels(c_lbls, fontsize=7.5, color=TEXT_SECONDARY)
    ax_b.set_ylim(0, 108)
    ax_b.set_ylabel("Percentage (%)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_b.legend(loc="lower right", fontsize=7.0, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (c) Prior-Close Fixed-Share Funding Breach Log
    _card_header(
        fig,
        0.050,
        0.424,
        "(c) Prior-Close Fixed-Share Funding Breach Log (5 bps, k=0)",
        f"EWMA: {fs['by_model']['QLIKE_Tuned_EWMA']['funding_breach_count']} breaches (${fs['by_model']['QLIKE_Tuned_EWMA']['total_funding_deficit_dollars']:.0f} total)  |  ML: {fs['by_model']['Gamma_Boosted_Tree']['funding_breach_count']} breaches (${fs['by_model']['Gamma_Boosted_Tree']['total_funding_deficit_dollars']:.0f} total)",
    )
    ax_c = fig.add_axes([0.075, 0.112, 0.390, 0.246])
    _style_dark_axis(ax_c)
    fb = inputs.funding_breach_df
    for mname, col, mk in (("QLIKE_Tuned_EWMA", ACCENT_CYAN, "o"), ("Gamma_Boosted_Tree", ACCENT_CORAL, "^")):
        sub = fb[fb["model_name"] == mname]
        ax_c.scatter(sub["trade_num"], sub["funding_deficit_dollars"], color=col, marker=mk, s=26, alpha=0.8, label=f"{mname} (n={len(sub)})")
    ax_c.set_xlabel("Trade Index (1..447)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_c.set_ylabel("Funding Deficit ($)", fontsize=8.2, color=TEXT_SECONDARY)
    ax_c.legend(loc="upper right", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    # (d) Idealized MOC vs Prior-Close Fixed-Share Economics
    _card_header(
        fig,
        0.530,
        0.424,
        "(d) Idealized MOC vs. Prior-Close Fixed-Share Economics (5 bps)",
        "Execution gap leaves Sharpe diff (+0.0546 -> +0.0555) and turnover diff (1.369 -> 1.356) intact",
    )
    ax_d = fig.add_axes([0.565, 0.112, 0.380, 0.246])
    _style_dark_axis(ax_d)
    moc = inputs.waterfall["net_economics"]["baseline_5bps"]
    fse = fs["economics_fixed_share_5bps"]
    e_lbls = ["REF\nSharpe", "CHAL\nSharpe", "Sharpe\nDiff", "Inc.\nTurnover"]
    moc_v = [moc["ref"]["ann_net_excess_sharpe"], moc["chal"]["ann_net_excess_sharpe"], moc["net_sharpe_diff"], moc["incremental_turnover_ratio"]]
    fse_v = [fse["ref"]["ann_net_excess_sharpe"], fse["chal"]["ann_net_excess_sharpe"], fse["net_sharpe_diff"], fse["incremental_turnover_ratio"]]
    x4 = np.arange(4)
    ax_d.bar(x4 - w / 2, moc_v, width=w, color=ACCENT_CYAN, alpha=0.85, label="Idealized MOC")
    ax_d.bar(x4 + w / 2, fse_v, width=w, color=ACCENT_AMBER, alpha=0.85, label="Fixed-Share")
    for i in range(4):
        ax_d.text(i - w / 2, moc_v[i] + 0.03, f"{moc_v[i]:.3f}", ha="center", fontsize=7.0, color=ACCENT_CYAN)
        ax_d.text(i + w / 2, fse_v[i] + 0.03, f"{fse_v[i]:.3f}", ha="center", fontsize=7.0, color=ACCENT_AMBER)
    ax_d.set_xticks(x4)
    ax_d.set_xticklabels(e_lbls, fontsize=7.8, color=TEXT_SECONDARY)
    ax_d.set_ylim(0, 1.65)
    ax_d.set_ylabel("Metric Value", fontsize=8.2, color=TEXT_SECONDARY)
    ax_d.legend(loc="upper left", fontsize=7.2, facecolor="#0f172a", edgecolor="#334155", labelcolor=TEXT_SECONDARY)

    return _save_figure(plt, fig, out_dir, PHASE5_PANEL_STEMS[5], dpi)


def generate_all_phase5_panels(
    repo_root: str | Path | None = None,
    output_dir: str | Path | None = None,
    *,
    dpi: int = 300,
) -> dict[str, tuple[Path, Path]]:
    """Generate all 6 Phase 5 publication panels (PNG + PDF) under ``outputs/phase5/``."""
    inputs = load_phase5_inputs(repo_root)
    out_dir = Path(inputs.repo_root / "outputs" / "phase5") if output_dir is None else Path(output_dir)
    renderers = (
        render_panel_01,
        render_panel_02,
        render_panel_03,
        render_panel_04,
        render_panel_05,
        render_panel_06,
    )
    generated: dict[str, tuple[Path, Path]] = {}
    for stem, fn in zip(PHASE5_PANEL_STEMS, renderers):
        generated[stem] = fn(inputs, out_dir, dpi=dpi)
    return generated
