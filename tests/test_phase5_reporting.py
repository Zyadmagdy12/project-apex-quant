"""Phase 5 publication reporting, panel artifacts, and anti-spin contract tests."""

from __future__ import annotations

import json
from pathlib import Path

from apex_quant.protocol_loader import REPO_ROOT
from apex_quant.reporting import LOCKED_HEADLINE, PHASE5_PANEL_STEMS


def test_phase5_panels_exist_and_valid() -> None:
    out_dir = REPO_ROOT / "outputs" / "phase5"
    for stem in PHASE5_PANEL_STEMS:
        png_path = out_dir / f"{stem}.png"
        pdf_path = out_dir / f"{stem}.pdf"
        assert png_path.is_file(), f"Missing PNG panel: {png_path}"
        assert pdf_path.is_file(), f"Missing PDF panel: {pdf_path}"
        assert png_path.stat().st_size > 20_000, f"PNG too small: {png_path}"
        assert pdf_path.stat().st_size > 10_000, f"PDF too small: {pdf_path}"
        assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert pdf_path.read_bytes()[:5] == b"%PDF-"


def test_phase5_final_results_report_waterfall_and_anti_spin() -> None:
    report_path = REPO_ROOT / "reports" / "phase5" / "phase5_final_results.md"
    assert report_path.is_file()
    text = report_path.read_text(encoding="utf-8")
    assert len(text) > 1_000

    # Locked headline & anti-spin guard
    assert LOCKED_HEADLINE in text
    assert "SHIP_EWMA" in text
    assert "QLIKE_Tuned_EWMA" in text
    assert "after trading costs" not in text.lower()

    # Strict reporting waterfall sequence: Sleeve QLIKE -> Gross Tracking RMSE -> Net Economics
    idx_qlike = text.index("Waterfall Step 1 — Sleeve QLIKE")
    idx_rmse = text.index("Waterfall Step 2 — Gross Tracking RMSE")
    idx_net = text.index("Waterfall Step 3 — Net Economics")
    assert idx_qlike < idx_rmse < idx_net

    # Required non-confirmatory / hindsight / overlap disclosures
    for tag in (
        "HINDSIGHT_NON_CONFIRMATORY",
        "NON_CONFIRMATORY_NEITHER_CAPPED_SUBSET",
        "NON_CONFIRMATORY_FIXED_NOTIONAL_NAV_1",
        "STABILITY_CHECK_ONLY_CROSS_PHASE_OVERLAP_NOT_5_INDEPENDENT_REPLICATIONS",
        "prior_close_fixed_share_orders_log_funding_breach",
    ):
        assert tag in text, f"Missing required disclosure tag: {tag}"


def test_readme_exists_and_preserves_locked_headline() -> None:
    readme_path = REPO_ROOT / "README.md"
    assert readme_path.is_file()
    text = readme_path.read_text(encoding="utf-8")
    assert len(text) > 500
    assert LOCKED_HEADLINE in text
    assert "SHIP_EWMA" in text
    assert "after trading costs" not in text.lower()


def test_phase4b_authoritative_receipts_untouched() -> None:
    gv = json.loads((REPO_ROOT / "outputs" / "phase4b" / "gate_verdict.json").read_text(encoding="utf-8"))
    rr = json.loads((REPO_ROOT / "outputs" / "phase4b" / "RUN_RECEIPT.json").read_text(encoding="utf-8"))
    assert gv["decision"] == "SHIP_EWMA"
    assert gv["shipped_model"] == "QLIKE_Tuned_EWMA"
    assert gv["verdict_sha256"] == "fe08f0317714427d8d5c0b8f9f404657529e4da2d8ea2f666299158829914828"
    assert rr["status"] == "COMPLETED"
    assert rr["mode"] == "confirmatory"
