"""Isolated ALFRED point-in-time macro vintage fetch, audit, and vault freeze.

Downloads genuine historical ALFRED vintage observations (``output_type=1``)
for ``DTB3`` and ``T10Y2Y`` covering the protocol download buffer through
``sample_end`` (with a 31-day pre-buffer for the ``NYSE(t-2)`` lag), validates
point-in-time as-of alignment across all official XNYS sessions in memory,
stores full raw vintage histories strictly inside ``vault_heldout/vintages/``,
exports warm-up-only (``<= warmup_end``) aligned PIT series to
``data/warmup/``, updates ``data/data_manifest.json`` (metadata only), and
appends the ALFRED Vintage Custody & Coverage section to
``reports/phase1/DATA_FREEZE_REPORT.md``.

Security & zero-peeking guarantees:
- ``FRED_API_KEY`` is loaded from environment or gitignored ``.env`` only and
  is never printed, logged, or written to any report or manifest.
- Zero 2018-2026 macro rate values, distributions, or summary statistics are
  computed, logged, or emitted outside ``vault_heldout/``.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from apex_quant.alfred_vintages import (  # noqa: E402
    AlfredVintageError,
    fetch_alfred_series_vintages,
    join_alfred_pit,
    load_alfred_contract,
)
from apex_quant.calendar_utils import xnys_sessions  # noqa: E402
from apex_quant.manifest import (  # noqa: E402
    content_sha256,
    sha256_file,
    validate_data_manifest,
)
from apex_quant.protocol_loader import REPO_ROOT, ProtocolLock, load_protocol_lock  # noqa: E402

ALFRED_SECTION_HEADING = "## 7. ALFRED Vintage Custody & Coverage"
PRE_BUFFER_CALENDAR_DAYS = 31


@dataclass(frozen=True)
class AlfredSeriesSummary:
    series_id: str
    raw_rows: int
    distinct_obs_dates: int
    distinct_vintage_dates: int
    revised_obs_dates: int
    raw_missing_release_rows: int
    raw_obs_start: str
    raw_obs_end: str
    raw_vintage_start: str
    raw_vintage_end: str
    full_aligned_sessions: int
    full_carried_forward_sessions: int
    full_missing_on_cutoff_sessions: int
    warmup_aligned_sessions: int
    warmup_carried_forward_sessions: int
    warmup_missing_on_cutoff_sessions: int
    warmup_date_start: str
    warmup_date_end: str
    vault_entry: dict[str, Any]
    warmup_entry: dict[str, Any]


def _load_fred_api_key(repo_root: Path) -> str:
    """Load FRED_API_KEY from env or gitignored local .env without logging it."""
    env_key = os.environ.get("FRED_API_KEY", "").strip()
    if env_key:
        return env_key

    env_path = repo_root / ".env"
    if env_path.is_file():
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "FRED_API_KEY":
                val = v.strip().strip('"').strip("'")
                if val:
                    return val

    raise AlfredVintageError(
        "FRED_API_KEY not found in environment or local .env; cannot fetch genuine ALFRED vintages."
    )


def _upsert_manifest(
    manifest_path: Path,
    new_entries: list[dict[str, Any]],
    retrieved_at_utc: str,
    lock: ProtocolLock,
    repo_root: Path,
) -> tuple[str, str]:
    """Upsert ALFRED metadata entries into data_manifest.json and validate schema."""
    if not manifest_path.is_file():
        raise AlfredVintageError(f"Existing data manifest not found: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("protocol_lock_sha256") != lock.sha256:
        raise AlfredVintageError("Existing data_manifest.json protocol_lock_sha256 mismatch")

    req_lock = repo_root / "requirements.lock"
    if not req_lock.is_file():
        raise AlfredVintageError(f"requirements.lock not found: {req_lock}")
    manifest["requirements_lock_sha256"] = sha256_file(req_lock)

    alfred_note = (
        "ALFRED DTB3/T10Y2Y genuine historical vintages "
        "(vendor_vintage, output_type=1, lag=NYSE(t-2))"
    )
    existing_adj = str(manifest.get("adjustment_settings", "")).strip()
    if alfred_note not in existing_adj:
        manifest["adjustment_settings"] = f"{existing_adj}; {alfred_note}" if existing_adj else alfred_note

    by_path: dict[str, dict[str, Any]] = {e["path"]: e for e in manifest.get("files", [])}
    for entry in new_entries:
        by_path[entry["path"]] = entry

    partition_order = {"vault_heldout": 0, "warmup": 1, "synthetic_fixture": 2}
    manifest["files"] = sorted(
        by_path.values(),
        key=lambda e: (partition_order.get(e["partition"], 9), e["path"]),
    )
    manifest["retrieved_at_utc"] = retrieved_at_utc

    validate_data_manifest(manifest)

    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return sha256_file(manifest_path), content_sha256(manifest)


def _render_alfred_freeze_section(
    summaries: list[AlfredSeriesSummary],
    *,
    retrieved_at_utc: str,
    fetch_start: str,
    sample_end: str,
    warmup_end: str,
    manifest_file_sha: str,
    manifest_content_sha: str,
) -> str:
    lines = [
        ALFRED_SECTION_HEADING,
        "",
        "Appended by `scripts/fetch_and_vault_alfred.py` (Phase 1, Step 3). Contains **only** vintage custody metadata, SHA-256 checksums, calendar alignment counts, and missing-release carry-forward diagnostics. Zero 2018-2026 macro rate values or summaries appear below.",
        "",
        "- **ALFRED Retrieval UTC Timestamp:** `" + retrieved_at_utc + "`",
        "- **Provenance Classification:** Genuine historical ALFRED vintages (`vendor_vintage`, FRED API `output_type=1`, preserving `observation_date`, `vintage_date`/`realtime_start`, `realtime_end`, and raw `'.'` missing releases). Naive shifting of latest-revised FRED series is strictly forbidden (`cash_and_macro.naive_fred_shift_allowed = false`).",
        f"- **Query Window:** `observation_start={fetch_start}` (31-calendar-day pre-buffer prior to `2014-09-01` for the `NYSE(t-2)` lag on `2014-09-02`), `observation_end={sample_end}`, `realtime_start={fetch_start}`, `realtime_end={sample_end}`.",
        f"- **Point-in-Time As-Of Rule:** For every official `XNYS` session `t`, compute `cutoff = NYSE(t - 2)` (strictly two prior NYSE trading sessions, never calendar days) and select the latest finite active observation satisfying `observation_date <= cutoff` AND `vintage_date <= cutoff` (`CARRY_FORWARD_LATEST_PIT_VINTAGE` over missing releases).",
        f"- **Updated Manifest (`data/data_manifest.json`) Content SHA-256 (runtime timestamps excluded):** `{manifest_content_sha}`",
        f"- **Updated Manifest (`data/data_manifest.json`) File Bytes SHA-256:** `{manifest_file_sha}`",
        "",
        "### 7.1 Vintage History & Point-in-Time Alignment Coverage",
        "",
        "| Series | Raw Vintage Rows | Distinct Obs Dates | Distinct Vintage Dates | Revised Obs Dates (>1 Vintage) | Raw `.` Missing Releases | Full XNYS Aligned (`2014-09-02..2026-11-30`) | Full Carry-Forward Sessions | Full Cutoff-Missing Releases | Warm-Up Aligned (`<= " + warmup_end + "`) | Warm-Up Carry-Forward Sessions | Status |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]

    for s in summaries:
        lines.append(
            f"| `{s.series_id}` | {s.raw_rows} | {s.distinct_obs_dates} | {s.distinct_vintage_dates} | "
            f"{s.revised_obs_dates} | {s.raw_missing_release_rows} | {s.full_aligned_sessions} | "
            f"{s.full_carried_forward_sessions} | {s.full_missing_on_cutoff_sessions} | "
            f"{s.warmup_aligned_sessions} | {s.warmup_carried_forward_sessions} | PASS |"
        )

    lines.extend(
        [
            "",
            "### 7.2 Frozen ALFRED Artifacts (`vault_heldout/vintages/` & `data/warmup/`)",
            "",
            "| Partition | Series | Path | Rows | Date Start | Date End | Bytes | SHA-256 | Exception |",
            "| :--- | :--- | :--- | ---: | :--- | :--- | ---: | :--- | :--- |",
        ]
    )

    for s in summaries:
        for entry in (s.vault_entry, s.warmup_entry):
            lines.append(
                f"| `{entry['partition']}` | `{entry['ticker']}` | `{entry['path']}` | "
                f"{entry['row_count']} | `{entry['date_start']}` | `{entry['date_end']}` | "
                f"{entry['bytes']} | `{entry['sha256']}` | `{entry['exception_code']}` |"
            )

    lines.extend(
        [
            "",
            "### 7.3 Retrieval & Carry-Forward Caveats",
            "",
            "- **Publication Lag Carry-Forward:** Daily H.15 Treasury releases (`DTB3`, `T10Y2Y`) are typically published on the next business day (`vintage_date > observation_date`), and US federal bank holidays (e.g., Columbus Day, Veterans Day) record `'.'` missing releases even when NYSE is open. Because the PIT rule requires BOTH `observation_date <= NYSE(t-2)` AND `vintage_date <= NYSE(t-2)`, every session where `observation_date == NYSE(t-2)` is either unreleased as of `NYSE(t-2)` or marked `'.'` deterministically carries forward the latest finite eligible PIT observation with zero lookahead.",
            "- **Warm-Up Schema Isolation:** Raw `realtime_end` intervals are retained strictly inside `vault_heldout/vintages/{DTB3,T10Y2Y}_vintages.parquet`; warm-up aligned files in `data/warmup/{DTB3,T10Y2Y}_warmup.parquet` contain only `session_date`, `cutoff_date`, `observation_date`, `vintage_date`, `value`, `carried_forward`, and `missing_release_on_cutoff`, with every date strictly `<= 2017-12-29`.",
            "- **API Key Custody:** `FRED_API_KEY` was loaded exclusively at runtime from the gitignored local `.env` file and never printed, committed, or written to logs, manifests, or reports.",
        ]
    )
    return "\n".join(lines) + "\n"


def _append_freeze_report(report_path: Path, section_md: str) -> str:
    if not report_path.is_file():
        raise AlfredVintageError(f"DATA_FREEZE_REPORT.md not found: {report_path}")
    existing = report_path.read_text(encoding="utf-8")
    idx = existing.find(ALFRED_SECTION_HEADING)
    if idx != -1:
        base = existing[:idx].rstrip() + "\n\n"
    else:
        base = existing.rstrip() + "\n\n"
    report_path.write_text(base + section_md, encoding="utf-8")
    return sha256_file(report_path)


def run_fetch_and_vault_alfred(repo_root: Path = REPO_ROOT) -> list[AlfredSeriesSummary]:
    lock = load_protocol_lock(repo_root / "protocol.lock.json")
    contract = load_alfred_contract(lock)
    api_key = _load_fred_api_key(repo_root)

    fetch_start = (
        date.fromisoformat(contract.download_buffer_start) - timedelta(days=PRE_BUFFER_CALENDAR_DAYS)
    ).isoformat()
    sample_end = contract.sample_end
    warmup_end = contract.warmup_end

    full_sessions = xnys_sessions(contract.download_buffer_start, sample_end, lock=lock)
    warmup_sessions = [d for d in full_sessions if d.isoformat() <= warmup_end]
    if not full_sessions or not warmup_sessions:
        raise AlfredVintageError("Empty XNYS session schedule for ALFRED alignment")

    vault_vintages_dir = repo_root / str(lock.get("isolation_and_audit.heldout_vault_dir")) / "vintages"
    warmup_dir = repo_root / "data" / "warmup"
    vault_vintages_dir.mkdir(parents=True, exist_ok=True)
    warmup_dir.mkdir(parents=True, exist_ok=True)

    retrieved_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    summaries: list[AlfredSeriesSummary] = []
    manifest_entries: list[dict[str, Any]] = []

    for series_id in contract.series:
        raw_df = fetch_alfred_series_vintages(
            series_id,
            api_key,
            observation_start=fetch_start,
            observation_end=sample_end,
            realtime_start=fetch_start,
            realtime_end=sample_end,
        )

        # Full-span PIT alignment check in memory (zero 2018-2026 values logged)
        aligned_full = join_alfred_pit(raw_df, full_sessions, lock=lock)
        if len(aligned_full) != len(full_sessions):
            raise AlfredVintageError(
                f"{series_id}: aligned session count {len(aligned_full)} != expected {len(full_sessions)}"
            )
        if aligned_full["value"].isna().any():
            raise AlfredVintageError(f"{series_id}: NaN present after PIT join")
        if (aligned_full["observation_date"] > aligned_full["cutoff_date"]).any():
            raise AlfredVintageError(f"{series_id}: observation_date > cutoff_date violation")
        if (aligned_full["vintage_date"] > aligned_full["cutoff_date"]).any():
            raise AlfredVintageError(f"{series_id}: vintage_date > cutoff_date violation")

        # Save full raw ALFRED vintage history strictly inside vault_heldout/vintages/
        vault_path = vault_vintages_dir / f"{series_id}_vintages.parquet"
        raw_df.to_parquet(vault_path, index=False, compression="snappy")

        # Export warm-up-only (<= warmup_end) aligned PIT slice to data/warmup/
        aligned_warmup = aligned_full.loc[aligned_full["session_date"] <= warmup_end].reset_index(drop=True)
        if len(aligned_warmup) != len(warmup_sessions):
            raise AlfredVintageError(
                f"{series_id}: warm-up row count {len(aligned_warmup)} != expected {len(warmup_sessions)}"
            )
        for dt_col in ("session_date", "cutoff_date", "observation_date", "vintage_date"):
            if str(aligned_warmup[dt_col].max()) > warmup_end:
                raise AlfredVintageError(
                    f"{series_id}: warm-up column {dt_col} exceeds warmup_end ({warmup_end})"
                )

        warmup_path = warmup_dir / f"{series_id}_warmup.parquet"
        aligned_warmup.to_parquet(warmup_path, index=False, compression="snappy")

        vault_rel = vault_path.relative_to(repo_root).as_posix()
        warmup_rel = warmup_path.relative_to(repo_root).as_posix()

        vault_entry = {
            "path": vault_rel,
            "sha256": sha256_file(vault_path),
            "bytes": int(vault_path.stat().st_size),
            "partition": "vault_heldout",
            "ticker": series_id,
            "row_count": int(len(raw_df)),
            "date_start": str(raw_df["observation_date"].min()),
            "date_end": str(raw_df["observation_date"].max()),
            "exception_code": "NONE",
        }
        warmup_entry = {
            "path": warmup_rel,
            "sha256": sha256_file(warmup_path),
            "bytes": int(warmup_path.stat().st_size),
            "partition": "warmup",
            "ticker": series_id,
            "row_count": int(len(aligned_warmup)),
            "date_start": str(aligned_warmup["session_date"].min()),
            "date_end": str(aligned_warmup["session_date"].max()),
            "exception_code": "NONE",
        }
        manifest_entries.extend([vault_entry, warmup_entry])

        obs_counts = raw_df.groupby("observation_date").size()
        revised_obs = int((obs_counts > 1).sum())

        summaries.append(
            AlfredSeriesSummary(
                series_id=series_id,
                raw_rows=int(len(raw_df)),
                distinct_obs_dates=int(raw_df["observation_date"].nunique()),
                distinct_vintage_dates=int(raw_df["vintage_date"].nunique()),
                revised_obs_dates=revised_obs,
                raw_missing_release_rows=int(raw_df["is_missing_release"].sum()),
                raw_obs_start=str(raw_df["observation_date"].min()),
                raw_obs_end=str(raw_df["observation_date"].max()),
                raw_vintage_start=str(raw_df["vintage_date"].min()),
                raw_vintage_end=str(raw_df["vintage_date"].max()),
                full_aligned_sessions=int(len(aligned_full)),
                full_carried_forward_sessions=int(aligned_full["carried_forward"].sum()),
                full_missing_on_cutoff_sessions=int(aligned_full["missing_release_on_cutoff"].sum()),
                warmup_aligned_sessions=int(len(aligned_warmup)),
                warmup_carried_forward_sessions=int(aligned_warmup["carried_forward"].sum()),
                warmup_missing_on_cutoff_sessions=int(aligned_warmup["missing_release_on_cutoff"].sum()),
                warmup_date_start=str(aligned_warmup["session_date"].min()),
                warmup_date_end=str(aligned_warmup["session_date"].max()),
                vault_entry=vault_entry,
                warmup_entry=warmup_entry,
            )
        )

    manifest_file_sha, manifest_content_sha = _upsert_manifest(
        repo_root / "data" / "data_manifest.json",
        manifest_entries,
        retrieved_at_utc,
        lock,
        repo_root,
    )

    section_md = _render_alfred_freeze_section(
        summaries,
        retrieved_at_utc=retrieved_at_utc,
        fetch_start=fetch_start,
        sample_end=sample_end,
        warmup_end=warmup_end,
        manifest_file_sha=manifest_file_sha,
        manifest_content_sha=manifest_content_sha,
    )
    report_sha = _append_freeze_report(repo_root / "reports" / "phase1" / "DATA_FREEZE_REPORT.md", section_md)

    print("=== ALFRED Point-in-Time Vintage Freeze Complete (Metadata Only) ===")
    print(f"retrieved_at_utc: {retrieved_at_utc}")
    for s in summaries:
        print(
            f"  {s.series_id}: raw_rows={s.raw_rows}, distinct_obs={s.distinct_obs_dates}, "
            f"distinct_vintages={s.distinct_vintage_dates}, revised_obs={s.revised_obs_dates}, "
            f"raw_missing={s.raw_missing_release_rows}, full_aligned={s.full_aligned_sessions}, "
            f"full_cf={s.full_carried_forward_sessions}, warmup_aligned={s.warmup_aligned_sessions}, "
            f"vault_sha256={s.vault_entry['sha256']}, warmup_sha256={s.warmup_entry['sha256']}"
        )
    print(f"data_manifest_file_sha256: {manifest_file_sha}")
    print(f"data_manifest_content_sha256: {manifest_content_sha}")
    print(f"data_freeze_report_sha256: {report_sha}")
    return summaries


def main() -> int:
    try:
        run_fetch_and_vault_alfred()
    except Exception as exc:
        print(f"ALFRED FREEZE FAILED: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
