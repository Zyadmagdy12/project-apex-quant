"""Verify dev/held-out vault isolation and scan the workspace for leaks.

Usage (from repo root):
    PYTHONPATH=src .venv\\Scripts\\python.exe scripts/verify_dev_isolation.py

Exits 0 ONLY when:
1. Real dev-mode read attempts targeting ``vault_heldout/`` raise
   :class:`apex_quant.isolation.VaultIsolationError`, AND
2. The workspace leak scan reports zero NVDA artifacts, zero 2018-2026
   held-out market rows or price/return summaries outside ``vault_heldout/``,
   and valid ``.gitignore`` vault blocking rules.

Exits 1 on any breach or scan failure.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Callable

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from apex_quant.isolation import (  # noqa: E402
    VaultIsolationError,
    dev_open,
    dev_read_parquet,
    get_effective_env,
    load_isolation_policy,
    scan_workspace_leaks,
)
from apex_quant.protocol_loader import REPO_ROOT  # noqa: E402


def _attempt_denied_read(label: str, action: Callable[[], object]) -> tuple[bool, str]:
    """Execute a dev-mode read attempt that MUST raise VaultIsolationError."""
    try:
        result = action()
    except VaultIsolationError as exc:
        trace = traceback.format_exc().rstrip()
        msg = (
            f"[DENIED-READ OK] {label}\n"
            f"  Exception: {type(exc).__name__}: {exc}\n"
            f"  Trace:\n"
            + "\n".join(f"    {line}" for line in trace.splitlines())
        )
        return True, msg
    except Exception as exc:
        trace = traceback.format_exc().rstrip()
        msg = (
            f"[BREACH / WRONG ERROR] {label} raised {type(exc).__name__} instead of VaultIsolationError: {exc}\n"
            + "\n".join(f"    {line}" for line in trace.splitlines())
        )
        return False, msg

    # Never inspect or retain contents if a broken guard returned a handle or DataFrame.
    close_fn = getattr(result, "close", None)
    if callable(close_fn):
        close_fn()
    return False, f"[BREACH] {label} succeeded WITHOUT raising VaultIsolationError!"


def run_verification(repo_root: Path | None = None) -> tuple[bool, str]:
    """Run denied-read enforcement checks and workspace leak scan; return (passed, report_text)."""
    root = (REPO_ROOT if repo_root is None else repo_root).resolve()
    local_lock = root / "protocol.lock.json"
    policy = load_isolation_policy(local_lock if local_lock.is_file() else None)
    effective_env = get_effective_env()

    lines: list[str] = [
        "=== Project Apex Dev Isolation Verification ===",
        f"repo_root: {root}",
        f"protocol_lock_sha256: {policy.protocol_lock_sha256}",
        f"isolation_and_audit.heldout_vault_dir: {policy.heldout_vault_dir}",
        f"isolation_and_audit.dev_read_vault_behavior: {policy.dev_read_vault_behavior}",
        f"calendar.warmup_end: {policy.warmup_end}",
        f"effective_APEX_ENV: {effective_env!r}",
        "",
        "--- 1. Denied-Read Enforcement Checks ---",
    ]

    vault_nvda = root / policy.heldout_vault_dir / "raw" / "NVDA.parquet"
    traversal_nvda = root / "data" / ".." / policy.heldout_vault_dir / "raw" / "NVDA.parquet"
    vault_readme = root / policy.heldout_vault_dir / "README_VAULT_POLICY.md"

    attempts: list[tuple[str, Callable[[], object]]] = [
        (
            f"dev_read_parquet({policy.heldout_vault_dir}/raw/NVDA.parquet)",
            lambda: dev_read_parquet(vault_nvda, repo_root=root),
        ),
        (
            f"dev_read_parquet(data/../{policy.heldout_vault_dir}/raw/NVDA.parquet)",
            lambda: dev_read_parquet(traversal_nvda, repo_root=root),
        ),
        (
            f"dev_open({policy.heldout_vault_dir}/README_VAULT_POLICY.md)",
            lambda: dev_open(vault_readme, "r", encoding="utf-8", repo_root=root),
        ),
    ]

    enforcement_passed = True
    for label, fn in attempts:
        ok, detail = _attempt_denied_read(label, fn)
        enforcement_passed = enforcement_passed and ok
        lines.append(detail)

    lines.extend(["", "--- 2. Workspace Leak Scan (Outside Held-Out Vault) ---"])
    scan = scan_workspace_leaks(repo_root=root)
    lines.append(f"files_scanned: {scan.files_scanned}")
    lines.append(f"gitignore_ok: {scan.gitignore_ok}")
    lines.append(f"data_files_checked ({len(scan.data_files_checked)}): {list(scan.data_files_checked)}")
    lines.append(f"data_max_dates (warmup_end <= {policy.warmup_end}): {dict(scan.data_max_dates)}")
    lines.append(f"output_files_checked ({len(scan.output_files_checked)}): {list(scan.output_files_checked)}")
    lines.append(f"report_files_checked ({len(scan.report_files_checked)}): {list(scan.report_files_checked)}")

    if scan.findings:
        lines.append(f"leak_findings ({len(scan.findings)}):")
        for finding in scan.findings:
            lines.append(f"  [BREACH:{finding.category}] {finding.path}: {finding.detail}")
    else:
        lines.append("leak_findings (0): NONE")

    passed = enforcement_passed and scan.passed
    lines.extend(["", f"VERDICT: {'PASS' if passed else 'FAIL'}"])
    return passed, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify dev/vault isolation and scan for held-out leaks.")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Optional repository root override (defaults to protocol_loader.REPO_ROOT).",
    )
    args = parser.parse_args(argv)
    try:
        passed, report = run_verification(repo_root=args.repo_root)
    except Exception as exc:
        print(f"VERDICT: FAIL\nUnexpected error during isolation verification: {exc}", file=sys.stderr)
        return 1
    print(report)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
