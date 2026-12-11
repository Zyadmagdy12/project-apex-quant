"""Dev / held-out vault isolation guard and workspace leak scanner.

Enforces ``protocol.lock.json`` isolation rules:
- Dev mode (``APEX_ENV != "heldout_locked_runner"``, default ``"dev"``) must
  never access anything inside ``isolation_and_audit.heldout_vault_dir``
  (``HARD_ERROR`` via :class:`VaultIsolationError`).
- Outside the held-out vault, zero real NVDA metrics/plots/data files and zero
  2018-2026 market data rows or price/return summaries may exist during dev
  phases (max market date in ``data/`` <= ``calendar.warmup_end``).
"""

from __future__ import annotations

import json
import os
import re
import struct
import zlib
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Mapping

from .manifest import content_sha256, is_runtime_key, validate_data_manifest
from .protocol_loader import REPO_ROOT, load_protocol_lock

HELDOUT_ENV_VAR = "APEX_ENV"
HELDOUT_RUNNER_ENV_VALUE = "heldout_locked_runner"
DEFAULT_DEV_ENV = "dev"

EXCLUDED_WALK_DIRS: frozenset[str] = frozenset({".git", ".venv", "__pycache__"})
ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4}-\d{2}-\d{2})(?!\d)")
DATE_COL_KEYWORDS: tuple[str, ...] = (
    "date",
    "dt",
    "day",
    "session",
    "timestamp",
    "time",
    "freeze",
    "entry",
    "exit",
    "vintage",
    "obs",
)
PRICE_RETURN_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "adj_close",
        "adj close",
        "close",
        "open",
        "high",
        "low",
        "volume",
        "price",
        "prices",
        "return",
        "returns",
        "mean_return",
        "total_return",
        "cumulative_return",
        "cum_return",
        "annualized_return",
        "cagr",
        "sharpe",
        "volatility",
        "ann_vol",
        "max_drawdown",
        "price_min",
        "price_max",
        "price_mean",
        "r2",
        "r2_vs_last_price",
        "rmse",
        "mse",
        "mae",
        "qlike",
        "ohlcv",
    }
)
SCHEDULE_FORBIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "open",
        "high",
        "low",
        "close",
        "adj close",
        "adj_close",
        "volume",
        "price",
        "return",
        "ret",
        "nvda",
    }
)
SAFE_PROTOCOL_EXACT_DATES: frozenset[str] = frozenset(
    {
        "2018-01-02",
        "2018-01-03",
        "2018-01-04",
        "2018-01-05",
        "2018-01-08",
        "2018-01-09",
        "2018-01-10",
        "2018-12-05",
        "2020-01-21",
        "2020-01-22",
        "2020-01-28",
        "2020-01-29",
        "2020-02-04",
        "2020-02-05",
        "2020-02-12",
        "2025-01-09",
        "2026-11-16",
        "2026-11-17",
        "2026-11-24",
        "2026-11-30",
    }
)
NEGATION_OR_METADATA_MARKERS: tuple[str, ...] = (
    "no real nvda",
    "zero real nvda",
    "nvda locked",
    "nvda withheld",
    "forbidden",
    "vault_heldout/",
    "readme_vault_policy",
    "synthetic",
    "template",
    "placeholder",
    "corp-action",
    "corporate-action",
    "corporate_action",
    "discrepancy",
    "reconcil",
    "residual",
    "mismatch",
    "tolerance",
    "split basis",
    "auto_adjust",
    "sha256",
    "sha-256",
    "no 2018",
    "zero 2018",
    "excluded",
    "blocked",
    "denied",
    "never ",
    "without ",
    "requirements",
    "protocol.lock",
    "data_freeze_report",
    "isolation_proof",
)
REPORT_METRIC_LINE_RE = re.compile(
    r"(?:\br\^?2(?:_vs_last_price)?\b|r²|\bsharpe\b|\bcagr\b|\bmean[_ ]return\b|\btotal[_ ]return\b|"
    r"\bcumulative[_ ]return\b|\bannualized[_ ]return\b|\badj[_ ]close\b|\bclose[_ ]price\b|"
    r"\bmin[_ ]price\b|\bmax[_ ]price\b|\bvolatility\b|\bmax[_ ]drawdown\b|\bqlike\b|\brmse\b|"
    r"\bmse\b|\bmae\b|\breturn\s*[=:])",
    re.IGNORECASE,
)
NUMERIC_VALUE_RE = re.compile(r"(?:[=:|]\s*|\s)[-+]?\d+(?:\.\d+)?%?(?![-\d])")
HELDOUT_YEAR_SPAN_RE = re.compile(r"\b20(?:1[89]|2[0-6])\b")
HELDOUT_DATE_RE = re.compile(r"(?<!\d)(20(?:1[89]|2[0-6])-\d{2}-\d{2})(?!\d)")
SAFE_PHASE1_PLOT_BANNERS: tuple[str, ...] = (
    "SYNTHETIC RANDOM WALK TEMPLATE ONLY",
    "REAL NVDA LOCKED UNTIL POST-PHASE 4B",
)
SIGNED_VECTOR_STATUS = "SIGNED_READ_ONLY_DO_NOT_EDIT_EXPECTED_VALUES"
SIGNED_VECTOR_PROVENANCE = "SYNTHETIC_HAND_CONSTRUCTED_NOT_MARKET_DATA_NO_VAULT_ACCESS"
SIGNED_VECTOR_REL_RE = re.compile(r"^data/test_vectors/[^/]+_vector\.json$")
NVDA_TOKEN_RE = re.compile(r"\bnvda\b", re.IGNORECASE)
SYNTHETIC_TABLE_HEADING_RE = re.compile(r"^\s{0,3}###\s+Synthetic table\b", re.IGNORECASE)
MARKDOWN_TABLE_ROW_RE = re.compile(r"^\s*\|")


class VaultIsolationError(PermissionError):
    """Raised when dev code attempts to target or read inside ``vault_heldout/``."""


@dataclass(frozen=True)
class IsolationPolicy:
    """Protocol-locked isolation parameters loaded from ``protocol.lock.json``."""

    heldout_vault_dir: str
    dev_read_vault_behavior: str
    warmup_end: str
    warmup_end_date: date
    real_nvda_before_4b: str
    protocol_lock_sha256: str


@dataclass(frozen=True)
class LeakFinding:
    """Single isolation or workspace-leak violation detected by the scanner."""

    category: str
    path: str
    detail: str


@dataclass(frozen=True)
class WorkspaceScanResult:
    """Structured outcome of :func:`scan_workspace_leaks`."""

    repo_root: Path
    warmup_end: str
    heldout_vault_dir: str
    files_scanned: int
    data_files_checked: tuple[str, ...]
    data_max_dates: Mapping[str, str]
    output_files_checked: tuple[str, ...]
    report_files_checked: tuple[str, ...]
    gitignore_ok: bool
    findings: tuple[LeakFinding, ...]

    @property
    def passed(self) -> bool:
        return self.gitignore_ok and not self.findings


def load_isolation_policy(protocol_path: str | Path | None = None) -> IsolationPolicy:
    """Load and validate isolation settings from ``protocol.lock.json``."""
    lock = load_protocol_lock() if protocol_path is None else load_protocol_lock(protocol_path)
    heldout_vault_dir = str(lock.get("isolation_and_audit.heldout_vault_dir"))
    behavior = str(lock.get("isolation_and_audit.dev_read_vault_behavior"))
    warmup_end = str(lock.get("calendar.warmup_end"))
    real_nvda_before_4b = str(lock.get("isolation_and_audit.real_nvda_metrics_or_plots_before_phase_4b"))
    if behavior != "HARD_ERROR":
        raise VaultIsolationError(f"Unsupported dev_read_vault_behavior: {behavior!r}")
    return IsolationPolicy(
        heldout_vault_dir=heldout_vault_dir,
        dev_read_vault_behavior=behavior,
        warmup_end=warmup_end,
        warmup_end_date=date.fromisoformat(warmup_end),
        real_nvda_before_4b=real_nvda_before_4b,
        protocol_lock_sha256=lock.sha256,
    )


def get_effective_env(env: str | Mapping[str, str] | None = None) -> str:
    """Return effective ``APEX_ENV`` value, defaulting fail-closed to ``"dev"``."""
    if env is None:
        return os.environ.get(HELDOUT_ENV_VAR, DEFAULT_DEV_ENV)
    if isinstance(env, Mapping):
        raw = env.get(HELDOUT_ENV_VAR, DEFAULT_DEV_ENV)
        return DEFAULT_DEV_ENV if raw is None else str(raw)
    if isinstance(env, str):
        return env
    raise TypeError(f"env must be str, Mapping, or None, got {type(env).__name__}")


def is_dev_mode(env: str | Mapping[str, str] | None = None) -> bool:
    """Return True unless ``APEX_ENV`` is exactly ``"heldout_locked_runner"``."""
    return get_effective_env(env) != HELDOUT_RUNNER_ENV_VALUE


def _strip_win_extended_prefix(path: Path) -> Path:
    raw = str(path)
    if raw.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + raw[len("\\\\?\\UNC\\") :])
    if raw.startswith("\\\\?\\"):
        return Path(raw[len("\\\\?\\") :])
    return path


def _canonicalize_resolved(path: Path) -> Path:
    return _strip_win_extended_prefix(path.resolve(strict=False))


def _norm_compare(path: Path) -> Path:
    return Path(os.path.normcase(str(_strip_win_extended_prefix(path))))


def _is_within(candidate: Path, directory: Path) -> bool:
    cand_cmp = _norm_compare(candidate)
    dir_cmp = _norm_compare(directory)
    return cand_cmp == dir_cmp or cand_cmp.is_relative_to(dir_cmp)


def _policy_for_root(root: Path) -> IsolationPolicy:
    local_lock = root / "protocol.lock.json"
    if local_lock.is_file() and _norm_compare(_canonicalize_resolved(root)) != _norm_compare(_canonicalize_resolved(REPO_ROOT)):
        return load_isolation_policy(local_lock)
    return load_isolation_policy()


def assert_dev_path_allowed(
    path: str | os.PathLike[str],
    env: str | Mapping[str, str] | None = None,
    *,
    repo_root: str | Path | None = None,
) -> Path:
    """Resolve symlinks/junctions and ``..`` segments; forbid dev reads inside ``vault_heldout/``.

    Returns the resolved target :class:`Path` (anchored to CWD for relative paths)
    when permitted. Raises :class:`VaultIsolationError` whenever dev mode
    (``APEX_ENV != "heldout_locked_runner"``) targets anything inside the
    protocol-locked held-out vault directory.
    """
    if path is None:
        raise TypeError("path must not be None")
    raw_str = os.fspath(path)
    if not isinstance(raw_str, str):
        raise TypeError(f"path must be str or PathLike[str], got {type(raw_str).__name__}")
    if not raw_str.strip():
        raise ValueError("path must not be empty")

    root = _canonicalize_resolved(Path(REPO_ROOT if repo_root is None else repo_root))
    policy = _policy_for_root(root)

    protected_vaults: list[Path] = [_canonicalize_resolved(root / policy.heldout_vault_dir)]
    default_vault = _canonicalize_resolved(REPO_ROOT / policy.heldout_vault_dir)
    if _norm_compare(default_vault) != _norm_compare(protected_vaults[0]):
        protected_vaults.append(default_vault)

    raw_path = Path(raw_str)
    if raw_path.is_absolute():
        cwd_resolved = _canonicalize_resolved(raw_path)
        candidates = [cwd_resolved]
    else:
        cwd_resolved = _canonicalize_resolved(Path.cwd() / raw_path)
        repo_resolved = _canonicalize_resolved(root / raw_path)
        candidates = [cwd_resolved]
        if _norm_compare(repo_resolved) != _norm_compare(cwd_resolved):
            candidates.append(repo_resolved)

    effective_env = get_effective_env(env)
    if is_dev_mode(effective_env):
        for cand in candidates:
            for vault_dir in protected_vaults:
                if _is_within(cand, vault_dir):
                    raise VaultIsolationError(
                        f"Dev-mode access denied ({policy.dev_read_vault_behavior}): "
                        f"resolved target {str(cand)!r} falls inside held-out vault {str(vault_dir)!r} "
                        f"(APEX_ENV={effective_env!r})."
                    )
    return cwd_resolved


def dev_open(
    path: str | os.PathLike[str],
    mode: str = "r",
    *args: Any,
    env: str | Mapping[str, str] | None = None,
    repo_root: str | Path | None = None,
    **kwargs: Any,
):
    """Guarded replacement for :func:`open` that blocks dev-mode reads in ``vault_heldout/``."""
    assert_dev_path_allowed(path, env=env, repo_root=repo_root)
    return open(path, mode, *args, **kwargs)


def dev_read_parquet(
    path: str | os.PathLike[str],
    *args: Any,
    env: str | Mapping[str, str] | None = None,
    repo_root: str | Path | None = None,
    **kwargs: Any,
):
    """Guarded replacement for :func:`pandas.read_parquet` blocking ``vault_heldout/`` in dev mode."""
    assert_dev_path_allowed(path, env=env, repo_root=repo_root)
    import pandas as pd

    return pd.read_parquet(path, *args, **kwargs)


def _check_gitignore(root: Path, heldout_vault_dir: str) -> tuple[bool, list[LeakFinding]]:
    gitignore_path = root / ".gitignore"
    findings: list[LeakFinding] = []
    if not gitignore_path.is_file():
        findings.append(LeakFinding("gitignore_policy", ".gitignore", ".gitignore file is missing"))
        return False, findings

    lines = [
        line.strip()
        for line in gitignore_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    block_rule = f"{heldout_vault_dir}/*"
    allow_readme = f"!{heldout_vault_dir}/README_VAULT_POLICY.md"
    dir_ignore_rule = f"{heldout_vault_dir}/"

    if dir_ignore_rule in lines:
        findings.append(
            LeakFinding(
                "gitignore_policy",
                ".gitignore",
                f"Uses {dir_ignore_rule!r} which prevents unignoring README_VAULT_POLICY.md; expected {block_rule!r}",
            )
        )

    block_indices = [i for i, ln in enumerate(lines) if ln == block_rule]
    allow_indices = [i for i, ln in enumerate(lines) if ln == allow_readme]
    if not block_indices:
        findings.append(LeakFinding("gitignore_policy", ".gitignore", f"Missing required ignore rule {block_rule!r}"))
    if not allow_indices:
        findings.append(LeakFinding("gitignore_policy", ".gitignore", f"Missing required exception rule {allow_readme!r}"))

    if block_indices and allow_indices:
        first_block = block_indices[0]
        last_allow = allow_indices[-1]
        if last_allow < first_block:
            findings.append(
                LeakFinding(
                    "gitignore_policy",
                    ".gitignore",
                    f"{allow_readme!r} must appear after {block_rule!r}",
                )
            )
        if any(i > last_allow for i in block_indices):
            findings.append(
                LeakFinding(
                    "gitignore_policy",
                    ".gitignore",
                    f"{block_rule!r} appears after {allow_readme!r} and re-ignores README_VAULT_POLICY.md",
                )
            )

    for ln in lines:
        if ln.startswith(f"!{heldout_vault_dir}/") and ln != allow_readme:
            findings.append(
                LeakFinding(
                    "gitignore_policy",
                    ".gitignore",
                    f"Unexpected vault unignore rule {ln!r}; only {allow_readme!r} may be unignored",
                )
            )

    return not findings, findings


def _parse_iso_dates_from_text(text: str) -> list[date]:
    out: list[date] = []
    for match in ISO_DATE_RE.findall(text):
        try:
            out.append(date.fromisoformat(match))
        except ValueError:
            continue
    return out


def _extract_dates_from_series(series, col_name: str) -> list[date]:
    import pandas as pd

    dates: list[date] = []
    if isinstance(series.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(series.dtype):
        parsed = pd.to_datetime(series, errors="coerce").dropna()
        return [ts.date() for ts in parsed]

    if len(series) == 0:
        return dates

    sample = series.dropna()
    if len(sample) == 0:
        return dates

    first_val = sample.iloc[0]
    if isinstance(first_val, (date, datetime)):
        for v in sample:
            if isinstance(v, datetime):
                dates.append(v.date())
            elif isinstance(v, date):
                dates.append(v)
        return dates

    col_lower = str(col_name).lower()
    looks_like_date_col = any(k in col_lower for k in DATE_COL_KEYWORDS)
    if pd.api.types.is_object_dtype(series.dtype) or pd.api.types.is_string_dtype(series.dtype):
        if looks_like_date_col or (isinstance(first_val, str) and ISO_DATE_RE.search(first_val)):
            for v in sample.astype(str):
                dates.extend(_parse_iso_dates_from_text(v))
            if not dates and looks_like_date_col:
                parsed = pd.to_datetime(sample, errors="coerce").dropna()
                dates.extend(ts.date() for ts in parsed)
    return dates


def _inspect_tabular_for_dates_and_nvda(
    df,
    rel: str,
    warmup_end_date: date,
    *,
    is_schedule: bool = False,
) -> tuple[list[LeakFinding], str | None]:
    findings: list[LeakFinding] = []
    cols_lower = {str(c).strip().lower() for c in df.columns}
    if is_schedule:
        bad_cols = sorted(cols_lower & SCHEDULE_FORBIDDEN_COLUMNS)
        if bad_cols:
            findings.append(
                LeakFinding(
                    "heldout_data_date",
                    rel,
                    f"schedules.parquet contains forbidden market columns: {bad_cols}",
                )
            )
    else:
        nvda_cols = [str(c) for c in df.columns if "nvda" in str(c).lower()]
        if nvda_cols:
            findings.append(LeakFinding("nvda_artifact", rel, f"NVDA-named columns present: {nvda_cols}"))

    # Check ticker/symbol values for NVDA even inside schedules.parquet
    for col in df.columns:
        col_l = str(col).strip().lower()
        if col_l in {"ticker", "symbol", "asset"}:
            vals = {str(v).strip().upper() for v in df[col].dropna().unique()}
            if "NVDA" in vals:
                findings.append(LeakFinding("nvda_artifact", rel, f"Column {col!r} contains NVDA rows"))

    if is_schedule:
        return findings, None

    all_dates: list[date] = []
    # Check index
    idx_name = str(df.index.name or "")
    if hasattr(df.index, "to_series"):
        idx_series = df.index.to_series()
        all_dates.extend(_extract_dates_from_series(idx_series, idx_name or "index"))

    for col in df.columns:
        all_dates.extend(_extract_dates_from_series(df[col], str(col)))

    max_date_iso: str | None = None
    if all_dates:
        max_dt = max(all_dates)
        max_date_iso = max_dt.isoformat()
        if max_dt > warmup_end_date:
            findings.append(
                LeakFinding(
                    "heldout_data_date",
                    rel,
                    f"Max date {max_date_iso} exceeds warmup_end {warmup_end_date.isoformat()}",
                )
            )
    return findings, max_date_iso


def _payload_mentions_nvda(node: Any) -> bool:
    """Return True if any JSON key or string leaf names NVDA."""
    if isinstance(node, dict):
        for key, value in node.items():
            if "nvda" in str(key).lower():
                return True
            if _payload_mentions_nvda(value):
                return True
        return False
    if isinstance(node, list):
        return any(_payload_mentions_nvda(item) for item in node)
    if isinstance(node, str):
        return NVDA_TOKEN_RE.search(node) is not None
    return False


def _is_signed_synthetic_vector(rel: str, payload: Any) -> bool:
    """True only when ALL four signed-synthetic-vector conditions hold.

    Any failure falls through to normal leak detection; this is never an allowlist.
    """
    if not isinstance(payload, dict):
        return False
    if SIGNED_VECTOR_REL_RE.match(rel) is None:
        return False
    if "nvda" in rel.lower():
        return False
    if payload.get("status") != SIGNED_VECTOR_STATUS:
        return False
    if payload.get("data_provenance") != SIGNED_VECTOR_PROVENANCE:
        return False
    stored = payload.get("vector_sha256")
    if not isinstance(stored, str) or re.fullmatch(r"[0-9a-f]{64}", stored) is None:
        return False
    body = {k: v for k, v in payload.items() if k != "vector_sha256"}
    try:
        if content_sha256(body) != stored:
            return False
    except Exception:
        return False
    return not _payload_mentions_nvda(body)


def _inspect_json_data_file(
    obj: Any,
    rel: str,
    warmup_end_date: date,
    *,
    is_manifest: bool = False,
) -> list[LeakFinding]:
    if not is_manifest and _is_signed_synthetic_vector(rel, obj):
        return []
    findings: list[LeakFinding] = []
    if is_manifest:
        try:
            validate_data_manifest(obj)
        except Exception as exc:
            findings.append(LeakFinding("manifest_invalid", rel, f"data_manifest.json failed schema validation: {exc}"))
        # Verify no hidden price/return/metric arrays inside manifest
        def _walk_manifest(node: Any, path: str) -> None:
            if isinstance(node, dict):
                for k, v in node.items():
                    if k.strip().lower() in PRICE_RETURN_METRIC_KEYS:
                        findings.append(
                            LeakFinding("heldout_data_date", rel, f"Manifest contains metric/price key {path}.{k}")
                        )
                    _walk_manifest(v, f"{path}.{k}")
            elif isinstance(node, list):
                for idx, item in enumerate(node):
                    _walk_manifest(item, f"{path}[{idx}]")

        _walk_manifest(obj, "$")
        return findings

    def _walk(node: Any, key_name: str, path: str) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                kl = str(k).strip().lower()
                if "nvda" in kl:
                    findings.append(LeakFinding("nvda_artifact", rel, f"NVDA key {path}.{k} in data JSON"))
                if kl in {"ticker", "symbol", "asset"} and isinstance(v, str) and v.strip().upper() == "NVDA":
                    findings.append(LeakFinding("nvda_artifact", rel, f"NVDA value at {path}.{k}"))
                _walk(v, str(k), f"{path}.{k}")
        elif isinstance(node, list):
            for idx, item in enumerate(node):
                _walk(item, key_name, f"{path}[{idx}]")
        elif isinstance(node, str):
            if not is_runtime_key(key_name):
                for dt in _parse_iso_dates_from_text(node):
                    if dt > warmup_end_date:
                        findings.append(
                            LeakFinding(
                                "heldout_data_date",
                                rel,
                                f"Date {dt.isoformat()} at {path} exceeds warmup_end {warmup_end_date.isoformat()}",
                            )
                        )

    _walk(obj, "", "$")
    return findings


def _inspect_structured_output_or_report(path: Path, rel: str, warmup_end_date: date) -> list[LeakFinding]:
    findings: list[LeakFinding] = []
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".csv", ".tsv"}:
        import pandas as pd

        df = pd.read_parquet(path) if suffix == ".parquet" else pd.read_csv(path, sep="\t" if suffix == ".tsv" else ",")
        tab_findings, _ = _inspect_tabular_for_dates_and_nvda(df, rel, warmup_end_date, is_schedule=False)
        findings.extend(tab_findings)
        cols_lower = {str(c).strip().lower() for c in df.columns}
        if cols_lower & PRICE_RETURN_METRIC_KEYS and not findings:
            # Check raw string representation for 2018-2026 period labels like "2018-2026"
            text_blob = df.to_string()
            if HELDOUT_YEAR_SPAN_RE.search(text_blob) and "synthetic" not in rel.lower():
                findings.append(
                    LeakFinding(
                        "heldout_report_or_output",
                        rel,
                        "Tabular output/report contains metric/price columns with 2018-2026 references",
                    )
                )
        return findings

    if suffix in {".json", ".jsonl"}:
        text = path.read_text(encoding="utf-8")
        objs = [json.loads(text)] if suffix == ".json" else [json.loads(ln) for ln in text.splitlines() if ln.strip()]
        for obj in objs:
            is_synthetic = isinstance(obj, dict) and (obj.get("synthetic") is True or obj.get("sample_only") is True)
            keys_found: set[str] = set()
            has_nvda = False
            has_heldout_date = False

            def _scan(node: Any, key_name: str) -> None:
                nonlocal has_nvda, has_heldout_date
                if isinstance(node, dict):
                    for k, v in node.items():
                        kl = str(k).strip().lower()
                        keys_found.add(kl)
                        if "nvda" in kl:
                            has_nvda = True
                        _scan(v, str(k))
                elif isinstance(node, list):
                    for item in node:
                        _scan(item, key_name)
                elif isinstance(node, str):
                    if "nvda" in node.lower() and "locked" not in node.lower() and "forbidden" not in node.lower():
                        has_nvda = True
                    if not is_runtime_key(key_name):
                        for dt in _parse_iso_dates_from_text(node):
                            if dt > warmup_end_date:
                                has_heldout_date = True
                        if HELDOUT_YEAR_SPAN_RE.search(node) and "2018" in node and "2026" in node:
                            has_heldout_date = True

            _scan(obj, "")
            metric_hits = sorted(keys_found & PRICE_RETURN_METRIC_KEYS)
            if has_nvda and metric_hits and not is_synthetic:
                findings.append(
                    LeakFinding(
                        "heldout_report_or_output",
                        rel,
                        f"Non-synthetic NVDA metric/price keys found: {metric_hits}",
                    )
                )
            elif has_heldout_date and metric_hits and not is_synthetic:
                findings.append(
                    LeakFinding(
                        "heldout_report_or_output",
                        rel,
                        f"2018-2026 price/return metric keys found: {metric_hits}",
                    )
                )
    return findings


def _line_has_safe_context(text_lower: str) -> bool:
    return any(marker in text_lower for marker in NEGATION_OR_METADATA_MARKERS)


def _inspect_text_for_leaks(text: str, rel: str) -> list[LeakFinding]:
    findings: list[LeakFinding] = []
    lines = text.splitlines()

    # Detect markdown/CSV tables with date + price/return columns containing 2018-2026 rows.
    # A "### Synthetic table" heading opens a bounded synthetic-context window: only the
    # markdown table directly under it (ending at the next blank or non-table line) is
    # treated as synthetic hand-constructed context. Everything else is scanned normally.
    in_price_table = False
    synthetic_table_pending = False
    synthetic_table_blank_run = 0
    in_synthetic_table = False

    for idx, line in enumerate(lines, start=1):
        low = line.lower()
        stripped = line.strip()

        if SYNTHETIC_TABLE_HEADING_RE.match(line):
            synthetic_table_pending = True
            synthetic_table_blank_run = 0
            in_synthetic_table = False
            in_price_table = False
            continue

        synthetic_row = False
        if in_synthetic_table:
            if not stripped or MARKDOWN_TABLE_ROW_RE.match(line) is None:
                in_synthetic_table = False
            else:
                synthetic_row = True
        elif synthetic_table_pending:
            if not stripped:
                synthetic_table_blank_run += 1
                if synthetic_table_blank_run > 1:
                    synthetic_table_pending = False
                continue
            synthetic_table_pending = False
            if MARKDOWN_TABLE_ROW_RE.match(line) is not None:
                in_synthetic_table = True
                synthetic_row = True

        if (
            not synthetic_row
            and ("|" in line or "," in line)
            and "date" in low
            and any(
                col in low
                for col in ("close", "adj_close", "adj close", "price", "return", "sharpe", "volatility")
            )
        ):
            if not _line_has_safe_context(low):
                in_price_table = True
                continue

        if in_price_table and not synthetic_row:
            if not stripped or stripped.startswith("#"):
                in_price_table = False
            else:
                dt_match = HELDOUT_DATE_RE.search(line)
                if dt_match and dt_match.group(1) not in SAFE_PROTOCOL_EXACT_DATES and not _line_has_safe_context(low):
                    findings.append(
                        LeakFinding(
                            "heldout_report_or_output",
                            rel,
                            f"Line {idx}: held-out market/return table row ({dt_match.group(1)})",
                        )
                    )
                    continue

        if _line_has_safe_context(low):
            continue

        # Synthetic-table rows are exempt only from the date/return-table checks above.
        # NVDA metric statements are still caught even inside a synthetic table.
        if "nvda" in low and REPORT_METRIC_LINE_RE.search(low) and NUMERIC_VALUE_RE.search(low):
            findings.append(
                LeakFinding(
                    "heldout_report_or_output",
                    rel,
                    f"Line {idx}: NVDA metric/price statement outside locked/synthetic context",
                )
            )
            continue

        if synthetic_row:
            continue

        # Check for 2018-2026 price/return statistics
        has_heldout_ref = bool(HELDOUT_DATE_RE.search(line)) or (
            "2018" in low and "2026" in low
        )
        if has_heldout_ref and REPORT_METRIC_LINE_RE.search(low) and NUMERIC_VALUE_RE.search(low):
            # Allow pure protocol milestone dates only if they aren't paired with price/return stats
            dt_matches = HELDOUT_DATE_RE.findall(line)
            if dt_matches and all(d in SAFE_PROTOCOL_EXACT_DATES for d in dt_matches) and "2018-2026" not in low:
                continue
            findings.append(
                LeakFinding(
                    "heldout_report_or_output",
                    rel,
                    f"Line {idx}: 2018-2026 price/return statistic detected",
                )
            )
    return findings


def _extract_pdf_text_chunks(pdf_bytes: bytes) -> str:
    chunks: list[str] = [pdf_bytes.decode("latin-1", errors="ignore")]
    for match in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", pdf_bytes, flags=re.DOTALL):
        raw_stream = match.group(1)
        try:
            decompressed = zlib.decompress(raw_stream)
            chunks.append(decompressed.decode("latin-1", errors="ignore"))
        except zlib.error:
            continue
    return "\n".join(chunks)


def _extract_png_text_chunks(png_bytes: bytes) -> str:
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return ""
    chunks: list[str] = []
    pos = 8
    total = len(png_bytes)
    while pos + 8 <= total:
        length, chunk_type = struct.unpack(">I4s", png_bytes[pos : pos + 8])
        pos += 8
        data = png_bytes[pos : pos + length]
        pos += length + 4  # skip data + CRC
        if chunk_type in {b"tEXt", b"iTXt"}:
            chunks.append(data.decode("utf-8", errors="ignore"))
        elif chunk_type == b"zTXt":
            sep = data.find(b"\x00")
            if sep != -1 and sep + 2 <= len(data):
                key = data[:sep].decode("latin-1", errors="ignore")
                try:
                    val = zlib.decompress(data[sep + 2 :]).decode("utf-8", errors="ignore")
                    chunks.append(f"{key}:{val}")
                except zlib.error:
                    continue
        if chunk_type == b"IEND":
            break
    return "\n".join(chunks)


def _inspect_plot_file(path: Path, rel: str) -> list[LeakFinding]:
    findings: list[LeakFinding] = []
    name_low = path.name.lower()
    is_synthetic_named = "synthetic" in name_low or "template" in name_low
    if not is_synthetic_named and (
        "real_" in name_low
        or "2018_2026" in name_low
        or "2018-2026" in name_low
        or "oos_" in name_low
        or "nvda" in name_low
    ):
        findings.append(
            LeakFinding(
                "heldout_report_or_output",
                rel,
                "Non-synthetic plot filename suggests held-out/NVDA results",
            )
        )
        return findings

    suffix = path.suffix.lower()
    if suffix == ".svg":
        text = path.read_text(encoding="utf-8", errors="ignore")
        if not all(b.lower() in text.lower() for b in SAFE_PHASE1_PLOT_BANNERS):
            findings.extend(_inspect_text_for_leaks(text, rel))
    elif suffix == ".pdf":
        text = _extract_pdf_text_chunks(path.read_bytes())
        upper = text.upper()
        if any(banner in upper for banner in SAFE_PHASE1_PLOT_BANNERS):
            return findings
        if "NVDA" in upper and REPORT_METRIC_LINE_RE.search(text):
            findings.append(
                LeakFinding(
                    "heldout_report_or_output",
                    rel,
                    "PDF plot contains NVDA metric text without synthetic template banner",
                )
            )
    elif suffix == ".png":
        text = _extract_png_text_chunks(path.read_bytes())
        upper = text.upper()
        if any(banner in upper for banner in SAFE_PHASE1_PLOT_BANNERS):
            return findings
        if "NVDA" in upper and REPORT_METRIC_LINE_RE.search(text):
            findings.append(
                LeakFinding(
                    "heldout_report_or_output",
                    rel,
                    "PNG metadata contains NVDA metric text without synthetic template banner",
                )
            )
    return findings


def scan_workspace_leaks(
    repo_root: str | Path | None = None,
    *,
    raise_on_leak: bool = False,
) -> WorkspaceScanResult:
    """Scan workspace outside ``vault_heldout/`` for NVDA artifacts, 2018-2026 leaks, and gitignore gaps."""
    root = _canonicalize_resolved(Path(REPO_ROOT if repo_root is None else repo_root))
    policy = _policy_for_root(root)
    vault_dir = _canonicalize_resolved(root / policy.heldout_vault_dir)

    findings: list[LeakFinding] = []
    gitignore_ok, gitignore_findings = _check_gitignore(root, policy.heldout_vault_dir)
    findings.extend(gitignore_findings)

    data_files_checked: list[str] = []
    data_max_dates: dict[str, str] = {}
    output_files_checked: list[str] = []
    report_files_checked: list[str] = []
    files_scanned = 0

    for dirpath_str, dirnames, filenames in os.walk(root, followlinks=False):
        dirpath = Path(dirpath_str)

        # Check directory symlinks/junctions outside vault pointing into vault, then prune excluded dirs.
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in EXCLUDED_WALK_DIRS:
                continue
            full_d = dirpath / d
            if _norm_compare(full_d) == _norm_compare(vault_dir):
                continue
            resolved_d = _canonicalize_resolved(full_d)
            if _is_within(resolved_d, vault_dir):
                rel_d = full_d.relative_to(root).as_posix()
                findings.append(
                    LeakFinding(
                        "vault_symlink",
                        rel_d,
                        f"Directory symlink/junction points into held-out vault ({resolved_d})",
                    )
                )
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            full_f = dirpath / fname
            files_scanned += 1
            rel = full_f.relative_to(root).as_posix()

            # File symlink pointing inside vault_heldout
            resolved_f = _canonicalize_resolved(full_f)
            if _is_within(resolved_f, vault_dir):
                findings.append(
                    LeakFinding(
                        "vault_symlink",
                        rel,
                        f"File symlink points into held-out vault ({resolved_f})",
                    )
                )
                continue

            # (a) Zero real NVDA-derived metric files, real NVDA plots, or NVDA data files outside vault_heldout/
            if "nvda" in fname.lower():
                findings.append(
                    LeakFinding(
                        "nvda_artifact",
                        rel,
                        "NVDA-named file exists outside held-out vault",
                    )
                )

            rel_parts = full_f.relative_to(root).parts
            top_dir = rel_parts[0] if len(rel_parts) > 1 else ""
            suffix = full_f.suffix.lower()

            # (b1) Inspect all parquet/csv/json files in data/
            if top_dir == "data" and suffix in {".parquet", ".csv", ".tsv", ".json", ".jsonl"}:
                data_files_checked.append(rel)
                try:
                    if rel == "data/warmup/schedules.parquet":
                        import pandas as pd

                        df = pd.read_parquet(full_f)
                        tab_findings, _ = _inspect_tabular_for_dates_and_nvda(
                            df, rel, policy.warmup_end_date, is_schedule=True
                        )
                        findings.extend(tab_findings)
                    elif rel == "data/data_manifest.json":
                        obj = json.loads(full_f.read_text(encoding="utf-8"))
                        findings.extend(
                            _inspect_json_data_file(
                                obj, rel, policy.warmup_end_date, is_manifest=True
                            )
                        )
                    elif suffix == ".parquet":
                        import pandas as pd

                        df = pd.read_parquet(full_f)
                        tab_findings, max_dt_iso = _inspect_tabular_for_dates_and_nvda(
                            df, rel, policy.warmup_end_date
                        )
                        findings.extend(tab_findings)
                        if max_dt_iso is not None:
                            data_max_dates[rel] = max_dt_iso
                    elif suffix in {".csv", ".tsv"}:
                        import pandas as pd

                        df = pd.read_csv(full_f, sep="\t" if suffix == ".tsv" else ",")
                        tab_findings, max_dt_iso = _inspect_tabular_for_dates_and_nvda(
                            df, rel, policy.warmup_end_date
                        )
                        findings.extend(tab_findings)
                        if max_dt_iso is not None:
                            data_max_dates[rel] = max_dt_iso
                    elif suffix in {".json", ".jsonl"}:
                        text = full_f.read_text(encoding="utf-8")
                        objs = (
                            [json.loads(text)]
                            if suffix == ".json"
                            else [json.loads(ln) for ln in text.splitlines() if ln.strip()]
                        )
                        for obj in objs:
                            findings.extend(
                                _inspect_json_data_file(obj, rel, policy.warmup_end_date)
                            )
                except Exception as exc:
                    findings.append(
                        LeakFinding("unreadable_data_file", rel, f"Failed to inspect data file: {exc}")
                    )

            # (b2) Scan outputs/ and reports/ for leaked 2018-2026 price/return statistics or non-synthetic NVDA plots/metrics
            elif top_dir in {"outputs", "reports"}:
                if top_dir == "outputs":
                    output_files_checked.append(rel)
                else:
                    report_files_checked.append(rel)

                if suffix in {".parquet", ".csv", ".tsv", ".json", ".jsonl"}:
                    try:
                        findings.extend(
                            _inspect_structured_output_or_report(full_f, rel, policy.warmup_end_date)
                        )
                    except Exception as exc:
                        findings.append(
                            LeakFinding("unreadable_data_file", rel, f"Failed to inspect output/report data: {exc}")
                        )
                elif suffix in {".png", ".pdf", ".svg", ".jpg", ".jpeg"}:
                    findings.extend(_inspect_plot_file(full_f, rel))
                elif suffix in {".md", ".txt", ".html", ".rst"}:
                    text = full_f.read_text(encoding="utf-8", errors="ignore")
                    findings.extend(_inspect_text_for_leaks(text, rel))

            # Catch stray tabular data files placed outside data/outputs/reports/vault_heldout
            elif suffix in {".parquet", ".csv", ".tsv"}:
                try:
                    import pandas as pd

                    df = pd.read_parquet(full_f) if suffix == ".parquet" else pd.read_csv(
                        full_f, sep="\t" if suffix == ".tsv" else ","
                    )
                    tab_findings, _ = _inspect_tabular_for_dates_and_nvda(
                        df, rel, policy.warmup_end_date
                    )
                    findings.extend(tab_findings)
                except Exception as exc:
                    findings.append(
                        LeakFinding("unreadable_data_file", rel, f"Failed to inspect tabular file: {exc}")
                    )

    result = WorkspaceScanResult(
        repo_root=root,
        warmup_end=policy.warmup_end,
        heldout_vault_dir=policy.heldout_vault_dir,
        files_scanned=files_scanned,
        data_files_checked=tuple(data_files_checked),
        data_max_dates=dict(data_max_dates),
        output_files_checked=tuple(output_files_checked),
        report_files_checked=tuple(report_files_checked),
        gitignore_ok=gitignore_ok,
        findings=tuple(findings),
    )
    if raise_on_leak and not result.passed:
        summary = "; ".join(f"[{f.category}] {f.path}: {f.detail}" for f in result.findings)
        raise VaultIsolationError(f"Workspace isolation breach detected: {summary}")
    return result
