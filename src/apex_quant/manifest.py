"""Deterministic SHA-256 hashing and manifest schemas.

Content hashes are computed over canonical JSON (sorted keys, compact
separators, ASCII, no NaN/Infinity) after removing runtime metadata:
any key named in ``RUNTIME_TIMESTAMP_KEYS`` or ending in ``_utc`` is dropped
at every nesting level. Raw file hashes are computed over exact bytes.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from .schemas import Field, validate_object

RUNTIME_TIMESTAMP_KEYS = frozenset({"generated_at", "created_at", "run_started", "run_finished"})
MANIFEST_SCHEMA_VERSION = "1.0.0"


def is_runtime_key(key: str) -> bool:
    return key in RUNTIME_TIMESTAMP_KEYS or key.endswith("_utc")


def strip_runtime_metadata(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {k: strip_runtime_metadata(v) for k, v in obj.items() if not is_runtime_key(k)}
    if isinstance(obj, list):
        return [strip_runtime_metadata(v) for v in obj]
    return obj


def canonical_json_bytes(obj: Any) -> bytes:
    """Canonical, runtime-stripped JSON encoding used for content hashing."""
    stripped = strip_runtime_metadata(obj)
    text = json.dumps(stripped, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return text.encode("ascii")


def content_sha256(obj: Any) -> str:
    """SHA-256 of the canonical content of ``obj`` (timestamps excluded)."""
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """SHA-256 of the exact bytes of a file."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


_HANDOFF_FILE: dict[str, Field] = {
    "path": Field("str"),
    "sha256": Field("sha256"),
}

_FILE_ENTRY: dict[str, Field] = {
    "path": Field("str"),
    "sha256": Field("sha256"),
    "bytes": Field("int"),
    "partition": Field("str", enum=("warmup", "synthetic_fixture", "vault_heldout")),
    "ticker": Field("str", required=False),
    "row_count": Field("int", required=False),
    "date_start": Field("date", required=False),
    "date_end": Field("date", required=False),
    "exception_code": Field("str", required=False),
}

DATA_MANIFEST_SCHEMA: dict[str, Field] = {
    "schema_version": Field("str", enum=(MANIFEST_SCHEMA_VERSION,)),
    "project": Field("str"),
    "protocol_lock_sha256": Field("sha256"),
    "requirements_lock_sha256": Field("sha256"),
    "adjustment_settings": Field("str"),
    "price_provenance": Field("str", enum=("reconstructed_adj_close", "vendor_vintage")),
    "retrieved_at_utc": Field("utc_ts"),  # runtime metadata, excluded from content hash
    "files": Field("object_list", schema=_FILE_ENTRY, nonempty=True),
}

RUN_RECEIPT_SCHEMA: dict[str, Field] = {
    "schema_version": Field("str", enum=(MANIFEST_SCHEMA_VERSION,)),
    "schema_status": Field("str", enum=("PLACEHOLDER_PHASE_1",)),
    "phase": Field("str", enum=("4B",)),
    "status": Field("str", enum=("pre_run", "post_run")),
    "python_version": Field("str"),
    "platform": Field("str"),
    "git_commit": Field("git_sha"),
    "protocol_lock_sha256": Field("sha256"),
    "requirements_lock_sha256": Field("sha256"),
    "manifest_sha256": Field("sha256"),
    "cli_args": Field("str_list"),
    "bootstrap_seed": Field("int"),
    "output_files": Field("object_list", schema=_HANDOFF_FILE),
    "created_at_utc": Field("utc_ts"),  # runtime metadata
}

PHASE_HANDOFF_SCHEMA: dict[str, Field] = {
    "schema_version": Field("str", enum=(MANIFEST_SCHEMA_VERSION,)),
    "phase": Field("str"),
    "authoring_platform": Field("str"),
    "requested_model": Field("str"),
    "resolved_model_provider": Field("str"),
    "resolved_model": Field("str"),
    "input_files": Field("object_list", schema=_HANDOFF_FILE, nonempty=True),
    "output_files": Field("object_list", schema=_HANDOFF_FILE, nonempty=True),
    "pytest_command": Field("str"),
    "pytest_output": Field("str"),
    "unresolved_exceptions": Field("str_list"),
    "gate_status": Field("str", enum=("PASS", "FAIL", "PENDING")),
}


def validate_data_manifest(obj: Any) -> None:
    validate_object(obj, DATA_MANIFEST_SCHEMA)


def validate_run_receipt(obj: Any) -> None:
    validate_object(obj, RUN_RECEIPT_SCHEMA)


def validate_phase_handoff(obj: Any) -> None:
    """Validate a handoff record; PASS requires no unresolved exceptions."""
    errors = validate_object(obj, PHASE_HANDOFF_SCHEMA, errors=[])
    if not errors and obj["gate_status"] == "PASS" and obj["unresolved_exceptions"]:
        errors.append("$.unresolved_exceptions: must be empty when gate_status is PASS")
    if errors:
        from .schemas import SchemaError

        raise SchemaError("; ".join(errors))
