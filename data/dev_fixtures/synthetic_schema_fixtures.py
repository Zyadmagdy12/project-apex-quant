"""Synthetic, schema-only fixtures for tests. Contains no market data.

Hashes are of fixed synthetic byte strings, not of any real file.
"""

from __future__ import annotations

from apex_quant.manifest import sha256_bytes

_PROTOCOL_SHA = sha256_bytes(b"synthetic-protocol-placeholder")
_REQ_SHA = sha256_bytes(b"synthetic-requirements-placeholder")


def synthetic_data_manifest() -> dict:
    return {
        "schema_version": "1.0.0",
        "project": "Project Apex: Quant Edition",
        "protocol_lock_sha256": _PROTOCOL_SHA,
        "requirements_lock_sha256": _REQ_SHA,
        "adjustment_settings": "synthetic_placeholder",
        "price_provenance": "reconstructed_adj_close",
        "retrieved_at_utc": "2000-01-01T00:00:00Z",
        "files": [
            {
                "path": "data/warmup/SYNTHETIC_PLACEHOLDER.parquet",
                "sha256": sha256_bytes(b"synthetic-file-0"),
                "bytes": 0,
                "partition": "synthetic_fixture",
            }
        ],
    }


def synthetic_run_receipt() -> dict:
    return {
        "schema_version": "1.0.0",
        "schema_status": "PLACEHOLDER_PHASE_1",
        "phase": "4B",
        "status": "pre_run",
        "python_version": "3.12.10",
        "platform": "synthetic",
        "git_commit": "0" * 40,
        "protocol_lock_sha256": _PROTOCOL_SHA,
        "requirements_lock_sha256": _REQ_SHA,
        "manifest_sha256": sha256_bytes(b"synthetic-manifest"),
        "cli_args": [],
        "bootstrap_seed": 42,
        "output_files": [],
        "created_at_utc": "2000-01-01T00:00:00Z",
    }


def synthetic_phase_handoff() -> dict:
    return {
        "schema_version": "1.0.0",
        "phase": "1-step-1",
        "authoring_platform": "synthetic",
        "requested_model": "freellm",
        "resolved_model_provider": "unknown",
        "resolved_model": "unknown",
        "input_files": [{"path": "protocol.lock.json", "sha256": _PROTOCOL_SHA}],
        "output_files": [{"path": "README.md", "sha256": sha256_bytes(b"synthetic-readme")}],
        "pytest_command": "pytest",
        "pytest_output": "",
        "unresolved_exceptions": [],
        "gate_status": "PENDING",
    }
