"""Manifest, run-receipt and handoff schemas, plus deterministic content hashing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from apex_quant.manifest import (
    RUNTIME_TIMESTAMP_KEYS,
    canonical_json_bytes,
    content_sha256,
    sha256_bytes,
    sha256_file,
    strip_runtime_metadata,
    validate_data_manifest,
    validate_phase_handoff,
    validate_run_receipt,
)
from apex_quant.schemas import SchemaError

_FIXTURES = Path(__file__).resolve().parents[1] / "data" / "dev_fixtures" / "synthetic_schema_fixtures.py"


def _fixtures():
    spec = importlib.util.spec_from_file_location("synthetic_schema_fixtures", _FIXTURES)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_synthetic_data_manifest_validates():
    validate_data_manifest(_fixtures().synthetic_data_manifest())


def test_synthetic_run_receipt_validates():
    validate_run_receipt(_fixtures().synthetic_run_receipt())


def test_synthetic_handoff_validates():
    validate_phase_handoff(_fixtures().synthetic_phase_handoff())


def test_manifest_rejects_unknown_field():
    m = _fixtures().synthetic_data_manifest()
    m["oos_sharpe"] = 1.0
    with pytest.raises(SchemaError, match="oos_sharpe"):
        validate_data_manifest(m)


def test_manifest_rejects_bad_sha():
    m = _fixtures().synthetic_data_manifest()
    m["protocol_lock_sha256"] = "ABC"
    with pytest.raises(SchemaError, match="protocol_lock_sha256"):
        validate_data_manifest(m)


def test_manifest_rejects_empty_files_list():
    m = _fixtures().synthetic_data_manifest()
    m["files"] = []
    with pytest.raises(SchemaError):
        validate_data_manifest(m)


def test_run_receipt_rejects_non_placeholder_status():
    r = _fixtures().synthetic_run_receipt()
    r["schema_status"] = "FINAL"
    with pytest.raises(SchemaError, match="schema_status"):
        validate_run_receipt(r)


def test_handoff_pass_with_unresolved_exception_rejected():
    h = _fixtures().synthetic_phase_handoff()
    h["gate_status"] = "PASS"
    h["unresolved_exceptions"] = ["backend unresolved"]
    with pytest.raises(SchemaError, match="unresolved_exceptions"):
        validate_phase_handoff(h)


def test_content_hash_ignores_runtime_timestamps():
    base = {"a": 1, "files": [{"path": "x", "sha256": sha256_bytes(b"x")}]}
    stamped = dict(base, generated_at="2030-01-01T00:00:00Z", created_at="2030-01-01T00:00:00Z")
    assert content_sha256(base) == content_sha256(stamped)


def test_content_hash_detects_content_change():
    base = {"a": 1}
    assert content_sha256(base) != content_sha256({"a": 2})


def test_canonical_json_is_key_order_independent():
    assert canonical_json_bytes({"b": 1, "a": 2}) == canonical_json_bytes({"a": 2, "b": 1})


def test_strip_runtime_metadata_does_not_mutate_input():
    obj = {"generated_at": "t", "keep": 1}
    stripped = strip_runtime_metadata(obj)
    assert "generated_at" not in stripped
    assert obj["generated_at"] == "t"


def test_sha256_file_matches_bytes(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"apex")
    assert sha256_file(p) == sha256_bytes(b"apex")


def _manifest_with_file_metadata():
    m = _fixtures().synthetic_data_manifest()
    m["files"][0].update(
        {
            "ticker": "SPY",
            "row_count": 755,
            "date_start": "2015-01-02",
            "date_end": "2017-12-29",
            "exception_code": "NONE",
        }
    )
    return m


def test_file_entry_optional_metadata_validates():
    validate_data_manifest(_manifest_with_file_metadata())


@pytest.mark.parametrize(
    "field,bad_value",
    [
        ("ticker", 123),
        ("row_count", True),
        ("row_count", "755"),
        ("date_start", "2015/01/02"),
        ("date_end", 20171229),
        ("exception_code", 0),
    ],
)
def test_file_entry_optional_metadata_rejects_invalid_types(field, bad_value):
    m = _manifest_with_file_metadata()
    m["files"][0][field] = bad_value
    with pytest.raises(SchemaError, match=field):
        validate_data_manifest(m)


@pytest.mark.parametrize(
    "field,new_value",
    [
        ("ticker", "TLT"),
        ("row_count", 756),
        ("date_start", "2014-09-02"),
        ("date_end", "2017-12-28"),
        ("exception_code", "CORP_ACTION_WARN"),
    ],
)
def test_content_sha256_includes_optional_file_metadata(field, new_value):
    base = _manifest_with_file_metadata()
    modified = _manifest_with_file_metadata()
    modified["files"][0][field] = new_value
    assert content_sha256(base) != content_sha256(modified)
    stripped = strip_runtime_metadata(base)
    assert field in stripped["files"][0]


def test_content_sha256_excludes_runtime_timestamps_with_file_metadata():
    base = _manifest_with_file_metadata()
    base_hash = content_sha256(base)

    mutated = _manifest_with_file_metadata()
    mutated["retrieved_at_utc"] = "2035-06-01T12:34:56.789Z"
    mutated["custom_audit_utc"] = "2035-06-01T12:34:56Z"
    for key in RUNTIME_TIMESTAMP_KEYS:
        mutated[key] = "2035-06-01T12:34:56Z"
    mutated["files"][0]["fetched_utc"] = "2035-06-01T12:34:56Z"
    mutated["files"][0]["created_at"] = "2035-06-01T12:34:56Z"

    assert content_sha256(mutated) == base_hash
    stripped = strip_runtime_metadata(mutated)
    assert "retrieved_at_utc" not in stripped
    assert "custom_audit_utc" not in stripped
    assert "fetched_utc" not in stripped["files"][0]
    assert "created_at" not in stripped["files"][0]
    for key in RUNTIME_TIMESTAMP_KEYS:
        assert key not in stripped


