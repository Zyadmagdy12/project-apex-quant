"""Protocol lock: frozen file integrity and fail-closed loader behaviour."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from apex_quant.protocol_loader import (
    DEFAULT_PROTOCOL_PATH,
    REPO_ROOT,
    ProtocolLockError,
    load_protocol_lock,
)

FROZEN_LOCK_SHA256 = "51f322b7de07932073ddfd5c555f0fe30ed0f4fb13461b6266f74c5cbb7338ce"


def _write_mutated(tmp_path: Path, mutate) -> Path:
    data = json.loads(DEFAULT_PROTOCOL_PATH.read_text(encoding="utf-8"))
    mutate(data)
    out = tmp_path / "protocol.lock.json"
    out.write_text(json.dumps(data), encoding="utf-8")
    return out


def test_frozen_protocol_hash_matches_expected():
    assert hashlib.sha256(DEFAULT_PROTOCOL_PATH.read_bytes()).hexdigest() == FROZEN_LOCK_SHA256


def test_loads_repo_lock_with_pinned_hash():
    lock = load_protocol_lock(DEFAULT_PROTOCOL_PATH, expected_sha256=FROZEN_LOCK_SHA256)
    assert lock.sha256 == FROZEN_LOCK_SHA256
    assert lock.get("calendar.exchange") == "XNYS"
    assert lock.get("status") == "FROZEN_EX_ANTE_NO_OOS_INSPECTED"


def test_repo_root_is_resolved():
    assert (REPO_ROOT / "protocol.lock.json").is_file()


def test_wrong_pinned_hash_rejected():
    with pytest.raises(ProtocolLockError, match="sha256 mismatch"):
        load_protocol_lock(DEFAULT_PROTOCOL_PATH, expected_sha256="0" * 64)


def test_missing_file_rejected(tmp_path):
    with pytest.raises(ProtocolLockError, match="not found"):
        load_protocol_lock(tmp_path / "absent.json")


def test_missing_top_level_key_rejected(tmp_path):
    p = _write_mutated(tmp_path, lambda d: d.pop("bootstrap"))
    with pytest.raises(ProtocolLockError, match="bootstrap"):
        load_protocol_lock(p)


def test_extra_top_level_key_rejected(tmp_path):
    p = _write_mutated(tmp_path, lambda d: d.update(oos_results={}))
    with pytest.raises(ProtocolLockError, match="unexpected top-level"):
        load_protocol_lock(p)


def test_altered_locked_value_rejected(tmp_path):
    def mutate(d):
        d["conformal_defensive"]["window_size"] = 105

    p = _write_mutated(tmp_path, mutate)
    with pytest.raises(ProtocolLockError, match="window_size"):
        load_protocol_lock(p)


def test_altered_vol_target_rejected(tmp_path):
    p = _write_mutated(tmp_path, lambda d: d["loss_and_metrics"].update(primary_vol_target=0.09))
    with pytest.raises(ProtocolLockError, match="primary_vol_target"):
        load_protocol_lock(p)


def test_altered_milestone_rejected(tmp_path):
    p = _write_mutated(
        tmp_path,
        lambda d: d["calendar"]["milestones_k0"]["trade_1"].update(entry_moc="2018-01-04"),
    )
    with pytest.raises(ProtocolLockError, match="milestone"):
        load_protocol_lock(p)


def test_wrong_type_rejected(tmp_path):
    p = _write_mutated(tmp_path, lambda d: d["bootstrap"].update(seed="42"))
    with pytest.raises(ProtocolLockError, match="bootstrap.seed"):
        load_protocol_lock(p)


def test_bool_not_accepted_as_int(tmp_path):
    p = _write_mutated(tmp_path, lambda d: d["bootstrap"].update(seed=True))
    with pytest.raises(ProtocolLockError, match="bootstrap.seed"):
        load_protocol_lock(p)


def test_duplicate_key_rejected(tmp_path):
    raw = DEFAULT_PROTOCOL_PATH.read_text(encoding="utf-8")
    dup = raw.replace('"status": "FROZEN_EX_ANTE_NO_OOS_INSPECTED"', '"status": "FROZEN_EX_ANTE_NO_OOS_INSPECTED", "status": "X"', 1)
    p = tmp_path / "protocol.lock.json"
    p.write_text(dup, encoding="utf-8")
    with pytest.raises(ProtocolLockError, match="duplicate key"):
        load_protocol_lock(p)


def test_non_finite_number_rejected(tmp_path):
    raw = DEFAULT_PROTOCOL_PATH.read_text(encoding="utf-8")
    bad = raw.replace('"epsilon_variance": 1e-10', '"epsilon_variance": NaN', 1)
    p = tmp_path / "protocol.lock.json"
    p.write_text(bad, encoding="utf-8")
    with pytest.raises(ProtocolLockError, match="non-finite"):
        load_protocol_lock(p)


def test_inconsistent_derived_count_rejected(tmp_path):
    def mutate(d):
        d["calendar"]["expected_defensive_trades"] = 341

    p = _write_mutated(tmp_path, mutate)
    with pytest.raises(ProtocolLockError, match="expected_defensive_trades"):
        load_protocol_lock(p)


def test_not_json_rejected(tmp_path):
    p = tmp_path / "protocol.lock.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProtocolLockError, match="not valid"):
        load_protocol_lock(p)


def test_to_dict_is_deep_copy(tmp_path):
    lock = load_protocol_lock(DEFAULT_PROTOCOL_PATH)
    copied = lock.to_dict()
    copied["calendar"]["expected_primary_trades"] = 0
    assert lock.get("calendar.expected_primary_trades") == 447
    assert copy.deepcopy(copied) == copied
