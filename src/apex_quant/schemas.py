"""Minimal strict schema validator (no third-party dependency).

Objects are closed by default: unknown keys are errors. All problems in one
object are collected and raised together as :class:`SchemaError`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
GIT_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
UTC_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$")


class SchemaError(ValueError):
    """Raised when a document fails schema validation."""


@dataclass(frozen=True)
class Field:
    """Schema for one field.

    kind: one of "str", "int", "bool", "number", "sha256", "git_sha", "date",
          "utc_ts", "str_list", "object", "object_list".
    """

    kind: str
    required: bool = True
    enum: tuple[Any, ...] | None = None
    schema: Mapping[str, "Field"] | None = None  # for object / object_list
    nonempty: bool = False


def _check_scalar(path: str, kind: str, value: Any, errors: list[str]) -> None:
    if kind == "str":
        ok = isinstance(value, str)
    elif kind == "int":
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif kind == "bool":
        ok = isinstance(value, bool)
    elif kind == "number":
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
    elif kind == "sha256":
        ok = isinstance(value, str) and bool(SHA256_RE.match(value))
    elif kind == "git_sha":
        ok = isinstance(value, str) and bool(GIT_SHA_RE.match(value))
    elif kind == "date":
        try:
            ok = isinstance(value, str) and date.fromisoformat(value) is not None
        except ValueError:
            ok = False
    elif kind == "utc_ts":
        ok = isinstance(value, str) and bool(UTC_TS_RE.match(value))
    else:  # pragma: no cover - programming error
        raise ValueError(f"unknown field kind: {kind}")
    if not ok:
        errors.append(f"{path}: expected {kind}, got {value!r}")


def _validate_field(path: str, field: Field, value: Any, errors: list[str]) -> None:
    if field.kind == "object":
        validate_object(value, field.schema or {}, path, errors)
        return
    if field.kind == "object_list":
        if not isinstance(value, list):
            errors.append(f"{path}: expected list")
            return
        if field.nonempty and not value:
            errors.append(f"{path}: must not be empty")
        for i, item in enumerate(value):
            validate_object(item, field.schema or {}, f"{path}[{i}]", errors)
        return
    if field.kind == "str_list":
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            errors.append(f"{path}: expected list of str")
        elif field.nonempty and not value:
            errors.append(f"{path}: must not be empty")
        return
    _check_scalar(path, field.kind, value, errors)
    if field.enum is not None and value not in field.enum:
        errors.append(f"{path}: {value!r} not in {list(field.enum)}")


def validate_object(
    obj: Any,
    schema: Mapping[str, Field],
    path: str = "$",
    errors: list[str] | None = None,
) -> list[str]:
    """Validate ``obj`` against ``schema``; collect errors and raise if any."""
    collect = errors is None
    errs: list[str] = [] if errors is None else errors
    if not isinstance(obj, Mapping):
        errs.append(f"{path}: expected object")
    else:
        for name, field in schema.items():
            if name not in obj:
                if field.required:
                    errs.append(f"{path}.{name}: missing required field")
                continue
            _validate_field(f"{path}.{name}", field, obj[name], errs)
        for extra in sorted(set(obj) - set(schema)):
            errs.append(f"{path}.{extra}: unexpected field")
    if collect and errs:
        raise SchemaError("; ".join(errs))
    return errs


# ------------------------------------------- persisted issued-forecast schema

ISSUED_FORECAST_COLUMNS: tuple[str, ...] = (
    "freeze_date",
    "feature_hash",
    "train_cutoff",
    "label_cutoff",
    "model_config_hash",
    "h_t",
    "a_t",
    "cap_flag",
    "model_name",
    "phase_k",
    "vol_target",
    "entry_moc_date",
    "exit_maturity_date",
    "y_zero_clamp_count",
)

ISSUED_FORECAST_SCHEMA: dict[str, Field] = {
    "freeze_date": Field("date"),
    "feature_hash": Field("sha256"),
    "train_cutoff": Field("date"),
    "label_cutoff": Field("date"),
    "model_config_hash": Field("sha256"),
    "h_t": Field("number"),
    "a_t": Field("number"),
    "cap_flag": Field("bool"),
    "model_name": Field("str"),
    "phase_k": Field("int"),
    "vol_target": Field("number"),
    "entry_moc_date": Field("date"),
    "exit_maturity_date": Field("date"),
    "y_zero_clamp_count": Field("int"),
}

ISSUED_FORECAST_ARROW_SCHEMA = pa.schema(
    [
        pa.field("freeze_date", pa.string(), nullable=False),
        pa.field("feature_hash", pa.string(), nullable=False),
        pa.field("train_cutoff", pa.string(), nullable=False),
        pa.field("label_cutoff", pa.string(), nullable=False),
        pa.field("model_config_hash", pa.string(), nullable=False),
        pa.field("h_t", pa.float64(), nullable=False),
        pa.field("a_t", pa.float64(), nullable=False),
        pa.field("cap_flag", pa.bool_(), nullable=False),
        pa.field("model_name", pa.string(), nullable=False),
        pa.field("phase_k", pa.int64(), nullable=False),
        pa.field("vol_target", pa.float64(), nullable=False),
        pa.field("entry_moc_date", pa.string(), nullable=False),
        pa.field("exit_maturity_date", pa.string(), nullable=False),
        pa.field("y_zero_clamp_count", pa.int64(), nullable=False),
    ]
)


@dataclass(frozen=True)
class IssuedForecastRecord:
    """Validated record for one actually issued variance forecast and allocation."""

    freeze_date: str
    feature_hash: str
    train_cutoff: str
    label_cutoff: str
    model_config_hash: str
    h_t: float
    a_t: float
    cap_flag: bool
    model_name: str
    phase_k: int
    vol_target: float
    entry_moc_date: str
    exit_maturity_date: str
    y_zero_clamp_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_canonical_sha256(payload: Any) -> str:
    """Return 64 lowercase hex SHA-256 of canonical UTF-8 JSON for ``payload``."""
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_feature_row_hash(feature_values: Mapping[str, float] | Sequence[float], feature_names: Sequence[str] | None = None) -> str:
    """Deterministic SHA-256 over one causal feature vector using IEEE float reprs."""
    if isinstance(feature_values, Mapping):
        names = list(feature_names) if feature_names is not None else sorted(feature_values.keys())
        items = [[str(k), float(feature_values[k])] for k in names]
    else:
        vals = [float(v) for v in feature_values]
        if feature_names is not None:
            if len(feature_names) != len(vals):
                raise ValueError(f"feature_names length {len(feature_names)} != feature_values length {len(vals)}")
            items = [[str(k), v] for k, v in zip(feature_names, vals)]
        else:
            items = vals
    for entry in items:
        v = entry[1] if isinstance(entry, list) else entry
        if not math.isfinite(v):
            raise ValueError(f"Non-finite feature value cannot be hashed: {v!r}")
    return compute_canonical_sha256(items)


def compute_model_config_hash(config: Mapping[str, Any]) -> str:
    """Deterministic 64-hex SHA-256 over a model configuration dictionary."""
    return compute_canonical_sha256(dict(config))


def _coerce_record_mapping(record: IssuedForecastRecord | Mapping[str, Any]) -> dict[str, Any]:
    raw = record.to_dict() if isinstance(record, IssuedForecastRecord) else dict(record)
    # Normalize numpy scalar types (e.g. from DataFrame rows) without silently coercing invalid strings/bools.
    normalized: dict[str, Any] = {}
    for k, v in raw.items():
        if hasattr(v, "item") and callable(v.item):
            normalized[k] = v.item()
        else:
            normalized[k] = v
    return normalized


def validate_issued_forecast_record(
    record: IssuedForecastRecord | Mapping[str, Any],
    *,
    leverage_cap: float = 1.0,
) -> IssuedForecastRecord:
    """Strictly validate one persisted issued-forecast record; raise ``SchemaError`` on any breach."""
    if isinstance(leverage_cap, bool) or not isinstance(leverage_cap, (int, float)) or not math.isfinite(leverage_cap) or leverage_cap <= 0.0:
        raise ValueError(f"leverage_cap must be finite and positive, got {leverage_cap!r}")

    obj = _coerce_record_mapping(record)
    validate_object(obj, ISSUED_FORECAST_SCHEMA)

    errs: list[str] = []
    freeze_dt = date.fromisoformat(obj["freeze_date"])
    train_dt = date.fromisoformat(obj["train_cutoff"])
    label_dt = date.fromisoformat(obj["label_cutoff"])
    entry_dt = date.fromisoformat(obj["entry_moc_date"])
    exit_dt = date.fromisoformat(obj["exit_maturity_date"])

    if train_dt > freeze_dt:
        errs.append(f"$.train_cutoff ({obj['train_cutoff']}) > freeze_date ({obj['freeze_date']})")
    if label_dt > freeze_dt:
        errs.append(f"$.label_cutoff ({obj['label_cutoff']}) > freeze_date ({obj['freeze_date']})")
    if entry_dt <= freeze_dt:
        errs.append(f"$.entry_moc_date ({obj['entry_moc_date']}) must be strictly after freeze_date ({obj['freeze_date']})")
    if exit_dt <= entry_dt:
        errs.append(f"$.exit_maturity_date ({obj['exit_maturity_date']}) must be strictly after entry_moc_date ({obj['entry_moc_date']})")

    h_t = float(obj["h_t"])
    a_t = float(obj["a_t"])
    vol_target = float(obj["vol_target"])
    if not math.isfinite(h_t) or h_t <= 0.0:
        errs.append(f"$.h_t must be finite and > 0, got {obj['h_t']!r}")
    if not math.isfinite(a_t) or not (0.0 <= a_t <= float(leverage_cap)):
        errs.append(f"$.a_t ({obj['a_t']!r}) outside [0.0, {leverage_cap}]")
    if not math.isfinite(vol_target) or vol_target <= 0.0:
        errs.append(f"$.vol_target must be finite and > 0, got {obj['vol_target']!r}")
    if not obj["model_name"].strip():
        errs.append("$.model_name must be non-empty")
    if obj["y_zero_clamp_count"] < 0:
        errs.append(f"$.y_zero_clamp_count must be >= 0, got {obj['y_zero_clamp_count']!r}")

    if errs:
        raise SchemaError("; ".join(errs))

    return IssuedForecastRecord(
        freeze_date=obj["freeze_date"],
        feature_hash=obj["feature_hash"],
        train_cutoff=obj["train_cutoff"],
        label_cutoff=obj["label_cutoff"],
        model_config_hash=obj["model_config_hash"],
        h_t=h_t,
        a_t=a_t,
        cap_flag=bool(obj["cap_flag"]),
        model_name=obj["model_name"],
        phase_k=int(obj["phase_k"]),
        vol_target=vol_target,
        entry_moc_date=obj["entry_moc_date"],
        exit_maturity_date=obj["exit_maturity_date"],
        y_zero_clamp_count=int(obj["y_zero_clamp_count"]),
    )


def issued_forecasts_to_dataframe(
    records: Sequence[IssuedForecastRecord | Mapping[str, Any]],
    *,
    leverage_cap: float = 1.0,
) -> pd.DataFrame:
    """Validate every record and assemble a Parquet-serializable DataFrame in canonical column order."""
    validated = [validate_issued_forecast_record(r, leverage_cap=leverage_cap).to_dict() for r in records]
    if not validated:
        return pd.DataFrame({f.name: pd.Series(dtype=f.type.to_pandas_dtype()) for f in ISSUED_FORECAST_ARROW_SCHEMA})
    return pd.DataFrame(validated, columns=list(ISSUED_FORECAST_COLUMNS))


def validate_issued_forecasts_dataframe(
    df: pd.DataFrame,
    *,
    leverage_cap: float = 1.0,
) -> pd.DataFrame:
    """Validate every row and column set of a persisted issued-forecast DataFrame."""
    missing = set(ISSUED_FORECAST_COLUMNS) - set(df.columns)
    extra = set(df.columns) - set(ISSUED_FORECAST_COLUMNS)
    if missing or extra:
        raise SchemaError(f"Issued forecast columns mismatch: missing={sorted(missing)}, extra={sorted(extra)}")
    for idx, row in enumerate(df.to_dict(orient="records")):
        try:
            validate_issued_forecast_record(row, leverage_cap=leverage_cap)
        except SchemaError as exc:
            raise SchemaError(f"Row {idx}: {exc}") from exc
    return df.loc[:, list(ISSUED_FORECAST_COLUMNS)]


def write_issued_forecasts_parquet(
    records: Sequence[IssuedForecastRecord | Mapping[str, Any]] | pd.DataFrame,
    output_path: str | Path,
    *,
    leverage_cap: float = 1.0,
) -> Path:
    """Validate and write issued forecast records deterministically to Parquet."""
    df = (
        validate_issued_forecasts_dataframe(records, leverage_cap=leverage_cap)
        if isinstance(records, pd.DataFrame)
        else issued_forecasts_to_dataframe(records, leverage_cap=leverage_cap)
    )
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(df.to_dict(orient="records"), schema=ISSUED_FORECAST_ARROW_SCHEMA)
    pq.write_table(table, out, compression="snappy")
    return out


def read_issued_forecasts_parquet(
    path: str | Path,
    *,
    leverage_cap: float = 1.0,
) -> pd.DataFrame:
    """Read and strictly validate a persisted issued-forecast Parquet file."""
    df = pd.read_parquet(path)
    return validate_issued_forecasts_dataframe(df, leverage_cap=leverage_cap)
