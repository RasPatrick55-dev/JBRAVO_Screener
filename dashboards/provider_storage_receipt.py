"""Read a qualified private provider meter receipt, never measure storage in GET."""
from __future__ import annotations
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import stat

SCHEMA = "jbravo.dashboard-provider-storage-meters.v1"
MAX_BYTES = 16384
MAX_AGE = 3600
SCOPES = {"File Storage": "pythonanywhere_account_file_quota",
          "Postgres Storage": "pythonanywhere_postgres_server_disk_quota"}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def project_meter(label, record, *, now=None):
    if label not in SCOPES or not isinstance(record, dict):
        return None
    if (record.get("scope") != SCOPES[label] or record.get("source") != "pythonanywhere_provider_dashboard"
            or record.get("unit") != "GB" or record.get("precision") != "rounded_provider_display"):
        return None
    used, quota, pct = (record.get(key) for key in ("used", "quota", "percent"))
    if not all(_number(v) for v in (used, quota, pct)) or used < 0 or quota <= 0 or pct < 0:
        return None
    # Preserve the provider's independently rounded percentage. No conversion
    # into apparent native bytes or substitution of database-only measurements.
    # The observed provider meters show GB to one decimal and percent to
    # whole points. Compare the rounding intervals rather than dividing two
    # rounded display values and treating that result as exact.
    try:
        u,q,pctd=(Decimal(str(v)) for v in (used,quota,pct))
        if any(v!=v.quantize(Decimal("0.1")) for v in (u,q)) or pctd!=pctd.quantize(Decimal("1")):
            return None
        half=Decimal("0.05")
        low=Decimal(100)*max(Decimal(0),u-half)/(q+half)
        high=Decimal(100)*(u+half)/(q-half)
        if pctd+Decimal("0.5")<low or pctd-Decimal("0.5")>high:
            return None
    except (InvalidOperation,ZeroDivisionError,OverflowError):
        return None
    try:
        stamp = datetime.fromisoformat(record["captured_at"].replace("Z","+00:00"))
        if stamp.utcoffset() is None:
            return None
        age = ((now or datetime.now(timezone.utc))-stamp).total_seconds()
    except (ValueError, TypeError, AttributeError, KeyError, OverflowError):
        return None
    if age < 0:
        return None
    return dict(label=label, value=pct, used=used, quota=quota, limit=quota, unit="GB",
                scope=SCOPES[label], measurement_precision="rounded_provider_display",
                source="PythonAnywhere provider dashboard (rounded)",
                captured_at=stamp.isoformat(), age_seconds=round(age,3), max_age_seconds=MAX_AGE,
                stale=age>MAX_AGE, status="stale" if age>MAX_AGE else "fresh",
                over_quota=pct>100)


def read_meters(path, *, now=None):
    """Protected local receipt only; missing/invalid never restamped."""
    try:
        path = Path(path)
        parent = path.parent.lstat()
        if not path.is_absolute() or not stat.S_ISDIR(parent.st_mode):
            return {}
        if os.name == "posix" and (parent.st_uid != os.getuid() or stat.S_IMODE(parent.st_mode)!=0o700):
            return {}
        fd = os.open(path, os.O_RDONLY | getattr(os,"O_NOFOLLOW",0) | getattr(os,"O_NONBLOCK",0))
        with os.fdopen(fd,"rb") as handle:
            info=os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_size>MAX_BYTES:
                return {}
            if os.name == "posix" and (info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o600):
                return {}
            raw=handle.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            return {}
        data=json.loads(raw)
        meters=data["meters"]
        if data["schema"]!=SCHEMA or hashlib.sha256(_canonical(meters)).hexdigest()!=data["sha256"]:
            return {}
        return {label: row for label in SCOPES if (row:=project_meter(label,meters.get(label),now=now)) is not None}
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return {}


def prefer_provider_meter(existing, meters, label):
    """Use only provider-scope evidence in configured provider-meter mode."""
    if label not in SCOPES:
        return existing
    provider=meters.get(label)
    if provider is None:
        return dict(label=label, value=None, used=None, quota=None, limit=None, unit="GB",
                    scope=SCOPES[label], source="PythonAnywhere provider dashboard",
                    captured_at=None, stale=None, status="unknown", over_quota=None)
    # An old provider meter is still more truthful for the provider quota than
    # newer current_database-only usage, which is a different scope entirely.
    return provider


def encode_receipt(meters, *, now=None):
    """Serialize independently observed provider rows; caller owns authorization/publication."""
    if not isinstance(meters,dict) or not meters or set(meters)-set(SCOPES):
        raise ValueError("invalid_meter_set")
    allowed={"scope","source","unit","precision","used","quota","percent","captured_at"}
    clean={}
    for label,record in meters.items():
        if project_meter(label,record,now=now) is None:
            raise ValueError("invalid_meter_observation")
        clean[label]={key:record[key] for key in allowed}
    raw=_canonical(dict(schema=SCHEMA,meters=clean,sha256=hashlib.sha256(_canonical(clean)).hexdigest()))
    if len(raw)>MAX_BYTES:
        raise ValueError("receipt_too_large")
    return raw


def configured_meters(*,directory=None):
    from dashboards.scheduled_attempt_receipt import load_reader_config
    config=load_reader_config(directory)
    if config is None:
        return {}
    return read_meters(config["directory"]/"storage-meters.json")
