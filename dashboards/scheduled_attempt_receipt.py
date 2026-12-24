"""Sanitized, immutable provider scheduled-attempt receipt; no network from GET."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat

SCHEMA = "jbravo.dashboard-scheduled-attempt.v1"
MAX_LOG = 256 * 1024
MAX_BYTES = 16384
MAX_AGE = 24 * 3600
RUNNING_MAX_AGE = 60
ROLES = {"primary","execute"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def build_attempt(role, task, log, *, expected_id, expected_command_sha256, log_path, observed_at):
    """Called only by separately authorized bounded provider observation.

    The caller must have obtained exact task detail and complete latest log
    invocation via account-authorized provider route. An enabled flag is
    intentionally not an admission condition for historical presentation.
    """
    from dashboards.operational_status import scheduled_attempt
    if role not in ROLES or not re.fullmatch(r"[0-9]+",str(expected_id)):
        raise ValueError("invalid_role_binding")
    if not isinstance(task,dict) or str(task.get("id"))!=str(expected_id) or type(task.get("enabled")) is not bool:
        raise ValueError("task_identity_unverified")
    command=task.get("command")
    if not isinstance(command,str) or not re.fullmatch(r"[0-9a-f]{64}",expected_command_sha256) or hashlib.sha256(command.encode()).hexdigest()!=expected_command_sha256:
        raise ValueError("task_command_unverified")
    if log_path!=f"/var/log/schedule-log-{expected_id}.log" or not isinstance(log,str) or len(log.encode())>MAX_LOG:
        raise ValueError("log_source_or_budget_invalid")
    attempt=scheduled_attempt((log,log_path),now=observed_at)
    if attempt.get("ok") is not True or attempt.get("task_id")!=int(expected_id):
        raise ValueError("attempt_unavailable")
    lines=log.splitlines()
    starts=[i for i,line in enumerate(lines) if re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}.*Started task",line)]
    completions=[line for line in lines[starts[-1]:] if "Completed task" in line]
    if len(completions)>1:
        raise ValueError("ambiguous_completion")
    if completions:
        match=re.search(r"took\s+([0-9]+(?:\.[0-9]+)?)\s+seconds?\b",completions[0])
        if match is not None:
            elapsed=float(match[1])
            if not math.isfinite(elapsed) or abs(elapsed-attempt["duration_seconds"])>2:
                raise ValueError("elapsed_timestamp_conflict")
            attempt["duration_seconds"]=elapsed
    attempt["role"] = role
    attempt["command_sha256"] = expected_command_sha256
    attempt["release_attribution"]="unverified_historical_attempt"
    attempt["run_attribution"]="not_established_by_provider_log"
    attempt["provider_task_enabled_at_observation"]=task["enabled"]
    attempt["observed_at"]=observed_at.isoformat()
    return attempt


def trusted_bindings(value):
    """Protected runtime config, not received from the receipt or public request."""
    if isinstance(value,str):
        if len(value)>MAX_BYTES:
            raise ValueError("invalid_bindings")
        value=json.loads(value)
    if not isinstance(value,dict) or set(value)!=ROLES:
        raise ValueError("invalid_bindings")
    for binding in value.values():
        if (not isinstance(binding,dict) or set(binding)!={"task_id","command_sha256"}
                or type(binding["task_id"]) is not int or binding["task_id"]<=0
                or not isinstance(binding["command_sha256"],str)
                or not re.fullmatch(r"[0-9a-f]{64}",binding["command_sha256"])):
            raise ValueError("invalid_binding")
    if len({v["task_id"] for v in value.values()})!=len(ROLES) or len({v["command_sha256"] for v in value.values()})!=len(ROLES):
        raise ValueError("ambiguous_bindings")
    return value


def read_attempt(path, role, *, bindings, now=None):
    """Only a bounded private sanitized receipt; no provider/DB dispatch."""
    try:
        if role not in ROLES:
            return None
        binding=trusted_bindings(bindings)[role]
        path=Path(path); parent=path.parent.lstat()
        if not path.is_absolute() or not stat.S_ISDIR(parent.st_mode):
            return None
        if os.name=="posix" and (parent.st_uid!=os.getuid() or stat.S_IMODE(parent.st_mode)!=0o700):
            return None
        fd=os.open(path,os.O_RDONLY|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_NONBLOCK",0))
        with os.fdopen(fd,"rb") as handle:
            info=os.fstat(handle.fileno())
            if not stat.S_ISREG(info.st_mode) or info.st_nlink!=1 or info.st_size>MAX_BYTES:
                return None
            if os.name=="posix" and (info.st_uid!=os.getuid() or stat.S_IMODE(info.st_mode)!=0o600):
                return None
            raw=handle.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            return None
        data=json.loads(raw)
        records=data["attempts"]
        if data["schema"]!=SCHEMA or hashlib.sha256(canonical(records)).hexdigest()!=data["sha256"]:
            return None
        record=records[role]
        if not isinstance(record,dict) or record.get("ok") is not True or record.get("source")!="pythonanywhere_schedule_log" or record.get("run_attribution")!="not_established_by_provider_log" or record.get("release_attribution")!="unverified_historical_attempt":
            return None
        if (record.get("role")!=role or record.get("task_id")!=binding["task_id"]
                or record.get("command_sha256")!=binding["command_sha256"]):
            return None
        stamp=datetime.fromisoformat(record["observed_at"])
        start=datetime.fromisoformat(record["started_utc"])
        end=datetime.fromisoformat(record["finished_utc"]) if record.get("finished_utc") else None
        current=now or datetime.now(timezone.utc)
        age=(current-stamp).total_seconds()
        if not 0 <= age <= MAX_AGE or not start<=stamp or (end is not None and not start<=end<=stamp):
            return None
        if type(record.get("task_id")) is not int or record["task_id"] <= 0 or type(record.get("provider_task_enabled_at_observation")) is not bool:
            return None
        status=record.get("status")
        elapsed=record.get("duration_seconds")
        rc=record.get("rc")
        if status=="RUNNING":
            if age>RUNNING_MAX_AGE or end is not None or elapsed is not None or rc is not None:
                return None
        elif status in {"COMPLETED","FAILED","GUARDED_NO_ENTRY"}:
            if end is None or type(elapsed) not in (int,float) or not math.isfinite(elapsed) or elapsed<0 or type(rc) is not int:
                return None
            if abs(elapsed-(end-start).total_seconds())>2 or (status=="COMPLETED" and rc!=0) or (status=="FAILED" and rc==0):
                return None
        else:
            return None
        if status=="GUARDED_NO_ENTRY":
            reason=record.get("reason_code")
            if (type(record.get("orders_submitted")) is not int or record["orders_submitted"]!=0
                    or rc==0 or not isinstance(reason,str)
                    or not re.fullmatch(r"(?:input_or_source_gate|(?:executor|strategy|execution|postflight)_[a-z_]{1,90})",reason)):
                return None
        elif record.get("reason_code") is not None or record.get("orders_submitted") is not None:
            # A refusal or its zero-submission statement cannot coexist with a
            # different reported terminal state; no other submission count is
            # established by this provider parser.
            return None
        # Return only the existing sanitized projection fields; no raw commands/logs.
        keys=("ok","source","status","started_utc","finished_utc","duration_seconds","rc","task_id",
              "reason_code","orders_submitted","release_attribution","run_attribution",
              "provider_task_enabled_at_observation","observed_at")
        return {k:record[k] for k in keys if k in record}
    except (OSError,ValueError,KeyError,TypeError,AttributeError,OverflowError):
        return None


READER_CONFIG_SCHEMA="jbravo.dashboard-receipt-reader-config.v1"
READER_DIR_NAME="dashboard-receipts-20261225"


def reader_directory():
    return Path.home()/".config"/"jbravo"/READER_DIR_NAME


def load_reader_config(directory=None):
    """Fixed private dashboard-only configuration, independent of credentials/env."""
    try:
        directory=Path(directory) if directory is not None else reader_directory()
        if not directory.is_absolute() or directory.resolve(strict=True)!=directory:
            return None
        parent=directory.lstat()
        if not stat.S_ISDIR(parent.st_mode) or stat.S_IMODE(parent.st_mode)!=0o700 or parent.st_uid!=os.getuid():
            return None
        dfd=os.open(directory,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            checked=os.fstat(dfd)
            if (checked.st_dev,checked.st_ino)!=(parent.st_dev,parent.st_ino):
                return None
            fd=os.open("reader-config.json",os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK,dir_fd=dfd)
            with os.fdopen(fd,"rb") as handle:
                info=os.fstat(handle.fileno())
                if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode)!=0o600 or
                        info.st_uid!=os.getuid() or info.st_nlink!=1 or info.st_size>MAX_BYTES):
                    return None
                raw=handle.read(MAX_BYTES+1)
                after=os.fstat(handle.fileno())
                if len(raw)>MAX_BYTES or len(raw)!=info.st_size or (after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)!=(info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns):
                    return None
            def unique(pairs):
                value={}
                for key,item in pairs:
                    if key in value: raise ValueError("duplicate_config_key")
                    value[key]=item
                return value
            data=json.loads(raw,object_pairs_hook=unique)
            if not isinstance(data,dict) or set(data)!={"schema","bindings"} or data["schema"]!=READER_CONFIG_SCHEMA:
                return None
            return dict(directory=directory,bindings=trusted_bindings(data["bindings"]),sha256=hashlib.sha256(raw).hexdigest())
        finally:
            os.close(dfd)
    except (OSError,ValueError,TypeError,KeyError,AttributeError,OverflowError):
        return None


def configured_attempt(role, *, directory=None):
    config=load_reader_config(directory)
    if config is None:
        return True,None
    return True,read_attempt(config["directory"]/"scheduled-attempt.json",role,bindings=config["bindings"])


def encode_receipt(attempts):
    """Encode only sanitized build_attempt products, not raw command or log."""
    if not isinstance(attempts,dict) or not attempts or set(attempts)-ROLES:
        raise ValueError("invalid_attempt_set")
    allowed={"ok","source","status","started_utc","finished_utc","duration_seconds","rc","task_id",
             "reason_code","orders_submitted","release_attribution","run_attribution",
             "provider_task_enabled_at_observation","observed_at","role","command_sha256"}
    clean={}
    for role,record in attempts.items():
        if not isinstance(record,dict) or record.get("ok") is not True or record.get("source")!="pythonanywhere_schedule_log" or record.get("run_attribution")!="not_established_by_provider_log" or record.get("role")!=role:
            raise ValueError("invalid_attempt_record")
        clean[role]={key:value for key,value in record.items() if key in allowed}
    raw=canonical(dict(schema=SCHEMA,attempts=clean,sha256=hashlib.sha256(canonical(clean)).hexdigest()))
    if len(raw)>MAX_BYTES:
        raise ValueError("receipt_too_large")
    return raw
