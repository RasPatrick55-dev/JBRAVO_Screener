from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from dashboards import scheduled_attempt_receipt as receipt

try:
    import pytest
except ImportError:
    pass
else:
    pytestmark = pytest.mark.alpaca_optional

NOW=datetime(2026,12,24,12,tzinfo=timezone.utc)
TASK={"id":1234,"command":"fictional approved launcher","enabled":False}
SHA=hashlib.sha256(TASK["command"].encode()).hexdigest()
BINDINGS={"execute":{"task_id":1234,"command_sha256":SHA},"primary":{"task_id":1235,"command_sha256":"a"*64}}
LOG="2026-12-24 07:55:07 Started task\n2026-12-24 09:00:08 Completed task, took 3900.87 seconds, return code was 0"

def attempt(log=LOG,task=TASK,**kw):
    return receipt.build_attempt("execute",task,log,expected_id=1234,expected_command_sha256=kw.get("sha",SHA),
            log_path=kw.get("path","/var/log/schedule-log-1234.log"),observed_at=NOW)

class ScheduledAttemptTests(unittest.TestCase):
    def test_paused_task_historical_wrapper_uses_provider_elapsed(self):
        a=attempt()
        self.assertEqual(a["duration_seconds"],3900.87)
        self.assertFalse(a["provider_task_enabled_at_observation"])
        self.assertEqual(a["run_attribution"],"not_established_by_provider_log")
        self.assertNotIn("command",a)

    def test_identity_elapsed_and_ambiguity_rejected(self):
        for kwargs in [dict(sha="0"*64),dict(path="/tmp/unrelated.log"),dict(task=dict(TASK,id=3)),
                       dict(log=LOG.replace("3900.87","6")),
                       dict(log=LOG+"\n2026-12-24 09:00:09 Completed task, took 3902 seconds, return code was 0")]:
            with self.assertRaises(ValueError):
                attempt(**kwargs)

    def test_role_swap_wrong_binding_and_running_age(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"attempt.json"
            def write(records):
                body=dict(schema=receipt.SCHEMA,attempts=records,sha256=hashlib.sha256(receipt.canonical(records)).hexdigest())
                path.write_text(json.dumps(body)); path.chmod(0o600)
            a=attempt()
            # Rehashing a swapped role does not satisfy the trusted mapping.
            write({"primary":dict(a,role="primary")})
            self.assertIsNone(receipt.read_attempt(path,"primary",bindings=BINDINGS,now=NOW))
            write({"execute":dict(a,command_sha256="b"*64)})
            self.assertIsNone(receipt.read_attempt(path,"execute",bindings=BINDINGS,now=NOW))
            running=attempt(log="2026-12-24 07:55:07 Started task")
            write({"execute":running})
            self.assertEqual(receipt.read_attempt(path,"execute",bindings=BINDINGS,now=NOW+timedelta(seconds=60))["status"],"RUNNING")
            self.assertIsNone(receipt.read_attempt(path,"execute",bindings=BINDINGS,now=NOW+timedelta(seconds=61)))
            self.assertIsNone(receipt.read_attempt(path,"execute",bindings=None,now=NOW))
            write({"execute":a})
            public=receipt.read_attempt(path,"execute",bindings=BINDINGS,now=NOW)
            self.assertNotIn("command_sha256",public)
            for bad in (dict(a,release_attribution="current_release"),dict(a,release_attribution=None),dict(a,orders_submitted=0),dict(a,orders_submitted=3)):
                write({"execute":bad})
                self.assertIsNone(receipt.read_attempt(path,"execute",bindings=BINDINGS,now=NOW))
            self.assertEqual(public["observed_at"],NOW.isoformat())

    def test_guarded_no_entry_requires_exact_zero_terminal_refusal(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"attempt.json"
            def read(record):
                records={"execute":record}
                body=dict(schema=receipt.SCHEMA,attempts=records,sha256=hashlib.sha256(receipt.canonical(records)).hexdigest())
                path.write_text(json.dumps(body)); path.chmod(0o600)
                return receipt.read_attempt(path,"execute",bindings=BINDINGS,now=NOW)
            record=dict(attempt(),status="GUARDED_NO_ENTRY",rc=2,reason_code="executor_gate",orders_submitted=0)
            self.assertEqual(read(record)["orders_submitted"],0)
            for change in [dict(orders_submitted=3),dict(orders_submitted=False),dict(rc=0),dict(reason_code=None),dict(status="FAILED")]:
                self.assertIsNone(read(dict(record,**change)))

    @unittest.skipUnless(os.name=="posix","native config path modes")
    def test_private_config_bridge_exact_modes_no_env_fallback(self):
        with tempfile.TemporaryDirectory() as root:
            directory=Path(root)
            config=directory/"reader-config.json"
            path=directory/"scheduled-attempt.json"
            path.write_bytes(receipt.encode_receipt({"execute":attempt()}))
            path.chmod(0o600)
            with patch.dict("os.environ",{"JBRAVO_DASHBOARD_SCHEDULED_ATTEMPT_RECEIPT":str(path),"JBRAVO_DASHBOARD_SCHEDULED_ATTEMPT_BINDINGS":json.dumps(BINDINGS)}):
                self.assertEqual(receipt.configured_attempt("execute",directory=directory),(True,None))
            config.write_text(json.dumps({"schema":receipt.READER_CONFIG_SCHEMA,"bindings":BINDINGS}));config.chmod(0o600)
            loaded=receipt.load_reader_config(directory)
            self.assertEqual(loaded["bindings"],BINDINGS)
            self.assertEqual(loaded["sha256"],hashlib.sha256(config.read_bytes()).hexdigest())
            with patch.object(receipt,"read_attempt",return_value={"ok":True}) as read:
                self.assertEqual(receipt.configured_attempt("execute",directory=directory),(True,{"ok":True}))
                read.assert_called_once_with(path,"execute",bindings=BINDINGS)
            config.chmod(0o640)
            self.assertIsNone(receipt.load_reader_config(directory))
            self.assertEqual(receipt.configured_attempt("execute",directory=directory),(True,None))
            config.chmod(0o600);directory.chmod(0o750)
            self.assertIsNone(receipt.load_reader_config(directory))
            directory.chmod(0o700);config.unlink()
            target=directory/"elsewhere";target.write_text(json.dumps({"schema":receipt.READER_CONFIG_SCHEMA,"bindings":BINDINGS}));target.chmod(0o600)
            config.symlink_to(target)
            self.assertIsNone(receipt.load_reader_config(directory))

    def test_local_read_and_expiry(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"attempt.json"; records={"execute":attempt()}
            data=dict(schema=receipt.SCHEMA,attempts=records,sha256=hashlib.sha256(receipt.canonical(records)).hexdigest())
            path.write_bytes(receipt.encode_receipt(records)); path.chmod(0o600)
            self.assertEqual(receipt.read_attempt(path,"execute",bindings=BINDINGS,now=NOW)["duration_seconds"],3900.87)
            self.assertIsNone(receipt.read_attempt(path,"primary",bindings=BINDINGS,now=NOW))
            self.assertIsNone(receipt.read_attempt(path,"execute",bindings=BINDINGS,now=NOW+timedelta(days=2)))
            records["execute"]["duration_seconds"]=6
            data["sha256"]=hashlib.sha256(receipt.canonical(records)).hexdigest()
            path.write_text(json.dumps(data))
            self.assertIsNone(receipt.read_attempt(path,"execute",bindings=BINDINGS,now=NOW))
            data["sha256"]="0"*64; path.write_text(json.dumps(data))
            self.assertIsNone(receipt.read_attempt(path,"execute",bindings=BINDINGS,now=NOW))
            self.assertEqual(receipt.configured_attempt("execute",directory=Path(root)),(True,None))

if __name__=="__main__":
    unittest.main()
