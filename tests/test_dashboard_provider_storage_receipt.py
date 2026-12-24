from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from dashboards import provider_storage_receipt as meter

try:
    import pytest
except ImportError:
    pass
else:
    pytestmark = pytest.mark.alpaca_optional

NOW=datetime(2026,12,25,20,30,tzinfo=timezone.utc)

def sample(label,stamp=NOW):
    return dict(scope=meter.SCOPES[label],source="pythonanywhere_provider_dashboard",
                unit="GB",precision="rounded_provider_display",
                used=23.9 if label=="File Storage" else 3.6,
                quota=25 if label=="File Storage" else 10,
                percent=96 if label=="File Storage" else 36,
                captured_at=stamp.isoformat())

class ProviderMeters(unittest.TestCase):
    def test_preserve_provider_rounded_scope_and_percentage(self):
        for label,expected in [("File Storage",96),("Postgres Storage",36)]:
            row=meter.project_meter(label,sample(label),now=NOW)
            self.assertEqual(row["value"],expected)
            self.assertEqual(row["unit"],"GB")
            self.assertEqual(row["scope"],meter.SCOPES[label])
            self.assertEqual(row["status"],"fresh")

    def test_freshness_independent_no_restamp(self):
        row=meter.project_meter("File Storage",sample("File Storage",NOW-timedelta(hours=2)),now=NOW)
        self.assertTrue(row["stale"])
        self.assertEqual(row["age_seconds"],7200)
        self.assertIsNone(meter.project_meter("Postgres Storage",sample("Postgres Storage",NOW+timedelta(seconds=1)),now=NOW))

    def test_small_rounded_values_use_plausible_intervals_not_exact_division(self):
        base=sample("Postgres Storage")
        row=meter.project_meter("Postgres Storage",dict(base,used=0.1,quota=0.2,percent=40),now=NOW)
        self.assertEqual(row["value"],40)
        row=meter.project_meter("Postgres Storage",dict(base,used=0.0,quota=1.0,percent=4),now=NOW)
        self.assertEqual(row["value"],4)
        self.assertIsNone(meter.project_meter("Postgres Storage",dict(base,used=0.1,quota=10.0,percent=90),now=NOW))
        self.assertIsNone(meter.project_meter("Postgres Storage",dict(base,used=0.12,quota=0.2,percent=60),now=NOW))

    def test_wrong_scope_bad_data_unknown(self):
        base=sample("Postgres Storage")
        for altered in [dict(base,scope="current_database"),dict(base,unit="bytes"),dict(base,percent=96),
                        dict(base,captured_at=None),dict(base,used=True)]:
            self.assertIsNone(meter.project_meter("Postgres Storage",altered,now=NOW))

    def test_missing_configured_meter_does_not_relabel_legacy_database(self):
        old={"label":"Postgres Storage","value":19,"status":"fresh","scope":"current_database"}
        row=meter.prefer_provider_meter(old,{},"Postgres Storage")
        self.assertIsNone(row["value"])
        self.assertEqual(row["status"],"unknown")
        self.assertEqual(row["scope"],meter.SCOPES["Postgres Storage"])

    @unittest.skipUnless(os.name=="posix","native config path modes")
    def test_configured_storage_fails_closed_and_reads_only_fixed_receipt(self):
        from dashboards import scheduled_attempt_receipt as schedule
        with tempfile.TemporaryDirectory() as root:
            directory=Path(root); config=directory/"reader-config.json"
            path=directory/"storage-meters.json"
            path.write_bytes(meter.encode_receipt({"File Storage":sample("File Storage")},now=NOW));path.chmod(0o600)
            self.assertEqual(meter.configured_meters(directory=directory),{})
            config.write_text(json.dumps({"schema":schedule.READER_CONFIG_SCHEMA,"bindings":{
                "primary":{"task_id":1234,"command_sha256":"a"*64},"execute":{"task_id":1235,"command_sha256":"b"*64}}}));config.chmod(0o600)
            from unittest.mock import patch
            with patch.object(meter,"read_meters",return_value={"File Storage":{"value":96}}) as read:
                self.assertEqual(meter.configured_meters(directory=directory),{"File Storage":{"value":96}})
                read.assert_called_once_with(path)
            config.chmod(0o640)
            self.assertEqual(meter.configured_meters(directory=directory),{})

    def test_local_receipt_hash_independent_rows(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/"meters.json"
            meters={"File Storage":sample("File Storage"),"Postgres Storage":dict(sample("Postgres Storage"),scope="unknown")}
            with self.assertRaises(ValueError):
                meter.encode_receipt(meters,now=NOW)
            body=dict(schema=meter.SCHEMA,meters=meters,sha256=hashlib.sha256(meter._canonical(meters)).hexdigest())
            path.write_text(json.dumps(body)); path.chmod(0o600)
            self.assertEqual(set(meter.read_meters(path,now=NOW)),{"File Storage"})
            body["sha256"]="0"*64
            path.write_text(json.dumps(body))
            self.assertEqual(meter.read_meters(path,now=NOW),{})
            path.write_bytes(meter.encode_receipt({"File Storage":sample("File Storage")},now=NOW))
            self.assertEqual(meter.read_meters(path,now=NOW)["File Storage"]["value"],96)

if __name__=="__main__":
    unittest.main()
