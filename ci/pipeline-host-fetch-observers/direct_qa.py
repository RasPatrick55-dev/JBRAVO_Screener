"""Inert direct-QA plan and strict Vitest4.1.12 report projection. No process or file operations."""
import hashlib
import json
import math
import re

ACTUAL_ADMISSION = None
ROOT = "/project/frontend"
FILES = {
    ROOT + "/src/components/screener/pricingSummary.test.ts": (
        "source-bound Pipeline pricing summary",
        ("renders NO_SIGNALS with independently verified counts",
         "renders NO_PRICEABLE_SELECTION with independently verified counts",
         "renders PARTIALLY_PRICED with independently verified counts",
         "renders ALL_PRICED with independently verified counts",
         "never derives totals from displayed or filtered rows",
         "suppresses cached counts on refresh failure, loading or noninitial refresh",
         "does not trust missing, legacy, pending, or mismatched evidence",
         "requires the exact non-authorizing backend source identity and completion scope",
         "refuses invalid or contradictory population/outcome values"),
    ),
    ROOT + "/qa/ScreenerPricingLifecycle.test.tsx": (
        "Screener Picks rendered pricing read lifecycle",
        ("does not publish timed-out same-generation pricing after a newer unknown response",),
    ),
}
SOURCE_SHA = {
    next(iter(FILES)): "82bb6bf64ae0e0b1dd947c1620d27b67b28fab5571f294c7e03821dd0e307ee5",
    tuple(FILES)[1]: "9483aafe6d3cdc060854d4bde674aeeceb4436276144dbb557fdaf8841c8bd20",
}
CONFIG_SHA = "a24e5c46a8c107da99569009683bb19d6cb032bd6877638930106b586b093931"
CONFIG_BYTES = 561
WRAPPER_SHA = "f2b9d85fc3aa093550e76a5392f406acc0a4501c4b7049d126c933844e046d9b"
WRAPPER_BYTES = 20636
WRAPPER_PATH = "/review/qa-cache.mjs"
MAX_REPORT = 65536
COUNTS = dict(numTotalTestSuites=4, numPassedTestSuites=4,
              numFailedTestSuites=0, numPendingTestSuites=0,
              numTotalTests=10, numPassedTests=10, numFailedTests=0,
              numPendingTests=0, numTodoTests=0)
SNAPSHOT = dict(added=0, failure=False, filesAdded=0, filesRemoved=0,
                filesRemovedList=[], filesUnmatched=0, filesUpdated=0, matched=0,
                total=0, unchecked=0, uncheckedKeysByFile=[], unmatched=0,
                updated=0, didUpdate=False)
class Hold(ValueError):
    pass

def need(ok, code):
    if not ok:
        raise Hold(code)

def sha(x):
    return hashlib.sha256(x).hexdigest()

def is_sha(x):
    return type(x) is str and re.fullmatch("[0-9a-f]{64}", x) is not None

def exact(x, y):
    # Prevent bool/int equivalence, including nested snapshot data.
    if type(x) is not type(y):
        return False
    if type(y) is dict:
        return x.keys() == y.keys() and all(exact(x[k], v) for k, v in y.items())
    if type(y) is list:
        return len(x) == len(y) and all(exact(a,b) for a,b in zip(x,y))
    return x == y

def shape(x, keys, stage):
    need(type(x) is dict and x.keys() == set(keys), stage)

def num(x, stage):
    need(type(x) in (int, float) and 0 <= x <= 2**53-1 and math.isfinite(x), stage)
    return x

def unique(pairs):
    out = {}
    for k, v in pairs:
        need(k not in out, "DUPLICATE_KEY")
        out[k] = v
    return out

def finite(x):
    y = float(x)
    need(math.isfinite(y), "NONFINITE")
    return y

def bad_constant(_):
    raise Hold("NONFINITE")

def plan(nonce):
    need(is_sha(nonce), "NONCE")
    scratch = "/tmp/jbravo-qa-" + nonce
    return {
        "cwd": ROOT,
        "argv": ["/usr/local/bin/node", ROOT+"/node_modules/vitest/vitest.mjs",
                 "run", "--config="+WRAPPER_PATH, "--configLoader=native",
                 "--no-cache", "--no-file-parallelism", "--maxWorkers=1",
                 "--pool=forks", "--retry=0", "--reporter=json",
                 "--outputFile="+scratch+"/report.json", *FILES],
        "env": {"CI":"1", "NODE_DISABLE_COMPILE_CACHE":"1", "HOME":scratch,
                "TMPDIR":scratch, "PATH":"/usr/local/bin:/usr/bin:/bin",
                "LANG":"C.UTF-8"},
        "report": scratch+"/report.json",
        "wrapper_path": WRAPPER_PATH, "wrapper_sha256": WRAPPER_SHA,
        "config_path": ROOT+"/vite.config.ts", "config_sha256": CONFIG_SHA,
        "vite_cache_dir": scratch+"/vite-cache/vitest/da39a3ee5e6b4b0d3255bfef95601890afd80709",
        "stdin":"CLOSED_NO_TTY", "launch_allowed":False,
        "actual_admission": "UNBOUND_HOLD",
    }

def validate_source_bytes(config, wrapper):
    need(type(config) is bytes and len(config)==CONFIG_BYTES and sha(config)==CONFIG_SHA, "CONFIG_PIN")
    need(type(wrapper) is bytes and len(wrapper)==WRAPPER_BYTES and sha(wrapper)==WRAPPER_SHA, "WRAPPER_PIN")
    return {"status":"SOURCE_PIN_SHAPE_MATCH", "actual_admission":False}

def validate_plan(candidate, nonce):
    need(exact(candidate, plan(nonce)), "PLAN_MISMATCH")
    return {"status":"PLAN_SHAPE_MATCH", "actual_admission":False}

def refuse_dispatch(*_args, **_kwargs):
    raise Hold("ACTUAL_ADMISSION_UNBOUND")

def project(raw):
    """Strict byte-only shape; no genuine reporter, file or process assertion."""
    need(type(raw) is bytes and 1 <= len(raw) <= MAX_REPORT, "REPORT_SIZE")
    try:
        o = json.loads(raw.decode("utf-8", "strict"), object_pairs_hook=unique,
                       parse_float=finite, parse_constant=bad_constant)
        shape(o, {*COUNTS, "snapshot", "startTime", "success", "testResults"}, "TOP")
        need(all(exact(o[k], v) for k,v in COUNTS.items()), "COUNTS")
        need(o["success"] is True and exact(o["snapshot"], SNAPSHOT), "SUCCESS_SNAPSHOT")
        start = num(o["startTime"], "START")
        need(start > 0, "START")
        rows = o["testResults"]
        need(type(rows) is list and len(rows) == len(FILES), "FILES")
        seen = set()
        for row in rows:
            shape(row, {"assertionResults","startTime","endTime","status","message","name"}, "FILE_SHAPE")
            f = row["name"]
            need(type(f) is str and f in FILES and f not in seen, "FILE_IDENTITY")
            seen.add(f)
            need(row["status"] == "passed" and row["message"] == "", "FILE_STATUS")
            need(start <= num(row["startTime"],"FILE_TIME") <= num(row["endTime"],"FILE_TIME"),"FILE_TIME")
            suite, titles = FILES[f]
            assertions = row["assertionResults"]
            need(type(assertions) is list and len(assertions) == len(titles), "TEST_COUNT")
            done = set()
            for a in assertions:
                shape(a, {"ancestorTitles","fullName","status","title","duration","failureMessages","meta","tags"}, "ASSERTION_SHAPE")
                t = a["title"]
                need(type(t) is str and t in titles and t not in done, "TEST_IDENTITY")
                done.add(t)
                need(exact(a["ancestorTitles"], [suite]) and a["fullName"] == suite+" "+t, "TEST_ANCESTRY")
                need(a["status"] == "passed" and exact(a["failureMessages"], []) and
                     exact(a["meta"], {}) and exact(a["tags"], []), "ASSERTION_STATUS")
                num(a["duration"], "DURATION")
        need(seen == FILES.keys(), "FILES")
        return {"status":"REPORT_SHAPE_PASS", "report_sha256":sha(raw),
                "report_bytes":len(raw), "files":2, "tests":10,
                "actual_qa":False, "operational_authority":False}
    except Hold:
        raise
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise Hold("MALFORMED") from None

def project_with_fixture_closure(raw, receipt):
    """Closure/readback fields are supplied fixture assertions, not verification."""
    p = project(raw)
    shape(receipt, {"exit","pid","reaped","unknown_descendants","terminal_sha256",
                    "report_sha256","report_bytes","report_path","device","inode",
                    "nofollow_regular","nlink","owned_exclusive_dir","stable_readback",
                    "nonce"}, "CLOSURE_SHAPE")
    need(is_sha(receipt["nonce"]), "NONCE")
    need(exact(receipt["exit"],0) and exact(receipt["pid"],0) and
         receipt["reaped"] is True and receipt["unknown_descendants"] is False and
         is_sha(receipt["terminal_sha256"]), "CLOSURE")
    need(receipt["report_sha256"] == p["report_sha256"] and
         exact(receipt["report_bytes"],p["report_bytes"]) and
         receipt["report_path"] == plan(receipt["nonce"])["report"] and
         type(receipt["device"]) is int and receipt["device"] >= 0 and
         type(receipt["inode"]) is int and receipt["inode"] > 0 and
         receipt["nofollow_regular"] is True and exact(receipt["nlink"],1) and
         receipt["owned_exclusive_dir"] is True and receipt["stable_readback"] is True,
         "REPORT_CUSTODY")
    return {**p, "status":"FIXTURE_REPORT_CLOSURE_SHAPE_PASS", "terminal_sha256":receipt["terminal_sha256"]}
