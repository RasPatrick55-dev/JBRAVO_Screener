"""Contained future entrypoint. Review candidate ONLY; never dispatched by current workflow."""
import contextlib,hashlib,importlib.metadata,importlib.util,json,os,pathlib,re,runpy,socket,stat,subprocess,sys,tempfile,zipfile
ACTUAL_SCOPE_SHA=None # filled from trusted outer exact argv, not an independent grant
LOCK_SHA="35cb9a25efbf8e5fcccfa22d2a8ec67a8a516ee9cffeb7be798c82aba4c19841"
PIP_SHA="5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb"
SOURCE_SHA="24c862f745dab05c0d537364fae64f3203c4f6836980fc1879ab2bf6a4df8a15"
SOURCE_COUNT=97
SOURCE_BYTES=2979810
TEST_FILE="tests/test_pipeline_pricing_reporting_r004.py"
NODE_COUNTS={
 TEST_FILE+"::test_native_r004_four_pricing_outcomes":4,
 TEST_FILE+"::test_native_r004_filtered_rows_do_not_change_total":1,
 TEST_FILE+"::test_native_r004_generation_mismatch_clears_bound_counts":3,
 TEST_FILE+"::test_native_r004_real_webull_receipt_is_not_iex_pricing":1,
 TEST_FILE+"::test_native_r004_actual_control_mismatch_fails_closed":1,
}
NODES=list(NODE_COUNTS)
TEST_COUNT=10
STATE={"child_stage":"SCOPE","child_reason":None,"source_files_verified":0,"wheel_files_verified":0,
       "expected_installed_files":0,"verified_installed_files":0,"distribution_count":None,
       "pip_exit":None,"pytest_exit":None,"collected":None,"passed":None,"skipped":None,"failed":None,
       "namespace_verified":0,"node_scope_verified":0}
STAGES={"SCOPE","PREFLIGHT","SOURCE_READBACK","WHEEL_READBACK","PIP_INSTALL","INSTALLED_EXPECTED",
        "INSTALLED_READBACK","DISTRO_READBACK","PYTEST_CHILD","PYTEST_CHILD_PREFLIGHT","PYTEST_IMPORT","PYTEST_EXECUTION","TERMINAL_PASS"}
REASONS={"CONTAINED_HOLD","SCOPE_MISMATCH","PREFLIGHT_MISMATCH","SOURCE_MISMATCH","WHEEL_MISMATCH",
         "PIP_TIMEOUT","PIP_NONZERO","WHEEL_PATH_INVALID","DATA_RELOCATION_UNSUPPORTED","EXECUTABLE_PTH",
         "EXPECTED_DUPLICATE","WHEEL_MEMBER_SIZE_MISMATCH","INSTALLED_SYMLINK","INSTALLED_UNEXPECTED_PATH",
         "INSTALLED_SHA_OR_SIZE_MISMATCH","INSTALLED_MISSING_FILE","DISTRO_IDENTITY_MISMATCH",
         "PYTEST_CHILD_TIMEOUT","PYTEST_CHILD_RECEIPT_UNKNOWN","PYTEST_COUNT_OR_EXIT_MISMATCH","PYTEST_NAMESPACE_MISMATCH","PYTEST_NODE_SCOPE_MISMATCH","PYTEST_COLLECTION_FAILED","UNCLASSIFIED"}
def need(v,reason="CONTAINED_HOLD"):
    if not v:
        STATE["child_reason"]=reason
        raise RuntimeError("CONTAINED_HOLD")
def receipt(ok):
    return {"status":"PUBLIC_DIRECT_10_CASES_PASSED" if ok else "HOLD_CONTAINED",**STATE,"production_parity":False}
def validate_child(raw):
    need(type(raw)is bytes and 0<len(raw)<=4096,"PYTEST_CHILD_RECEIPT_UNKNOWN")
    try:o=json.loads(raw)
    except Exception:need(False,"PYTEST_CHILD_RECEIPT_UNKNOWN")
    need(type(o)is dict and set(o)==set(receipt(False)),"PYTEST_CHILD_RECEIPT_UNKNOWN")
    need(o["status"] in ("HOLD_CONTAINED","PUBLIC_DIRECT_10_CASES_PASSED") and o["production_parity"] is False
         and o["child_stage"] in STAGES and (o["child_reason"] is None or o["child_reason"] in REASONS),"PYTEST_CHILD_RECEIPT_UNKNOWN")
    for k in set(STATE)-{"child_stage","child_reason"}:
        v=o[k]
        need(v is None or (type(v)is int and (-(2**31)<=v<=2**31-1 if k.endswith("_exit") else 0<=v<=100000)),"PYTEST_CHILD_RECEIPT_UNKNOWN")
    return o
def digest(p,cap):
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        st=os.fstat(fd);need(stat.S_ISREG(st.st_mode) and st.st_size<=cap)
        h=hashlib.sha256();n=0
        while True:
            b=os.read(fd,65536)
            if not b:break
            n+=len(b);need(n<=cap);h.update(b)
        need(n==st.st_size)
        return n,h.hexdigest()
    finally:os.close(fd)
def isolate():
    need(sys.version_info[:3]==(3,12,16) and os.getuid()==65534 and os.getgid()==65534)
    status={k:v.strip() for k,v in (l.split(":",1) for l in pathlib.Path("/proc/self/status").read_text().splitlines() if ":" in l)}
    need(int(status["CapEff"],16)==0 and status["NoNewPrivs"]=="1" and status["Seccomp"]=="2")
    need({n for _,n in socket.if_nameindex()}=={"lo"})
    need(not pathlib.Path("/var/run/docker.sock").exists())
    need(not any(k.startswith(("APCA","ALPACA","AWS","PG","GITHUB","RUNNER")) for k in os.environ))
    # Namespace/mount/egress proof additionally requires independent external Docker
    # inspect, not self-report by this child.
def main():
    need(ACTUAL_SCOPE_SHA is not None,"SCOPE_MISMATCH")
    need(digest(pathlib.Path("/review/APPROVED_SCOPE.json"),16384)[1]==ACTUAL_SCOPE_SHA,"SCOPE_MISMATCH")
    STATE["child_stage"]="PREFLIGHT"
    isolate()
    STATE["child_stage"]="SOURCE_READBACK"
    lock=pathlib.Path("/review/CONSOLIDATED_DOCUMENTARY_26_WHEEL_LOCK_R001.json")
    need(digest(lock,44553)==(44553,LOCK_SHA))
    rows=json.loads(lock.read_bytes())["rows"];need(len(rows)==26)
    manifest=pathlib.Path("/review/SOURCE_MANIFEST.json")
    need(digest(manifest,36094)==(36094,SOURCE_SHA),"SOURCE_MISMATCH")
    pack=json.loads(manifest.read_bytes());source_rows=pack["rows"]
    need(pack["schema"]=="jbravo-pricing-r004-direct-ci-source.v1" and
         pack["parent_count"]==96 and pack["addition_count"]==1 and pack["count"]==SOURCE_COUNT and
         pack["total_final_bytes"]==SOURCE_BYTES and len(source_rows)==SOURCE_COUNT and
         len({r["path"] for r in source_rows})==SOURCE_COUNT and
         sum(r["final_bytes"] for r in source_rows)==SOURCE_BYTES,"SOURCE_MISMATCH")
    source_root=pathlib.Path("/source");expected_files=set();expected_dirs=set()
    for r in source_rows:
        rel=pathlib.PurePosixPath(r["path"])
        need(not rel.is_absolute() and ".." not in rel.parts,"SOURCE_MISMATCH")
        expected_files.add(str(rel))
        expected_dirs.update(str(x) for x in rel.parents if str(x)!=".")
        p=source_root/rel
        need(os.path.realpath(p)==str(p) and digest(p,r["final_bytes"])==(r["final_bytes"],r["final_sha256"]),"SOURCE_MISMATCH")
        STATE["source_files_verified"]+=1
    actual_files=set();actual_dirs=set()
    for p in source_root.rglob("*"):
        need(not p.is_symlink(),"SOURCE_MISMATCH")
        rel=str(p.relative_to(source_root))
        if p.is_file():actual_files.add(rel)
        elif p.is_dir():actual_dirs.add(rel)
        else:need(False,"SOURCE_MISMATCH")
    need(actual_files==expected_files and actual_dirs==expected_dirs and STATE["source_files_verified"]==SOURCE_COUNT,"SOURCE_MISMATCH")
    STATE["child_stage"]="WHEEL_READBACK"
    wheels=pathlib.Path("/wheels")
    expected={r["filename"] for r in rows}|{"pip-26.3.1-py3-none-any.whl"}
    need({p.name for p in wheels.iterdir()}==expected)
    for r in rows:
        need(digest(wheels/r["filename"],r["wheel_bytes"])==(r["wheel_bytes"],r["wheel_sha256"]),"WHEEL_MISMATCH")
        STATE["wheel_files_verified"]+=1
    pip=wheels/"pip-26.3.1-py3-none-any.whl"
    need(digest(pip,1951159)==(1951159,PIP_SHA),"WHEEL_MISMATCH")
    STATE["wheel_files_verified"]+=1
    STATE["child_stage"]="PIP_INSTALL"
    req=pathlib.Path("/tmp/requirements-reviewed.txt")
    req.write_text("".join(f'{r["name"]}=={r["version"]} --hash=sha256:{r["wheel_sha256"]}\n' for r in rows),encoding="ascii")
    # Fresh child startup for installer ONLY; exact pinned pip wheel in sys.path,
    # no image bundled pip or site processing. No app imports before install.
    code="import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')"
    try:
        p=subprocess.run([sys.executable,"-I","-B","-S","-c",code,str(pip),"--isolated","install",
        "--disable-pip-version-check","--no-input","--no-index","--no-deps","--require-hashes",
        "--only-binary=:all:","--no-compile","--find-links","/wheels","--target","/tmp/deps",
        "-r",str(req)],check=False,timeout=120,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:need(False,"PIP_TIMEOUT")
    STATE["pip_exit"]=p.returncode;need(p.returncode==0,"PIP_NONZERO")
    # Verify every wheel-derived installed file against original wheel bytes.
    # Unknown relocation, extra code or executable .pth is a HOLD, never bypassed.
    verify_installed(rows,wheels,pathlib.Path("/tmp/deps"))
    # Child fresh isolated startup for original pytest, not pip interpreter.
    STATE["child_stage"]="PYTEST_CHILD"
    with tempfile.TemporaryFile() as out:
        try:
            child=subprocess.run([sys.executable,"-I","-B","-S",__file__,ACTUAL_SCOPE_SHA,"test"],
                                 cwd="/source",check=False,timeout=300,stdout=out,stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:need(False,"PYTEST_CHILD_TIMEOUT")
        need(out.tell()<=4096,"PYTEST_CHILD_RECEIPT_UNKNOWN");out.seek(0);o=validate_child(out.read(4097))
    need(o["child_stage"] in ("SCOPE","PREFLIGHT","PYTEST_CHILD_PREFLIGHT","PYTEST_IMPORT","PYTEST_EXECUTION","TERMINAL_PASS"),"PYTEST_CHILD_RECEIPT_UNKNOWN")
    for k in ("child_stage","child_reason","pytest_exit","collected","passed","skipped","failed","namespace_verified","node_scope_verified"):STATE[k]=o[k]
    if child.returncode!=0 or o["status"]!="PUBLIC_DIRECT_10_CASES_PASSED":
        if STATE["child_reason"] is None:STATE["child_reason"]="PYTEST_COUNT_OR_EXIT_MISMATCH"
        raise RuntimeError("CONTAINED_HOLD")
    need(STATE["pytest_exit"]==0 and STATE["collected"]==TEST_COUNT and STATE["passed"]==TEST_COUNT and STATE["namespace_verified"]==1 and STATE["node_scope_verified"]==1
         and STATE["skipped"]==0 and STATE["failed"]==0,"PYTEST_COUNT_OR_EXIT_MISMATCH")
    STATE["child_stage"]="TERMINAL_PASS"

def normalized(s):return re.sub(r"[-_.]+","-",s).lower()
def verify_installed(rows,wheels,root):
    STATE["child_stage"]="INSTALLED_EXPECTED"
    expected={}; metadata=set()
    for r in rows:
        with zipfile.ZipFile(wheels/r["filename"]) as z:
            for i in z.infolist():
                if i.is_dir():continue
                p=pathlib.PurePosixPath(i.filename)
                need(not p.is_absolute() and ".." not in p.parts and i.orig_filename==i.filename,"WHEEL_PATH_INVALID")
                # Installer-generated command scripts never used in this task.
                if p.parts[0].endswith(".data"):
                    need(len(p.parts)>=3,"DATA_RELOCATION_UNSUPPORTED")
                    if p.parts[1]=="scripts":continue
                    need(p.parts[1] in ("purelib","platlib"),"DATA_RELOCATION_UNSUPPORTED")
                    p=pathlib.PurePosixPath(*p.parts[2:])
                if p.name=="RECORD" and p.parts[0].endswith(".dist-info"):
                    metadata.add(p.parts[0]);continue
                need(not p.name.endswith(".pth"),"EXECUTABLE_PTH")
                need(str(p) not in expected,"EXPECTED_DUPLICATE")
                with z.open(i) as f:
                    h=hashlib.sha256();n=0
                    while True:
                        b=f.read(65536)
                        if not b:break
                        n+=len(b);need(n<=i.file_size,"WHEEL_MEMBER_SIZE_MISMATCH");h.update(b)
                expected[str(p)]=(n,h.hexdigest())
                STATE["expected_installed_files"]+=1
    STATE["child_stage"]="INSTALLED_READBACK"
    actual={}
    for p in root.rglob("*"):
        need(not p.is_symlink(),"INSTALLED_SYMLINK")
        if p.is_dir():continue
        rel=p.relative_to(root).as_posix();need(p.is_file(),"INSTALLED_UNEXPECTED_PATH")
        if rel in expected:
            try:actual[rel]=digest(p,expected[rel][0])
            except Exception:need(False,"INSTALLED_SHA_OR_SIZE_MISMATCH")
            need(actual[rel]==expected[rel],"INSTALLED_SHA_OR_SIZE_MISMATCH")
            STATE["verified_installed_files"]+=1
        else:
            parts=rel.split("/")
            # Generated metadata and command entrypoints are not importable
            # application code and never executed; no arbitrary extra module.
            need((len(parts)==2 and parts[0] in metadata and parts[1] in
                  ("RECORD","INSTALLER","REQUESTED","direct_url.json"))
                 or (len(parts)==2 and parts[0]=="bin" and re.fullmatch(r"[A-Za-z0-9_.-]+",parts[1])),"INSTALLED_UNEXPECTED_PATH")
    need(set(actual)==set(expected),"INSTALLED_MISSING_FILE")
    need(actual==expected,"INSTALLED_SHA_OR_SIZE_MISMATCH")
    STATE["child_stage"]="DISTRO_READBACK"
    dists=list(importlib.metadata.distributions(path=[str(root)]))
    found={normalized(d.metadata["Name"]):d.version for d in dists}
    STATE["distribution_count"]=len(dists)
    need(len(dists)==len(rows) and found=={normalized(r["name"]):r["version"] for r in rows},"DISTRO_IDENTITY_MISMATCH")

class Sink:
    def write(self,s):return len(s)
    def flush(self):pass
    encoding="utf-8"
    def isatty(self):return False
def test():
    need(ACTUAL_SCOPE_SHA is not None,"SCOPE_MISMATCH")
    need(digest(pathlib.Path("/review/APPROVED_SCOPE.json"),16384)[1]==ACTUAL_SCOPE_SHA,"SCOPE_MISMATCH")
    STATE["child_stage"]="PREFLIGHT"
    isolate()
    STATE["child_stage"]="PYTEST_CHILD_PREFLIGHT"
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
    os.environ["PGPASSFILE"]="/tmp/empty-pass"
    os.environ["PGSERVICEFILE"]="/tmp/empty-service"
    for p in ("empty-pass","empty-service"):pathlib.Path("/tmp",p).touch(exist_ok=False)
    sys.path[:0]=["/source","/tmp/deps"]
    def audit(event,args):
        if event.startswith("socket.") or event in ("subprocess.Popen","os.system","os.posix_spawn"):
            raise RuntimeError("NO_TEST_NETWORK_OR_PROCESS")
    sys.addaudithook(audit)
    STATE["child_stage"]="PYTEST_IMPORT"
    import pytest
    # Exact namespace package, same root/deps paths and explicit pytest prepend.
    spec=importlib.util.find_spec("tests")
    need(spec is not None and spec.origin is None and set(spec.submodule_search_locations or [])=={"/source/tests"},"PYTEST_NAMESPACE_MISMATCH")
    need(pathlib.Path(pytest.__file__).resolve()==pathlib.Path("/tmp/deps/pytest/__init__.py"),"PYTEST_NAMESPACE_MISMATCH")
    class Counts:
        collected=0;passed=0;skipped=0;failed=0
        def pytest_collectreport(self,report):
            if report.failed:STATE["child_reason"]="PYTEST_COLLECTION_FAILED"
        def pytest_collection_finish(self,session):
            self.collected=len(session.items);STATE["collected"]=self.collected
            # pytest prepend for this non-package test directory is the
            # documented source of the existing top-level strategy_fixtures import.
            # No manually added test path, fallback or module substitution.
            actual={}
            for item in session.items:
                base=item.nodeid.split("[",1)[0]
                actual[base]=actual.get(base,0)+1
                need(item.get_closest_marker("alpaca_optional") is not None,"PYTEST_NODE_SCOPE_MISMATCH")
                need(str(pathlib.Path(item.module.__file__).resolve())=="/source/"+TEST_FILE,"PYTEST_NAMESPACE_MISMATCH")
            need(actual==NODE_COUNTS,STATE["child_reason"] or "PYTEST_NODE_SCOPE_MISMATCH")
            STATE["node_scope_verified"]=1
            for name,file in (("tests.test_setup_selection","test_setup_selection.py"),
                              ("tests.test_strategy_pipeline","test_strategy_pipeline.py"),
                              ("strategy_fixtures","strategy_fixtures.py")):
                module=sys.modules.get(name)
                need(module is not None and str(pathlib.Path(module.__file__).resolve())=="/source/tests/"+file,
                     "PYTEST_NAMESPACE_MISMATCH")
            namespace=sys.modules.get("tests")
            need(namespace is not None and namespace.__spec__.origin is None and set(namespace.__path__)=={"/source/tests"},
                 "PYTEST_NAMESPACE_MISMATCH")
            STATE["namespace_verified"]=1
        def pytest_runtest_logreport(self,report):
            if report.skipped:self.skipped+=1;STATE["skipped"]=self.skipped
            if report.failed:self.failed+=1;STATE["failed"]=self.failed
            if report.when=="call" and report.passed:self.passed+=1;STATE["passed"]=self.passed
    c=Counts();STATE["child_stage"]="PYTEST_EXECUTION"
    STATE.update(collected=None,passed=0,skipped=0,failed=0)
    with contextlib.redirect_stdout(Sink()),contextlib.redirect_stderr(Sink()):
        rc=pytest.main(["-s","-q","-p","no:cacheprovider","--basetemp=/tmp/pytest-run","--import-mode=prepend","--rootdir=/source","-c","/source/pyproject.toml","-m","alpaca_optional",*NODES],plugins=[c])
    STATE["pytest_exit"]=int(rc)
    need(rc==0 and c.collected==TEST_COUNT and c.passed==TEST_COUNT and STATE["namespace_verified"]==1 and STATE["node_scope_verified"]==1 and c.skipped==0 and c.failed==0,STATE["child_reason"] or "PYTEST_COUNT_OR_EXIT_MISMATCH")
    STATE["child_stage"]="TERMINAL_PASS"
if __name__=="__main__":
    try:
        need(len(sys.argv) in (2,3) and re.fullmatch(r"[a-f0-9]{64}",sys.argv[1]) is not None)
        ACTUAL_SCOPE_SHA=sys.argv[1]
        if sys.argv[2:]==["test"]:test()
        elif len(sys.argv)==2:main()
        else:need(False)
        print(json.dumps(receipt(True),sort_keys=True,separators=(",",":")))
    except Exception:
        if STATE["child_reason"] is None:STATE["child_reason"]="UNCLASSIFIED"
        print(json.dumps(receipt(False),sort_keys=True,separators=(",",":")));raise SystemExit(2)