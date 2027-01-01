"""Contained future entrypoint. Review candidate ONLY; never dispatched by current workflow."""
import contextlib,hashlib,importlib.metadata,json,os,pathlib,re,runpy,socket,stat,subprocess,sys,zipfile
ACTUAL_SCOPE_SHA=None # filled from trusted outer exact argv, not an independent grant
LOCK_SHA="35cb9a25efbf8e5fcccfa22d2a8ec67a8a516ee9cffeb7be798c82aba4c19841"
PIP_SHA="5a08f47025d7d2502ca1434017098ba9ad26ab253cbfde8065aa4accc0d22afb"
SOURCE_SHA="9408850705cca750660aab5c444dbe20bcb2baad14fbac1ee8895c36dbcfba18"
NODES=[
"tests/test_shared_pricing_contract.py::test_existing_web_readiness_and_shared_queue_agree_all_unpriceable",
"tests/test_shared_web_api.py::test_all_unpriceable_is_visible_but_never_entry_ready",
"tests/test_shared_web_api.py::test_full_retained_api_preserves_ranked_population",
"tests/test_shared_web_api.py::test_requested_batch_change_clears_completion_and_rows",
"tests/test_shared_web_api.py::test_changed_control_receipt_fails_closed_in_actual_snapshot",
"tests/test_shared_web_api.py::test_requested_batch_change_must_clear_entry_readiness"]
def need(v):
    if not v:raise RuntimeError("CONTAINED_HOLD")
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
    need(ACTUAL_SCOPE_SHA is not None)
    need(digest(pathlib.Path("/review/APPROVED_SCOPE.json"),16384)[1]==ACTUAL_SCOPE_SHA)
    isolate()
    lock=pathlib.Path("/review/CONSOLIDATED_DOCUMENTARY_26_WHEEL_LOCK_R001.json")
    need(digest(lock,44553)==(44553,LOCK_SHA))
    rows=json.loads(lock.read_bytes())["rows"];need(len(rows)==26)
    manifest=pathlib.Path("/review/SOURCE_MANIFEST.json")
    need(digest(manifest,13332)==(13332,SOURCE_SHA))
    for r in json.loads(manifest.read_bytes())["rows"]:
        p=pathlib.Path("/source")/r["path"]
        need(digest(p,r["final_bytes"])==(r["final_bytes"],r["final_sha256"]))
    wheels=pathlib.Path("/wheels")
    expected={r["filename"] for r in rows}|{"pip-26.3.1-py3-none-any.whl"}
    need({p.name for p in wheels.iterdir()}==expected)
    for r in rows:need(digest(wheels/r["filename"],r["wheel_bytes"])==(r["wheel_bytes"],r["wheel_sha256"]))
    pip=wheels/"pip-26.3.1-py3-none-any.whl"
    need(digest(pip,1951159)==(1951159,PIP_SHA))
    req=pathlib.Path("/tmp/requirements-reviewed.txt")
    req.write_text("".join(f'{r["name"]}=={r["version"]} --hash=sha256:{r["wheel_sha256"]}\n' for r in rows),encoding="ascii")
    # Fresh child startup for installer ONLY; exact pinned pip wheel in sys.path,
    # no image bundled pip or site processing. No app imports before install.
    code="import runpy,sys;sys.path.insert(0,sys.argv.pop(1));runpy.run_module('pip',run_name='__main__')"
    subprocess.run([sys.executable,"-I","-B","-S","-c",code,str(pip),"--isolated","install",
        "--disable-pip-version-check","--no-input","--no-index","--no-deps","--require-hashes",
        "--only-binary=:all:","--no-compile","--find-links","/wheels","--target","/tmp/deps",
        "-r",str(req)],check=True,timeout=120,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    # Verify every wheel-derived installed file against original wheel bytes.
    # Unknown relocation, extra code or executable .pth is a HOLD, never bypassed.
    verify_installed(rows,wheels,pathlib.Path("/tmp/deps"))
    # Child fresh isolated startup for original pytest, not pip interpreter.
    child=subprocess.run([sys.executable,"-I","-B","-S",__file__,ACTUAL_SCOPE_SHA,"test"],
                         cwd="/source",check=False,timeout=300)
    need(child.returncode==0)

def normalized(s):return re.sub(r"[-_.]+","-",s).lower()
def verify_installed(rows,wheels,root):
    expected={}; metadata=set()
    for r in rows:
        with zipfile.ZipFile(wheels/r["filename"]) as z:
            for i in z.infolist():
                if i.is_dir():continue
                p=pathlib.PurePosixPath(i.filename)
                need(not p.is_absolute() and ".." not in p.parts and i.orig_filename==i.filename)
                # Installer-generated command scripts never used in this task.
                if p.parts[0].endswith(".data"):
                    need(len(p.parts)>=3)
                    if p.parts[1]=="scripts":continue
                    need(p.parts[1] in ("purelib","platlib"))
                    p=pathlib.PurePosixPath(*p.parts[2:])
                if p.name=="RECORD" and p.parts[0].endswith(".dist-info"):
                    metadata.add(p.parts[0]);continue
                need(not p.name.endswith(".pth") and str(p) not in expected)
                with z.open(i) as f:
                    h=hashlib.sha256();n=0
                    while True:
                        b=f.read(65536)
                        if not b:break
                        n+=len(b);need(n<=i.file_size);h.update(b)
                expected[str(p)]=(n,h.hexdigest())
    actual={}
    for p in root.rglob("*"):
        need(not p.is_symlink())
        if p.is_dir():continue
        rel=p.relative_to(root).as_posix();need(p.is_file())
        if rel in expected:actual[rel]=digest(p,expected[rel][0])
        else:
            parts=rel.split("/")
            # Generated metadata and command entrypoints are not importable
            # application code and never executed; no arbitrary extra module.
            need((len(parts)==2 and parts[0] in metadata and parts[1] in
                  ("RECORD","INSTALLER","REQUESTED","direct_url.json"))
                 or (len(parts)==2 and parts[0]=="bin" and re.fullmatch(r"[A-Za-z0-9_.-]+",parts[1])))
    need(actual==expected)
    dists=list(importlib.metadata.distributions(path=[str(root)]))
    found={normalized(d.metadata["Name"]):d.version for d in dists}
    need(len(dists)==len(rows) and found=={normalized(r["name"]):r["version"] for r in rows})

class Sink:
    def write(self,s):return len(s)
    def flush(self):pass
    encoding="utf-8"
    def isatty(self):return False
def test():
    need(ACTUAL_SCOPE_SHA is not None)
    need(digest(pathlib.Path("/review/APPROVED_SCOPE.json"),16384)[1]==ACTUAL_SCOPE_SHA)
    isolate()
    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"]="1"
    os.environ["PGPASSFILE"]="/tmp/empty-pass"
    os.environ["PGSERVICEFILE"]="/tmp/empty-service"
    for p in ("empty-pass","empty-service"):pathlib.Path("/tmp",p).touch(exist_ok=False)
    sys.path[:0]=["/source","/tmp/deps"]
    def audit(event,args):
        if event.startswith("socket.") or event in ("subprocess.Popen","os.system","os.posix_spawn"):
            raise RuntimeError("NO_TEST_NETWORK_OR_PROCESS")
    sys.addaudithook(audit)
    import pytest
    class Counts:
        collected=0;passed=0;skipped=0;failed=0
        def pytest_collection_finish(self,session):self.collected=len(session.items)
        def pytest_runtest_logreport(self,report):
            if report.skipped:self.skipped+=1
            if report.failed:self.failed+=1
            if report.when=="call" and report.passed:self.passed+=1
    c=Counts()
    with contextlib.redirect_stdout(Sink()),contextlib.redirect_stderr(Sink()):
        rc=pytest.main(["-s","-q","-p","no:cacheprovider","--basetemp=/tmp/pytest-run","-m","alpaca_optional",*NODES],plugins=[c])
    need(rc==0 and c.collected==12 and c.passed==12 and c.skipped==0 and c.failed==0)
    print('{"status":"PUBLIC_12_CASES_PASSED","collected":12,"passed":12,"skipped":0,"failed":0,"production_parity":false}')
if __name__=="__main__":
    try:
        need(len(sys.argv) in (2,3) and re.fullmatch(r"[a-f0-9]{64}",sys.argv[1]) is not None)
        ACTUAL_SCOPE_SHA=sys.argv[1]
        if sys.argv[2:]==["test"]:test()
        elif len(sys.argv)==2:main()
        else:need(False)
    except Exception:print('{"status":"HOLD_CONTAINED","retry":false}');raise SystemExit(2)