"""Fixed single-use public synthetic development controller. Source candidate only."""
import hashlib,json,os,pathlib,re,stat,sys,tempfile,time
SOURCE_SHA="4b66998f32438a9d2fb28ff4dcca3a6e962cfdd01881284d95f4f5697f967862"
BRANCH="refs/heads/codex/pipeline-npm11213-functional-once-20270101"
REPO="RasPatrick55-dev/JBRAVO_Screener"
STATE={"status":"HOLD_NO_RETRY","scope":"fictional-functional-only","syscall_attempt_observation":"UNKNOWN","operational_authority":False}
def need(x):
    if not x:raise RuntimeError("HOLD")
def digest(b):return hashlib.sha256(b).hexdigest()
def load(raw):
    def unique(pairs):
        o={}
        for k,v in pairs:need(k not in o);o[k]=v
        return o
    return json.loads(raw,object_pairs_hook=unique)
def read(p,cap=65536,expected=None):
    need(os.path.realpath(p)==str(p))
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        s=os.fstat(fd);need(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and 0<s.st_size<=cap)
        raw=os.read(fd,cap+1);t=os.fstat(fd)
        key=lambda z:(z.st_dev,z.st_ino,z.st_size,z.st_mtime_ns,z.st_ctime_ns)
        need(len(raw)==s.st_size and key(s)==key(t)==key(os.lstat(p)))
        if expected is not None:need(digest(raw)==expected)
        return raw
    finally:os.close(fd)
def entry():
    STATE["phase"]="GATE"
    need(len(sys.argv)==2 and re.fullmatch(r"[0-9a-f]{64}",sys.argv[1]) is not None)
    base=pathlib.Path(__file__).resolve().parent
    gate=load(read(base/"APPROVED_SCOPE.json",16384,sys.argv[1]))
    need(type(gate)is dict and set(gate)=={"scope","source_sha256","one_use_external_claim_sha256","independent_review_sha256","image_risk_acceptance_sha256","runner_image_version","parent","registry_pull_scope","run_attempt"})
    need(gate["scope"]=="FICTIONAL_FUNCTIONAL_ONLY_NO_NATIVE_ATTEMPT_PROOF" and gate["source_sha256"]==SOURCE_SHA and type(gate["run_attempt"])is int and gate["run_attempt"]==1)
    for k in ("one_use_external_claim_sha256","independent_review_sha256","image_risk_acceptance_sha256"):
        need(type(gate[k])is str and re.fullmatch(r"[0-9a-f]{64}",gate[k]) is not None)
    need(gate["registry_pull_scope"]=="ONE_DIGEST_PINNED_PODMAN_PULL_TRANSPORT_NOT_BYTE_OR_RETRY_PROOF")
    need(gate["runner_image_version"]=="20261129.29.1" and re.fullmatch(r"[0-9a-f]{40}",gate["parent"]) is not None and os.environ.get("APPROVED_PARENT")==gate["parent"])
    need(os.environ.get("ImageOS")=="ubuntu24" and os.environ.get("ImageVersion")==gate["runner_image_version"])
    need(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux"
         and os.environ.get("GITHUB_REF")==BRANCH and os.environ.get("GITHUB_EVENT_NAME")=="push" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1")
    need(re.fullmatch(r"[0-9a-f]{40}",os.environ.get("GITHUB_SHA","")) is not None)
    STATE["phase"]="SOURCE_PINS"
    m=load(read(base/"SOURCE_MANIFEST.json",16384,SOURCE_SHA));need(m["schema"]=="npm11213-functional-source-v1")
    files={}
    for r in m["files"]:
        p=r["path"];need(type(p)is str and re.fullmatch(r"(?:fixture/)?[A-Za-z0-9_.-]+",p) is not None and p not in files and ".." not in p)
        b=read(base/p,65536,r["sha256"]);need(len(b)==r["bytes"]);files[p]=b
    need(len(files)==15)
    # Verified import paths only, inert before gate. Whole review directory is not mounted.
    sys.path.insert(0,str(base))
    from podman_route_npm import Route
    from podman_operator_npm import run_one
    deadline=time.monotonic()+420
    wd=pathlib.Path(tempfile.mkdtemp(prefix="jbravo-npm-neutral-"))
    STATE["phase"]="ENGINE_PREFLIGHT"
    route=Route(wd,deadline-360,STATE,files["seccomp-upstream-v0.57.4.json"])
    STATE["phase"]="ONE_IMAGE_PULL"
    route.pull(deadline-210);route.verify_image(deadline-200)
    source=wd/"source";empty=wd/"wheels";review=wd/"review"
    for p in (source,empty,review):p.mkdir(mode=0o755);p.chmod(0o755)
    (review/"fixture").mkdir(mode=0o755);(review/"fixture").chmod(0o755)
    selected=["functional.mjs","fixture/PACKUMENTS.json","fixture/ROOT_SUCCESS.json","fixture/ROOT_BUNDLE.json","fixture/verify-lock.mjs","fixture/registry-fixture.mjs"]
    for n in selected:
        p=review/n
        with p.open("xb") as f:f.write(files[n])
        p.chmod(0o444)
    need(not list(source.iterdir()) and not list(empty.iterdir()))
    STATE["phase"]="FUNCTIONAL_CONTAINER"
    import uuid
    result=run_one(route,"jbravo-npm-neutral-"+uuid.uuid4().hex,str(source),str(empty),str(review),SOURCE_SHA,deadline,STATE,"FUNCTIONAL")
    need(result["scope_sha256"]==SOURCE_SHA)
    for n in selected:need(read(review/n,65536)==files[n])
    STATE["phase"]="TERMINAL";STATE["status"]="FUNCTIONAL_SYNTHETIC_PASS"
if __name__=="__main__":
    try:entry()
    except Exception:
        print(json.dumps(STATE,separators=(",",":"),sort_keys=True));raise SystemExit(2)
    print(json.dumps(STATE,separators=(",",":"),sort_keys=True))
