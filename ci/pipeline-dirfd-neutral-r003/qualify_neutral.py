"""Fixed single-use public synthetic development controller. Source candidate only."""
import hashlib,json,os,pathlib,re,stat,sys,tempfile,time
SOURCE_SHA="d8411a6c9c002823a5adc0ff019f0d6db1ffb9cf8cf0efc4b4a8e8d27eb77391"
BRANCH="refs/heads/codex/pipeline-dirfd-neutral-r003-once-20270101"
REPO="RasPatrick55-dev/JBRAVO_Screener"
STATE={"status":"HOLD_NO_RETRY","scope":"fictional-dirfd-neutral-only","syscall_attempt_observation":"UNKNOWN","operational_authority":False}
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
def establish_clock(approval,expiry,wall,mono):
    need(type(approval)is int and type(expiry)is int and expiry-approval==900 and approval<=wall and expiry-wall>=460)
    return (approval,expiry,wall,mono)
def check_clock(binding,wall,mono,deadline,reserve):
    approval,expiry,w0,m0=binding
    need(mono>=m0 and wall>=w0 and abs((wall-w0)-(mono-m0))<=2)
    need(approval<=wall and wall+reserve<=expiry and mono+reserve<=deadline and deadline<=m0+(expiry-w0))
    need(wall+(deadline-mono)<=expiry)
def entry():
    STATE["phase"]="GATE"
    need(len(sys.argv)==2 and re.fullmatch(r"[0-9a-f]{64}",sys.argv[1]) is not None)
    base=pathlib.Path(__file__).resolve().parent
    gate=load(read(base/"APPROVED_SCOPE.json",16384,sys.argv[1]))
    need(type(gate)is dict and set(gate)=={"scope","source_sha256","one_use_external_claim_sha256","independent_review_sha256","image_risk_acceptance_sha256","runner_image_version","parent","registry_pull_scope","run_attempt","approval_unix","expiry_unix"})
    need(gate["scope"]=="FICTIONAL_DIRFD_NEUTRAL_ONLY" and gate["source_sha256"]==SOURCE_SHA and type(gate["run_attempt"])is int and gate["run_attempt"]==1)
    for k in ("one_use_external_claim_sha256","independent_review_sha256","image_risk_acceptance_sha256"):
        need(type(gate[k])is str and re.fullmatch(r"[0-9a-f]{64}",gate[k]) is not None)
    need(gate["registry_pull_scope"]=="ONE_DIGEST_PINNED_PODMAN_PULL_TRANSPORT_NOT_BYTE_OR_RETRY_PROOF")
    need(gate["runner_image_version"]=="20261129.29.1" and re.fullmatch(r"[0-9a-f]{40}",gate["parent"]) is not None and os.environ.get("APPROVED_PARENT")==gate["parent"])
    need(os.environ.get("ImageOS")=="ubuntu24" and os.environ.get("ImageVersion")==gate["runner_image_version"])
    need(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux"
         and os.environ.get("GITHUB_REF")==BRANCH and os.environ.get("GITHUB_EVENT_NAME")=="push" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1")
    need(re.fullmatch(r"[0-9a-f]{40}",os.environ.get("GITHUB_SHA","")) is not None)
    need(os.environ.get("APPROVAL_EXPIRES_UNIX")==str(gate["expiry_unix"]) and os.environ.get("APPROVAL_UNIX")==str(gate["approval_unix"]))
    binding=establish_clock(gate["approval_unix"],gate["expiry_unix"],time.time(),time.monotonic())
    def guard(deadline,reserve):check_clock(binding,time.time(),time.monotonic(),deadline,reserve)
    STATE["phase"]="SOURCE_PINS"
    m=load(read(base/"SOURCE_MANIFEST.json",16384,SOURCE_SHA));need(m["schema"]=="dirfd-neutral-source-v1")
    files={}
    for r in m["files"]:
        p=r["path"];need(type(p)is str and re.fullmatch(r"(?:fixture/)?[A-Za-z0-9_.-]+",p) is not None and p not in files and ".." not in p)
        b=read(base/p,65536,r["sha256"]);need(len(b)==r["bytes"]);files[p]=b
    need(len(files)==10)
    # Verified import paths only, inert before gate. Whole review directory is not mounted.
    sys.path.insert(0,str(base))
    from podman_route_npm import Route
    from podman_operator_npm import run_one
    deadline=min(binding[3]+420,binding[3]+binding[1]-binding[2]-10)
    guard(deadline,400)
    wd=pathlib.Path(tempfile.mkdtemp(prefix="jbravo-cp312-"))
    STATE["phase"]="ENGINE_PREFLIGHT"
    route=Route(wd,deadline-360,STATE,files["seccomp-upstream-v0.57.4.json"])
    route.admission_guard=guard
    STATE["phase"]="ONE_IMAGE_PULL"
    STATE["image_pull"]={};STATE["image_identity"]="NOT_OBSERVED"
    guard(deadline-210,5);route.pull(deadline-210,STATE["image_pull"])
    route.verify_image(deadline-200);STATE["image_identity"]="EXACT_PIN_MATCH"
    source=wd/"source";empty=wd/"wheels";review=wd/"review"
    for p in (source,empty,review):p.mkdir(mode=0o755);p.chmod(0o755)
    selected=["dirfd_writer.py","neutral_fixture.py","neutral_entry.py"]
    for n in selected:
        p=review/n
        with p.open("xb") as f:f.write(files[n])
        p.chmod(0o444)
    need(not list(source.iterdir()) and not list(empty.iterdir()))
    STATE["phase"]="FUNCTIONAL_CONTAINER"
    import uuid
    need(deadline-time.monotonic()>=120)
    container_deadline=time.monotonic()+110
    guard(container_deadline,109)
    result=run_one(route,"jbravo-npm-neutral-"+uuid.uuid4().hex,str(source),str(empty),str(review),SOURCE_SHA,container_deadline,STATE,"FUNCTIONAL")
    need(result["scope_sha256"]==SOURCE_SHA)
    for n in selected:need(read(review/n,65536)==files[n])
    STATE["phase"]="TERMINAL";STATE["status"]="DIRFD_NEUTRAL_PASS"
if __name__=="__main__":
    try:entry()
    except Exception:
        print(json.dumps(STATE,separators=(",",":"),sort_keys=True));raise SystemExit(2)
    print(json.dumps(STATE,separators=(",",":"),sort_keys=True))
