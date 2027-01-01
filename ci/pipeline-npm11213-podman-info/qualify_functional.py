"""Inert prospective Podman info-only diagnostic. No image/container path."""
import hashlib,json,os,pathlib,re,stat,sys,tempfile,time
SOURCE_SHA="2fbd75da7185f75002d07363e5989ecb8f50c4c2ab22d57c910999edee21379d" # exact new manifest; no approved gate exists
BRANCH="refs/heads/codex/pipeline-npm11213-podman-info-once-20270101" # proposed only
REPO="RasPatrick55-dev/JBRAVO_Screener"
STATE={"status":"HOLD_NO_RETRY","scope":"podman-info-diagnostic-only","syscall_attempt_observation":"UNKNOWN","operational_authority":False}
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
    need(SOURCE_SHA is not None and BRANCH is not None)
    need(len(sys.argv)==2 and re.fullmatch(r"[0-9a-f]{64}",sys.argv[1]) is not None)
    base=pathlib.Path(__file__).resolve().parent
    gate=load(read(base/"APPROVED_SCOPE.json",16384,sys.argv[1]))
    need(type(gate)is dict and set(gate)=={"scope","source_sha256","one_use_external_claim_sha256","independent_review_sha256","runner_image_version","parent","run_attempt"})
    need(gate["scope"]=="PODMAN_INFO_ONLY_DIAGNOSTIC_NO_IMAGE_OR_CONTAINER" and gate["source_sha256"]==SOURCE_SHA and type(gate["run_attempt"])is int and gate["run_attempt"]==1)
    for k in ("one_use_external_claim_sha256","independent_review_sha256"):
        need(type(gate[k])is str and re.fullmatch(r"[0-9a-f]{64}",gate[k]) is not None)
    need(gate["runner_image_version"]=="20261129.29.1" and re.fullmatch(r"[0-9a-f]{40}",gate["parent"]) is not None and os.environ.get("APPROVED_PARENT")==gate["parent"])
    need(os.environ.get("ImageOS")=="ubuntu24" and os.environ.get("ImageVersion")==gate["runner_image_version"])
    need(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux"
         and os.environ.get("GITHUB_REF")==BRANCH and os.environ.get("GITHUB_EVENT_NAME")=="push" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1")
    need(re.fullmatch(r"[0-9a-f]{40}",os.environ.get("GITHUB_SHA","")) is not None)
    STATE["phase"]="SOURCE_PINS"
    m=load(read(base/"SOURCE_MANIFEST.json",16384,SOURCE_SHA));need(m["schema"]=="podman-info-diagnostic-source-v1")
    files={}
    for r in m["files"]:
        p=r["path"];need(type(p)is str and re.fullmatch(r"(?:fixture/)?[A-Za-z0-9_.-]+",p) is not None and p not in files and ".." not in p)
        b=read(base/p,65536,r["sha256"]);need(len(b)==r["bytes"]);files[p]=b
    need(set(files)=={"podman_route_npm.py","podman_start_diag_v007.py","sudo_verify_v010.py","seccomp_upstream_v015.py","seccomp-upstream-v0.57.4.json","SECCOMP-UPSTREAM-LICENSE.txt"})
    # Verified import paths only, inert before gate. Whole review directory is not mounted.
    sys.path.insert(0,str(base))
    from podman_route_npm import Route
    deadline=time.monotonic()+60
    wd=pathlib.Path(tempfile.mkdtemp(prefix="jbravo-cp312-"))
    STATE["phase"]="ENGINE_PREFLIGHT"
    Route(wd,deadline,STATE,files["seccomp-upstream-v0.57.4.json"])
    # Terminal by construction. Nothing follows the exact info preflight.
    STATE["phase"]="TERMINAL"
    STATE["status"]="PODMAN_INFO_DIAGNOSTIC_COMPLETE_NO_IMAGE_OR_CONTAINER"
if __name__=="__main__":
    try:entry()
    except Exception:
        print(json.dumps(STATE,separators=(",",":"),sort_keys=True));raise SystemExit(2)
    print(json.dumps(STATE,separators=(",",":"),sort_keys=True))
