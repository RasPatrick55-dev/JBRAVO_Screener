"""Pure/inert future transport and container command seam; no CLI or authority."""
import hashlib,json,os,pathlib,re,time
TOTAL=41488436
APP_TOTAL=39537277
IMAGE="docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
class Hold(Exception):pass
def need(v):
    if not v:raise Hold("PUBLIC_CI_HOLD_NO_RETRY")
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def staged_acquisition(review,rows,installer,root,deadline,approved_native_check,state):
    """Caller must qualify same one-use authority before invoking. No authority here.
    approved_native_check is separately reviewed exact ABI admission, NOT self-report.
    Current adapter absent; this seam never called by inert entrypoint."""
    rows=list(rows)+[installer]
    need(len(rows)==27 and len({r["filename"] for r in rows})==27)
    need(sum(r["wheel_bytes"] for r in rows)==TOTAL)
    # All metadata must be checked BEFORE first payload.
    state["phase"]="RELEASE_METADATA";state["metadata"]=[];state["metadata_attempted"]=0
    for r in rows:
        review.live(deadline)
        state["metadata_attempted"]+=1
        state["metadata"].append(review.release_check(r,deadline))
    need(all(o["status"]=="RELEASE_MATCHED_NO_REPORTED_ADVISORY" for o in state["metadata"]))
    state["phase"]="WHEEL_ACQUISITION_STATIC";state["static_wheels"]=[];state["wheel_attempted"]=0;decoded=entries=total=0
    for r in rows:
        review.live(deadline)
        state["wheel_attempted"]+=1
        o=review.acquire_one(r,root,deadline,review.MAX_ALL_DECODED-decoded,review.MAX_ALL_ENTRIES-entries)
        state["static_wheels"].append(o);decoded+=o["decoded_bytes"];entries+=o["entries"];total+=o["wheel_bytes"]
        need(total<=TOTAL and decoded<=review.MAX_ALL_DECODED and entries<=review.MAX_ALL_ENTRIES)
    need(total==TOTAL and len(state["static_wheels"])==27)
    # Independently pinned actual native/loader/ABI compatibility predicate remains
    # UNSET. Static ELF/RECORD alone never authorizes installation or executing pip.
    need(approved_native_check is not None)
    need(approved_native_check(state["static_wheels"]) is True)
    return state
def docker_create_argv(name,source,wheels,review_dir,scope_sha):
    """Pure exact argv shape; all dirs must already be independently verified,
    disjoint, no symlinks, private disposable runner roots. Never mount workspace."""
    need(re.fullmatch(r"jbravo-cp312-[a-f0-9]{32}",name) is not None)
    need(re.fullmatch(r"[a-f0-9]{64}",scope_sha) is not None)
    paths=[pathlib.PurePosixPath(x) for x in (source,wheels,review_dir)]
    need(all(x.is_absolute() and "," not in str(x) and ".." not in x.parts for x in paths))
    need(all(a!=b and a not in b.parents and b not in a.parents for i,a in enumerate(paths) for b in paths[i+1:]))
    a=["docker","create","--name",name,"--pull","never","--platform","linux/amd64",
       "--network","none","--user","65534:65534","--cap-drop","ALL",
       "--security-opt","no-new-privileges=true","--read-only","--pids-limit","64",
       "--memory","2g","--cpus","2","--ipc","private","--init",
       "--tmpfs","/tmp:rw,nosuid,nodev,exec,size=1g,mode=1777",
       "--workdir","/source",
       "--mount",f"type=bind,src={paths[0]},dst=/source,readonly",
       "--mount",f"type=bind,src={paths[1]},dst=/wheels,readonly",
       "--mount",f"type=bind,src={paths[2]},dst=/review,readonly",
       "--entrypoint","/usr/bin/env",IMAGE,
       "-i","HOME=/tmp","TMPDIR=/tmp","PATH=/usr/local/bin:/usr/bin:/bin",
       "PYTHONHASHSEED=0","PYTEST_DISABLE_PLUGIN_AUTOLOAD=1","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1",
       "/usr/local/bin/python","-I","-B","-S","/review/container_entry.py",scope_sha]
    return a
# Actual Docker inspect, image/layer custody, externally bounded teardown and
# authenticated current platform evidence are unresolved. This file contains no
# launcher, no side effects on import, no means to dispatch actual Docker.