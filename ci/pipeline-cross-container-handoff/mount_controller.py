"""Inert root mount controller/ordered handoff seam. Actual external adapter absent."""
import hashlib,json,re
from handoff_contract import need,verify,h,ns
ACTUAL_SEAL=None
ACTUAL_ADAPTER=None
OWNER_GATE=None
ROOT_PREFIX="/run/jbravo-neutral-handoff-"
MOUNT_TOOL="/usr/bin/mount"
UMOUNT_TOOL="/usr/bin/umount"
OPTIONS="rw,nodev,nosuid,noexec,mode=0700,uid=65532,gid=65532,size=4m,nr_inodes=64"
STAGES=(("PREFLIGHT",35),("CREATE_MOUNT",20),("HOST_EMPTY",10),("WRITER",70),("HOST_AFTER_WRITE",10),("READER",70),("HOST_AFTER_READER",10),("UNMOUNT",20),("FINAL",10))
OUTER=300
NS=10**9
def canonical(x):return json.dumps(x,separators=(",",":"),sort_keys=True,ensure_ascii=True,allow_nan=False).encode("ascii")
def dig(x):return hashlib.sha256(canonical(x)).hexdigest()
def paths(nonce):
    need(type(nonce)is str and re.fullmatch(r"[a-f0-9]{64}",nonce))
    parent=ROOT_PREFIX+nonce
    return parent,parent+"/handoff"
def mount_args(nonce):
    return (MOUNT_TOOL,"-t","tmpfs","-o",OPTIONS,"tmpfs",paths(nonce)[1])
def umount_args(nonce):
    # Nonlazy, nonforce, single exact path.
    return (UMOUNT_TOOL,"--",paths(nonce)[1])
def stage_window(origin,now,j,expiry_mono):
    need(type(j)is int and 0<=j<len(STAGES))
    need(all(type(x)is int and x>=0 for x in (origin,now,expiry_mono)) and origin<=now)
    latest=origin+(15+sum(b for _,b in STAGES[:j+1]))*NS
    duration=STAGES[j][1]*NS
    need(now+duration<=latest and now+duration<=origin+OUTER*NS and now+duration+30*NS<=expiry_mono)
    return latest
def check_rows(rows,scope,nonce,origin,expiry_mono):
    """Pure exact ordered chronology and phase scope. Transport/authenticity external."""
    need(type(rows)is list and 0<len(rows)<=len(STAGES) and h(scope))
    paths(nonce)
    prev=origin
    for j,x in enumerate(rows):
        need(type(x)is dict and set(x)=={"phase","scope_sha256","nonce","start_ns","end_ns","status","evidence_sha256"})
        need(x["phase"]==STAGES[j][0] and x["scope_sha256"]==scope and x["nonce"]==nonce and h(x["evidence_sha256"]))
        start=x["start_ns"];end=x["end_ns"]
        latest=stage_window(origin,start,j,expiry_mono)
        need(type(end)is int and prev<=start<=end<=latest and end-start<=STAGES[j][1]*NS)
        if x["status"]=="HOLD":
            need(j==len(rows)-1);return "HOLD_NO_RETRY"
        need(x["status"]=="PASS");prev=end
    return "COMPLETE_REVIEW_ONLY" if len(rows)==len(STAGES) else "NEXT_REVIEW_ONLY"
def bind_view(raw,raw_sha,scope,role):
    """Adapter provides raw independently observed bytes; do not accept self-hash."""
    need(type(raw)is bytes and 0<len(raw)<=8192 and h(raw_sha) and hashlib.sha256(raw).hexdigest()==raw_sha)
    def pairs(p):
        d={}
        for k,v in p:need(k not in d);d[k]=v
        return d
    def bad(v):raise ValueError("HOLD")
    x=json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)
    need(raw==canonical(x)+b"\n" and type(x)is dict and set(x)=={"scope_sha256","status","authority","view"})
    need(x["scope_sha256"]==scope and x["status"]=="FICTIONAL_NATIVE_ROLE_PASS" and x["authority"] is False)
    v=x["view"];need(type(v)is dict and v.get("role")==role and "receipt_sha256" not in v)
    need(type(v.get("namespace"))is list and len(v["namespace"])==2)
    v["namespace"]=tuple(v["namespace"]);v["receipt_sha256"]=raw_sha
    return v
def validate_complete(rows,scope,nonce,origin,expiry_mono,views,closures,host_terminal):
    need(check_rows(rows,scope,nonce,origin,expiry_mono)=="COMPLETE_REVIEW_ONLY")
    need(type(views)is tuple and len(views)==5 and type(closures)is tuple and len(closures)==2)
    need(type(host_terminal)is dict and set(host_terminal)=={"mount_parent_identity_verified","mount_namespace","same_namespace_continuity","ordinary_umount_verified","underlying_identity_unchanged","owned_root_controller_reaped","no_unknown_children","terminal_sha256"})
    for k in ("mount_parent_identity_verified","same_namespace_continuity","ordinary_umount_verified","underlying_identity_unchanged","owned_root_controller_reaped","no_unknown_children"):need(host_terminal[k] is True)
    need(ns(host_terminal["mount_namespace"]) and host_terminal["mount_namespace"]==views[0]["namespace"] and h(host_terminal["terminal_sha256"]))
    for j,v in zip((2,4,6),(views[0],views[2],views[4])):need(rows[j]["evidence_sha256"]==v["receipt_sha256"])
    for j,v,c in ((3,views[1],closures[0]),(5,views[3],closures[1])):
        need(rows[j]["evidence_sha256"]==dig({"view_sha256":v["receipt_sha256"],"closure_sha256":c["terminal_sha256"]}))
    need(rows[8]["evidence_sha256"]==host_terminal["terminal_sha256"])
    return verify(views[0],views[1],closures[0],views[2],views[3],closures[1],views[4])
def dispatch(*a,**k):
    # No executable adapter, claim, owner gate, trusted root supervisor or mount source.
    need(ACTUAL_SEAL is not None and ACTUAL_ADAPTER is not None and OWNER_GATE is not None)
    raise RuntimeError("HOLD_ACTUAL_ADAPTER_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_NATIVE_HOST_CONTROLLER_UNBOUND")
