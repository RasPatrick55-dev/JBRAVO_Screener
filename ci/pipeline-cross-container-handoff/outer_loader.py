"""One exact root bootstrap for outer supervisor. Actual pins/owner unset."""
import base64,hashlib,json,os,re,sys,types
ACTUAL_GATE_SHA=None
ACTUAL_BUNDLE_SHA=None
ACTUAL_SOURCE_PINS=None
ACTUAL_CHILD_PINS=None
NAMES=("handoff_contract","native_mount_policy","mount_controller","native_child","native_host_bound","root_preflight","cgroup_contract","pid_cgroup_policy","pidfd_observation","cgroup_parent","observer_protocol","observer_cli","ready_transport","outer_observer_supervisor")
CHILDREN=("observer_loader","observer_bundle","controller_loader","controller_bundle")
def need(v):
    if not v:raise RuntimeError("HOLD_OUTER_NO_RETRY")
def sha(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")+b"\n"
def decode(raw,expected,gate_sha,pins,child_pins):
    need(type(raw)is bytes and 0<len(raw)<=2*1024*1024 and sha(raw)==expected and type(pins)is dict and set(pins)==set(NAMES) and type(child_pins)is dict and set(child_pins)==set(CHILDREN))
    def pairs(v):
        d={}
        for k,x in v:need(k not in d);d[k]=x
        return d
    def bad(v):raise ValueError("HOLD")
    x=json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)
    need(raw==canon(x) and type(x)is dict and set(x)=={"schema","gate","modules","children"} and x["schema"]=="OUTER_OBSERVER_BUNDLE_R001" and sha(canon(x["gate"]))==gate_sha)
    def leaves(rows,names,expected,caps):
        need(type(rows)is list and len(rows)==len(names));out={}
        for row,name,cap in zip(rows,names,caps):
            need(type(row)is dict and set(row)=={"name","sha256","bytes","b64"} and row["name"]==name and row["sha256"]==expected[name] and type(row["bytes"])is int and 0<row["bytes"]<=cap and type(row["b64"])is str)
            v=base64.b64decode(row["b64"],validate=True);need(base64.b64encode(v).decode("ascii")==row["b64"] and len(v)==row["bytes"] and sha(v)==expected[name]);out[name]=v
        return out
    return x["gate"],leaves(x["modules"],NAMES,pins,[65536]*len(NAMES)),leaves(x["children"],CHILDREN,child_pins,[16384,384*1024,16384,384*1024])
DIAG_PHASE="LOADER_ADMISSION"

def main(argv):
    global DIAG_PHASE
    need(ACTUAL_GATE_SHA is not None and ACTUAL_BUNDLE_SHA is not None and ACTUAL_SOURCE_PINS is not None and ACTUAL_CHILD_PINS is not None and type(argv)is list and len(argv)==4 and argv[:2]==[ACTUAL_BUNDLE_SHA,ACTUAL_GATE_SHA] and all(re.fullmatch(r"[1-9][0-9]*",v) for v in argv[2:]))
    need(os.getuid()==os.geteuid()==os.getgid()==os.getegid()==0 and sys.version_info[:2]==(3,12) and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode)
    need(set(os.environ)=={"PATH","LANG","LC_ALL","HOME"} and os.environ["PATH"]=="/usr/bin:/bin" and os.environ["HOME"]=="/nonexistent" and os.environ["LANG"]==os.environ["LC_ALL"]=="C")
    DIAG_PHASE="LOADER_FRAME"
    head=sys.stdin.buffer.read(8);need(len(head)==8);n=int.from_bytes(head,"big");need(0<n<=2*1024*1024)
    raw=sys.stdin.buffer.read(n);need(len(raw)==n and sys.stdin.buffer.read(1)==b"");g,mods,ch=decode(raw,*argv[:2],ACTUAL_SOURCE_PINS,ACTUAL_CHILD_PINS)
    DIAG_PHASE="LOADER_IMPORT"
    for n in NAMES:
        need(n not in sys.modules);m=types.ModuleType(n);m.__file__="<outer-pinned:"+n+">";sys.modules[n]=m;exec(compile(mods[n],m.__file__,"exec"),m.__dict__)
    DIAG_PHASE="READY_PRE_GUARD"
    outer=sys.modules["outer_observer_supervisor"];outer.ready_guard(g)
    DIAG_PHASE="READY_GO_RECEIVE"
    sys.modules["ready_transport"].root_ready(g,argv[1],argv[0],int(argv[2]),int(argv[3]),g["origin_mono_ns"]+30*10**9)
    DIAG_PHASE="READY_POST_GO_GUARD"
    outer.ready_guard(g)
    DIAG_PHASE="DISPATCH"
    result=outer.dispatch(g,ch["observer_loader"].decode("ascii"),ch["observer_bundle"],ch["controller_loader"].decode("ascii"),ch["controller_bundle"])
    sys.stdout.buffer.write(canon(result));sys.stdout.buffer.flush()
if __name__=="__main__":
    try:main(sys.argv[1:])
    except Exception:
        d=None
        if DIAG_PHASE=="DISPATCH":
            m=sys.modules.get("outer_observer_supervisor")
            if m is not None:d=dict(m.DIAG)
        sys.stdout.buffer.write(canon(dict(authority=False,status="HOLD_OUTER_NO_RETRY",loader_phase=DIAG_PHASE,outer=d)));sys.stdout.buffer.flush();raise SystemExit(2)
