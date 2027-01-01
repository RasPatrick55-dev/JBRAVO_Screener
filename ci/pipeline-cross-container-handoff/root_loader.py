"""Fixed privileged bootstrap source; no actual owner, bundle or observer binding."""
import base64,hashlib,json,os,re,sys,types,time
ACTUAL_GATE_SHA=None
ACTUAL_OWNER_SCOPE_SHA=None
ACTUAL_BUNDLE_SHA=None
ACTUAL_SOURCE_PINS=None
ACTUAL_PROFILE_SHA=None
NAMES=("handoff_contract","native_mount_policy","mount_controller","native_child","native_host_bound","root_preflight","root_command","seccomp_upstream_v015","root_route","oci_roles","cgroup_contract","pid_cgroup_policy","pidfd_observation","cgroup_parent","observer_protocol","observer_commands","external_observer_client","root_port","role_operator","child_loader","native_child_bound","root_entry")
CHILD=("child_loader","handoff_contract","native_mount_policy","native_child_bound")
def need(v):
    if not v:raise RuntimeError("HOLD_NO_RETRY")
def h(x):return type(x)is str and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def sha(x):return hashlib.sha256(x).hexdigest()
def enc(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")+b"\n"
def decode(raw):
    need(type(raw)is bytes and 0<len(raw)<=384*1024 and raw.endswith(b"\n"))
    def pairs(p):
        d={}
        for k,v in p:need(k not in d);d[k]=v
        return d
    def bad(v):raise ValueError("HOLD")
    x=json.loads(raw,object_pairs_hook=pairs,parse_constant=bad);need(raw==enc(x));return x
def leaf(row,name,expected):
    need(type(row)is dict and set(row)=={"name","sha256","bytes","b64"} and row["name"]==name and row["sha256"]==expected and h(expected))
    need(type(row["bytes"])is int and 0<row["bytes"]<=65536 and type(row["b64"])is str)
    x=base64.b64decode(row["b64"],validate=True)
    need(base64.b64encode(x).decode("ascii")==row["b64"] and len(x)==row["bytes"] and sha(x)==expected)
    return x
def inspect_bundle(raw,bundle_sha,gate_sha,pins,profile_sha):
    need(h(bundle_sha) and sha(raw)==bundle_sha and h(gate_sha) and type(pins)is dict and set(pins)==set(NAMES) and h(profile_sha))
    x=decode(raw);need(type(x)is dict and set(x)=={"schema","gate","modules","profile"} and x["schema"]=="CROSS_CONTAINER_ROOT_BUNDLE_R002")
    g=x["gate"];need(type(g)is dict and set(g)=={"schema","owner_event_sha256","scope_sha256","nonce","expiry_mono_ns","origin_mono_ns","outer_deadline_ns","observer_binding_sha256"})
    need(sha(enc(g))==gate_sha and g["schema"]=="FICTIONAL_CGROUPFS_HANDOFF_OWNER_GATE_R002" and all(h(g[k]) for k in ("owner_event_sha256","scope_sha256","nonce","observer_binding_sha256")))
    need(type(g["expiry_mono_ns"])is int and type(g["outer_deadline_ns"])is int and type(g["origin_mono_ns"])is int and g["origin_mono_ns"]>=0 and g["outer_deadline_ns"]==g["origin_mono_ns"]+600*10**9 and g["outer_deadline_ns"]<=g["expiry_mono_ns"]-30*10**9)
    need(type(x["modules"])is list and len(x["modules"])==len(NAMES))
    modules={n:leaf(r,n,pins[n]) for n,r in zip(NAMES,x["modules"])}
    profile=leaf(x["profile"],"seccomp-upstream-v0.57.4.json",profile_sha)
    need(sum(map(len,modules.values()))+len(profile)<=256*1024)
    return g,modules,profile

ROLE_PHASES=("ADMISSION","CREATE","INSPECT_PRESTART","INIT","OCI_SPEC","START","WAIT","INSPECT_TERMINAL","CLOSURE","CHILD_RECEIPT","TERMINAL")
CMD_KINDS=("CREATE","INSPECT","INIT","SPEC","START","WAIT","LOGS")
CMD_STAGES=("RECHECK","ADMISSION_RECHECK","COMMAND","RETURNED","ENTERED","JSON_PARSE","JSON_REFUSED","CARDINALITY")
CLIENT_STAGES=("ARGV_IDENTIFY","OBSERVER_REQUEST","OBSERVER_RESPONSE")
OBSERVER_PHASES=("AUTHORIZATION","ARGV_PROJECTION","NATIVE","RETURN_VALIDATION","RETURNED")
NATIVE_PHASES=('ADMISSION', 'ARGV', 'SPAWN', 'PIDFD', 'MIGRATE', 'GO', 'OUTPUT', 'WAIT', 'RETURNED')
STDERR_CATEGORIES=('CGROUP', 'MOUNT', 'PERMISSION', 'INVALID_OPTION', 'OCI_RUNTIME', 'SECCOMP', 'STORAGE', 'IMAGE', 'UNKNOWN_NONEMPTY')
def role_diag(v):
    if type(v)is not dict or v.get("role") not in ("WRITER","READER") or v.get("stage") not in ROLE_PHASES:return None
    def enum(x,values):return x if type(x)is str and x in values else None
    def boolean(x):return x if type(x)is bool else None
    def integer(x,low,high):return x if type(x)is int and low<=x<=high else None
    def cmd(x):
        if type(x)is not dict:return None
        detail=x.get("detail")
        if type(detail)is not dict:return None
        # Inspect's nested invocation is exact route command; preserve only finite fields.
        nested=detail.get("invocation")
        if type(nested)is dict:detail=nested
        c=detail.get("command");c=c if type(c)is dict else {}
        f=c.get("observer_failure");f=f if type(f)is dict else {}
        n=f.get("native");n=n if type(n)is dict else {}
        cats=n.get("stderr_categories")
        cats=cats if type(cats)is list and len(cats)<=9 and all(type(z)is str and z in STDERR_CATEGORIES for z in cats) and cats==sorted(set(cats)) else None
        return dict(kind=enum(x.get("kind"),CMD_KINDS),stage=enum(detail.get("stage"),CMD_STAGES),admission=enum(detail.get("admission"),("ATTEMPTED","PASS","REFUSED","UNCLASSIFIED")),client_stage=enum(c.get("client_stage"),CLIENT_STAGES),observer_kind=enum(f.get("kind"),CMD_KINDS+("OTHER",)),observer_phase=enum(f.get("phase"),OBSERVER_PHASES),native_phase=enum(n.get("phase"),NATIVE_PHASES),native_returncode=integer(n.get("returncode"),-255,255),native_stdout_bytes=integer(n.get("stdout_bytes"),0,131072),native_stderr_bytes=integer(n.get("stderr_bytes"),0,131072),stderr_categories=cats,returned_result=enum(c.get("result"),("RETURNED_ZERO","RETURNED_NONZERO","CLIENT_TIMEOUT","CLIENT_OS_ERROR","CLIENT_UNCLASSIFIED","DEADLINE_BEFORE_COMMAND")),returned_code=integer(c.get("returncode"),-255,255))
    return dict(role=v["role"],stage=v["stage"],created=boolean(v.get("created")),closure=enum(v.get("closure"),("UNKNOWN","EXITED_PID0_ONLY","INDEPENDENT_ROLE_CLOSURE_VERIFIED")),reconciliation=enum(v.get("reconciliation"),("OBSERVED_NOT_PASS","UNKNOWN","NOT_ADMITTED_CLOCK_HOLD")),command=cmd(v.get("last_command_at_hold")))
def checked_role_diag(v):
    if v is None:return True
    if type(v)is not dict or set(v)!={"role","stage","created","closure","reconciliation","command"} or v["role"] not in ("WRITER","READER") or v["stage"] not in ROLE_PHASES or v["created"] is not None and type(v["created"])is not bool:return False
    if v["closure"] not in (None,"UNKNOWN","EXITED_PID0_ONLY","INDEPENDENT_ROLE_CLOSURE_VERIFIED") or v["reconciliation"] not in (None,"OBSERVED_NOT_PASS","UNKNOWN","NOT_ADMITTED_CLOCK_HOLD"):return False
    c=v["command"]
    if c is None:return True
    if type(c)is not dict:return False
    vals=dict(kind=CMD_KINDS,stage=CMD_STAGES,admission=("ATTEMPTED","PASS","REFUSED","UNCLASSIFIED"),client_stage=CLIENT_STAGES,observer_kind=CMD_KINDS+("OTHER",),observer_phase=OBSERVER_PHASES,native_phase=NATIVE_PHASES,returned_result=("RETURNED_ZERO","RETURNED_NONZERO","CLIENT_TIMEOUT","CLIENT_OS_ERROR","CLIENT_UNCLASSIFIED","DEADLINE_BEFORE_COMMAND"))
    nums=dict(native_returncode=(-255,255),native_stdout_bytes=(0,131072),native_stderr_bytes=(0,131072),returned_code=(-255,255))
    if set(c)!=set(vals)|set(nums)|{"stderr_categories"}:return False
    if not all(c[k] is None or type(c[k])is str and c[k] in a for k,a in vals.items()):return False
    if not all(c[k] is None or type(c[k])is int and a[0]<=c[k]<=a[1] for k,a in nums.items()):return False
    x=c["stderr_categories"];return x is None or type(x)is list and len(x)<=9 and all(type(z)is str and z in STDERR_CATEGORIES for z in x) and x==sorted(set(x))


ROOT_CHECKS=('STAGE_WINDOW_FIRST', 'STAGE_GUARD', 'STAGE_WINDOW_SECOND', 'STAGE_ROW_VALIDATE', 'STAGE_ROW_PASS', 'MOUNT_INTENT', 'MOUNT_COMMAND', 'MOUNT_RECEIPT', 'HOST_NATIVE_SNAPSHOT', 'HOST_OBSERVER_COMPARE', 'HOST_BIND_VIEW', 'ROLE_PORT', 'ROLE_RUN', 'ROLE_BIND_VIEW', 'ALL_VIEWS_VERIFY', 'UMOUNT_INTENT', 'UMOUNT_COMMAND', 'UMOUNT_RECEIPT', 'ROOT_FINAL_RECHECK', 'ROOT_FINAL_OBSERVER')
LOGICAL_STAGES=("PREFLIGHT","CREATE_MOUNT","HOST_EMPTY","WRITER","HOST_AFTER_WRITE","READER","HOST_AFTER_READER","UNMOUNT","FINAL")
ROOT_GUARD_CHECKS=("LOCAL_BEFORE","OBSERVER","NAMESPACE","LOCAL_AFTER","PASS")
OBS_OPS=('BIND_ENGINE', 'BIND_ROOT_NAMESPACE', 'CGROUP_CONTROL_INTENT', 'CGROUP_MAPPING', 'CGROUP_PARENT_INTENT', 'CGROUP_PARENT_READY', 'CGROUP_PARENT_REMOVE_INTENT', 'CGROUP_POST', 'CGROUP_PRE', 'CLI', 'GUARD', 'HOST_VIEW', 'MOUNT_INTENT', 'MOUNT_RECEIPT', 'ROOT_POST', 'ROOT_PREFLIGHT', 'UMOUNT_INTENT', 'UMOUNT_RECEIPT', 'VERIFY_CHILD_SCOPE', 'VERIFY_ROOT_TOOLS')
OBS_CHECKS=('REQUEST_ADMISSION', 'OPERATION', 'MOUNT_RECEIPT_BIND', 'MOUNT_RECEIPT_SNAPSHOT', 'MOUNT_RECEIPT_RETURN', 'UMOUNT_RECEIPT_BIND', 'UMOUNT_RECEIPT_SNAPSHOT', 'UMOUNT_RECEIPT_RETURN')
OBS_GUARDS=("CLOCK","CONTROLLER_IDENTITY","NAMESPACE","PASS")
def root_diagnostic(state,observer_failure):
    def enum(x,values):return x if type(x)is str and x in values else None
    f=observer_failure if type(observer_failure)is dict else {}
    return dict(checkpoint=enum(state.get("checkpoint"),ROOT_CHECKS),logical_stage=enum(state.get("logical_stage"),LOGICAL_STAGES),guard_checkpoint=enum(state.get("guard_checkpoint"),ROOT_GUARD_CHECKS),observer_operation=enum(f.get("operation"),OBS_OPS),observer_checkpoint=enum(f.get("checkpoint"),OBS_CHECKS),observer_guard=enum(f.get("guard"),OBS_GUARDS))
def checked_root_diagnostic(x):
    if type(x)is not dict:return False
    sets=dict(checkpoint=ROOT_CHECKS,logical_stage=LOGICAL_STAGES,guard_checkpoint=ROOT_GUARD_CHECKS,observer_operation=OBS_OPS,observer_checkpoint=OBS_CHECKS,observer_guard=OBS_GUARDS)
    return set(x)==set(sets) and all(x[k] is None or type(x[k])is str and x[k] in v for k,v in sets.items())

def main(argv):
    need(ACTUAL_GATE_SHA is not None and ACTUAL_OWNER_SCOPE_SHA is not None and ACTUAL_BUNDLE_SHA is not None and ACTUAL_SOURCE_PINS is not None and ACTUAL_PROFILE_SHA is not None)
    need(type(argv)is list and len(argv)==5 and argv[:2]==[ACTUAL_BUNDLE_SHA,ACTUAL_GATE_SHA] and all(re.fullmatch(r"[1-9][0-9]*",v) for v in argv[2:]))
    need(os.getuid()==os.geteuid()==os.getgid()==os.getegid()==0 and sys.version_info[:2]==(3,12) and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode)
    need(set(os.environ)=={"PATH","LANG","LC_ALL","HOME"} and os.environ["PATH"]=="/usr/bin:/bin" and os.environ["HOME"]=="/nonexistent" and os.environ["LANG"]==os.environ["LC_ALL"]=="C")
    raw=sys.stdin.buffer.read(384*1024+1);need(len(raw)<=384*1024)
    g,modules,profile=inspect_bundle(raw,*argv[:2],ACTUAL_SOURCE_PINS,ACTUAL_PROFILE_SHA)
    now=time.monotonic_ns();need(g["scope_sha256"]==ACTUAL_OWNER_SCOPE_SHA and now+300*10**9<=g["outer_deadline_ns"]<=now+600*10**9)
    # Actual exact observer source must be independently reviewed and pinned;
    # not included in this inert candidate. No filesystem import or monkeypatch.
    for n in NAMES:
        need(n not in sys.modules);m=types.ModuleType(n);m.__file__="<root-pinned:"+n+">";sys.modules[n]=m
        exec(compile(modules[n],m.__file__,"exec"),m.__dict__)
    observer=sys.modules["external_observer_client"].connect(g,int(argv[2]),(int(argv[3]),int(argv[4])))
    state={}
    try:result=sys.modules["root_entry"].dispatch(g["scope_sha256"],g["nonce"],g["expiry_mono_ns"],g["outer_deadline_ns"],observer,profile,{n+".py":modules[n] for n in CHILD},state)
    except Exception:
        phases={"PREFLIGHT_ROOT","ENGINE_PREFLIGHT","ENGINE_ADMISSION","IMAGE_PULL","PREFLIGHT","CREATE_MOUNT","MOUNT","HOST_EMPTY","WRITER","HOST_AFTER_WRITE","READER","HOST_AFTER_READER","UNMOUNT","UMOUNT","FINAL","ROOT_RETURN_AWAIT_EXTERNAL_TERMINAL","REVIEW_STAGE_ADMISSION","REVIEW_STAGE","REVIEW_MKDIR","REVIEW_MKDIR_POST","REVIEW_CHMOD","REVIEW_CHMOD_POST","REVIEW_LEAF_CREATE","REVIEW_LEAF_CREATE_POST","REVIEW_LEAF_WRITE","REVIEW_LEAF_WRITE_POST","REVIEW_LEAF_CHMOD","REVIEW_LEAF_CHMOD_POST","REVIEW_LEAF_FSYNC","REVIEW_LEAF_FSYNC_POST","REVIEW_LEAF_READBACK","REVIEW_LEAF_READBACK_POST","CHILD_GATE_STAGE","CHILD_GATE_CREATE","CHILD_GATE_CREATE_POST","CHILD_GATE_WRITE","CHILD_GATE_WRITE_POST","CHILD_GATE_CHMOD","CHILD_GATE_CHMOD_POST","CHILD_GATE_FSYNC","CHILD_GATE_FSYNC_POST","CHILD_GATE_READBACK","CHILD_GATE_READBACK_POST","CHILD_GATE_INDEPENDENT_REVIEW","CHILD_GATE_REVIEW_POST","ENGINE_SCRATCH_MKDIR","ENGINE_SCRATCH_MKDIR_POST","ENGINE_ROOT_MKDIR","ENGINE_ROOT_MKDIR_POST","ENGINE_TOOL_PIN","ENGINE_TOOL_VERIFIED_POST","PROFILE_ROOT_MKDIR","PROFILE_ROOT_MKDIR_POST","PROFILE_FILE_CREATE","PROFILE_FILE_CREATE_POST","PROFILE_FILE_WRITE","PROFILE_FILE_WRITE_POST","PROFILE_FILE_CHMOD","PROFILE_FILE_CHMOD_POST","PROFILE_FILE_FSYNC","PROFILE_FILE_FSYNC_POST","PROFILE_READBACK","PROFILE_READBACK_POST","AUTH_CREATE","AUTH_CREATE_POST","AUTH_WRITE","AUTH_WRITE_POST","AUTH_CHMOD","AUTH_CHMOD_POST","AUTH_FSYNC","AUTH_FSYNC_POST","AUTH_READBACK","AUTH_READBACK_POST","ENGINE_PRIVATE_MKDIR","ENGINE_PRIVATE_MKDIR_POST","CGROUP_PARENT_CREATE","CGROUP_PARENT_CREATE_POST","HOST_PARENT_MKDIR","HOST_PARENT_MKDIR_POST","HOST_MOUNTPOINT_MKDIR","HOST_MOUNTPOINT_MKDIR_POST","CGROUP_PARENT_REMOVE","CGROUP_PARENT_REMOVE_POST","UMOUNT_POST"}
        stage=state.get("stage");summary={"status":"HOLD_NO_RETRY","stage":stage if type(stage)is str and stage in phases else "UNKNOWN","authority":False,"closure":"UNKNOWN"}
        for k in ("operation_started","image_pull_attempted","mount_created","cgroup_parent_ready","cgroup_parent_removed","writer_pass","reader_pass","unmount_verified"):
            v=state.get(k);summary[k]=v if v is None or type(v)is bool else None
        summary["role_diagnostic"]=role_diag(state.get("role_diagnostic"))
        summary["root_diagnostic"]=root_diagnostic(state,observer.last_observer_failure)
        sys.stdout.buffer.write(enc(summary));sys.stdout.buffer.flush();raise SystemExit(2)
    # Private outer controller sees this bounded canonical body only, never public raw.
    out=enc(dict(result=result,state=state));need(len(out)<=65536);sys.stdout.buffer.write(out);sys.stdout.buffer.flush()
if __name__=="__main__":
    try:main(sys.argv[1:])
    except Exception:
        sys.stdout.buffer.write(b'{"authority":false,"status":"HOLD_NO_RETRY"}\n');raise SystemExit(2)
