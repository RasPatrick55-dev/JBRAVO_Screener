"""One conditional public fictional handoff qualification. Inert until exact gate."""
import ast,hashlib,json,os,pathlib,re,selectors,stat,subprocess,sys,time,types
SOURCE_MANIFEST_SHA="f037eb0b15013b9c3f092eb71f9d6d4a66af1b501a19e2abb27d138f8c412097"
PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a"
REPO="RasPatrick55-dev/JBRAVO_Screener"
BRANCH="refs/heads/codex/pipeline-cross-container-handoff-r006-once-20270101"
IMAGE="sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
NS=10**9
class Hold(ValueError):pass
def need(v):
    if not v:raise Hold("HOLD_NO_RETRY")
def sha(x):return hashlib.sha256(x).hexdigest()
def h(x):return type(x)is str and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")+b"\n"
def decode(raw):
    def pairs(v):
        d={}
        for k,x in v:need(k not in d);d[k]=x
        return d
    def bad(v):raise Hold("HOLD")
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)
def key(s):return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def read(path,cap,want=None):
    need(os.path.realpath(path)==str(path));a=os.lstat(path);need(stat.S_ISREG(a.st_mode) and a.st_nlink==1 and 0<a.st_size<=cap)
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        b=os.fstat(fd);need(key(a)==key(b));out=bytearray()
        while True:
            x=os.read(fd,min(4096,cap-len(out)+1))
            if not x:break
            out.extend(x);need(len(out)<=cap)
        raw=bytes(out);need(len(raw)==a.st_size and key(a)==key(os.fstat(fd))==key(os.lstat(path)))
        if want is not None:need(sha(raw)==want)
        return raw
    finally:os.close(fd)
def load(name,raw):
    need(name not in sys.modules);m=types.ModuleType(name);m.__file__="<pinned:"+name+">";sys.modules[name]=m;exec(compile(raw,m.__file__,"exec"),m.__dict__);return m
def source(base):
    raw=read(base/"SOURCE_MANIFEST.json",32768,SOURCE_MANIFEST_SHA);m=decode(raw)
    need(raw==canon(m) and type(m)is dict and set(m)=={"schema","files"} and m["schema"]=="FICTIONAL_HANDOFF_CI_SOURCE_R001")
    out={}
    for x in m["files"]:
        need(type(x)is dict and set(x)=={"path","bytes","sha256"} and type(x["path"])is str and re.fullmatch(r"[A-Za-z0-9_.-]+",x["path"]) and x["path"] not in out and h(x["sha256"]) and type(x["bytes"])is int and 0<x["bytes"]<=65536)
        b=read(base/x["path"],65536,x["sha256"]);need(len(b)==x["bytes"]);out[x["path"]]=b
    need(len(out)==len(m["files"]));return out
def gate(raw,gate_sha):
    need(sha(raw)==gate_sha);g=decode(raw)
    keys={"schema","scope","source_manifest_sha256","owner_event_sha256","one_use_external_claim_sha256","independent_review_sha256","trust_sha256","image_risk_acceptance_sha256","nonce","parent","branch","runner_image_version","image_digest","registry_pull_scope","ready_scope","cgroup_scope","mount_scope","approval_unix","expiry_unix","run_attempt"}
    need(type(g)is dict and set(g)==keys and raw==canon(g))
    need(g["schema"]=="FICTIONAL_CROSS_CONTAINER_HANDOFF_OWNER_GATE_R002" and g["scope"]=="FICTIONAL_HANDOFF_ONLY_NO_OPERATIONAL_AUTHORITY" and g["source_manifest_sha256"]==SOURCE_MANIFEST_SHA and g["parent"]==PARENT and g["branch"]==BRANCH and g["runner_image_version"]=="20261129.29.1" and g["image_digest"]==IMAGE)
    need(g["registry_pull_scope"]=="ONE_FIXED_PUBLIC_PYTHON_PULL_NATIVE_TRANSPORT_LIMITS_UNPROVED" and g["ready_scope"]=="ONE_PRIVATE_LOCAL_READY_NAMESPACE_FDS_PIDFD_GO" and g["cgroup_scope"]=="DISPOSABLE_VM_STOCK_CRUN_NATIVE_ROOT_ATTEMPTS_ALREADY_ENABLED_ROLE_RECOGNIZED_SET_NO_DIRECT_ROOT_WRITE_NO_CONMON_OUTER_ONLY" and g["mount_scope"]=="ONE_PRIVATE_TMPFS_ONE_SETNS_TWO_FIXED_ROLES_ORDINARY_CLEANUP_ONLY")
    need(all(h(g[k]) for k in ("owner_event_sha256","one_use_external_claim_sha256","independent_review_sha256","trust_sha256","image_risk_acceptance_sha256","nonce")))
    need(type(g["approval_unix"])is int and type(g["expiry_unix"])is int and g["expiry_unix"]-g["approval_unix"]==1200 and type(g["run_attempt"])is int and g["run_attempt"]==1)
    need(os.environ.get("APPROVAL_UNIX")==str(g["approval_unix"]) and os.environ.get("APPROVAL_EXPIRES_UNIX")==str(g["expiry_unix"]));return g
def pump(child,raw,end):
    frame=len(raw).to_bytes(8,"big")+raw;need(0<len(raw)<=2*1024*1024)
    fd=child.stdin.fileno();os.set_blocking(fd,False);sel=selectors.DefaultSelector();sel.register(fd,selectors.EVENT_WRITE)
    try:
        off=0
        while off<len(frame):
            left=(end-time.monotonic_ns())/1e9;need(left>0)
            for _,_ in sel.select(min(0.1,left)):
                try:n=os.write(fd,frame[off:off+4096])
                except BlockingIOError:continue
                need(n>0);off+=n
    finally:sel.close();child.stdin.close()
def collect(child,end,cap=65536):
    out=bytearray();err=bytearray();sel=selectors.DefaultSelector()
    try:
        for stream,buf in ((child.stdout,out),(child.stderr,err)):
            os.set_blocking(stream.fileno(),False);sel.register(stream,selectors.EVENT_READ,buf)
        while sel.get_map():
            left=(end-time.monotonic_ns())/1e9;need(left>0)
            for k,_ in sel.select(min(0.1,left)):
                try:b=os.read(k.fileobj.fileno(),min(4096,cap-len(k.data)+1))
                except BlockingIOError:continue
                if not b:sel.unregister(k.fileobj)
                else:k.data.extend(b);need(len(k.data)<=cap)
        left=(end-time.monotonic_ns())/1e9;need(left>0);rc=child.wait(timeout=left)
        return bytes(out),dict(exit=rc,stdout_eof=True,stderr_eof=True,stderr_bytes=len(err))
    finally:sel.close()
def pidfd_exited(fd):
    import select
    q=select.poll();q.register(fd,select.POLLIN);r=q.poll(0);return len(r)==1 and r[0][0]==fd and bool(r[0][1]&select.POLLIN) and not r[0][1]&(select.POLLERR|select.POLLNVAL)
def final_clock(origin,wall,expiry,em,end,now_mono,now_wall):
    need(all(type(v)is int for v in (origin,wall,expiry,em,end,now_mono,now_wall)))
    need(origin<=now_mono<=end and now_wall>=wall and now_wall+30*NS<=expiry and now_mono+30*NS<=em)
    need(abs((now_wall-wall)-(now_mono-origin))<=2*NS)

DIAG_LOADER_PHASES=('LOADER_ADMISSION', 'LOADER_FRAME', 'LOADER_IMPORT', 'READY_PRE_GUARD', 'READY_GO_RECEIVE', 'READY_POST_GO_GUARD', 'DISPATCH')
DIAG_OUTER_PHASES=('CONTROLLER_GATE_PIPE', 'CONTROLLER_GO', 'CONTROLLER_LAUNCH', 'CONTROLLER_MIGRATE', 'CONTROLLER_MIGRATION_READBACK', 'CONTROLLER_PIDFD', 'CONTROLLER_TERMINAL', 'DISPATCH_ADMISSION', 'DISPATCH_POST_GO_GUARD', 'FINAL_BODY_PREVALIDATE', 'FINAL_PROOF', 'OBSERVER_CONTROLLER_BIND', 'OBSERVER_CONTROLLER_BOUND', 'OBSERVER_LAUNCH', 'OBSERVER_PIDFD', 'OBSERVER_READY', 'OBSERVER_RESULT', 'OBSERVER_SOURCE_FRAME', 'OBSERVER_TERMINAL', 'OBSERVER_VERIFY_TERMINAL', 'OUTER_CGROUP_ABSENCE', 'OUTER_CGROUP_ANCESTOR_READ', 'OUTER_CGROUP_ANCESTOR_RECHECK', 'OUTER_CGROUP_CREATE', 'OUTER_CGROUP_EMPTY_READBACK', 'OUTER_CGROUP_FINAL_READBACK', 'OUTER_CGROUP_MKDIR', 'OUTER_CGROUP_OPEN', 'OUTER_CGROUP_REMOVE', 'OUTER_CGROUP_ROOT_ID', 'OUTER_CGROUP_ROOT_OPEN', 'OUTER_MOUNTINFO', 'PRIVATE_SOCKETPAIR', 'ROOT_BASELINE_ID', 'ROOT_BASELINE_FIRST', 'ROOT_BASELINE_RECOGNIZED', 'ROOT_BASELINE_SECOND', 'ROOT_BASELINE_MOUNT')
DIAG_BOOL_FIELDS=('outer_mkdir_returned', 'observer_launch_returned', 'controller_launch_returned', 'controller_go_returned', 'outer_remove_returned')
DIAG_CONTROLLER_PHASES=('AUTH_CHMOD', 'AUTH_CHMOD_POST', 'AUTH_CREATE', 'AUTH_CREATE_POST', 'AUTH_FSYNC', 'AUTH_FSYNC_POST', 'AUTH_READBACK', 'AUTH_READBACK_POST', 'AUTH_WRITE', 'AUTH_WRITE_POST', 'CGROUP_PARENT_CREATE', 'CGROUP_PARENT_CREATE_POST', 'CGROUP_PARENT_REMOVE', 'CGROUP_PARENT_REMOVE_POST', 'CHILD_GATE_CHMOD', 'CHILD_GATE_CHMOD_POST', 'CHILD_GATE_CREATE', 'CHILD_GATE_CREATE_POST', 'CHILD_GATE_FSYNC', 'CHILD_GATE_FSYNC_POST', 'CHILD_GATE_INDEPENDENT_REVIEW', 'CHILD_GATE_READBACK', 'CHILD_GATE_READBACK_POST', 'CHILD_GATE_REVIEW_POST', 'CHILD_GATE_STAGE', 'CHILD_GATE_WRITE', 'CHILD_GATE_WRITE_POST', 'CREATE_MOUNT', 'ENGINE_ADMISSION', 'ENGINE_PREFLIGHT', 'ENGINE_PRIVATE_MKDIR', 'ENGINE_PRIVATE_MKDIR_POST', 'ENGINE_ROOT_MKDIR', 'ENGINE_ROOT_MKDIR_POST', 'ENGINE_SCRATCH_MKDIR', 'ENGINE_SCRATCH_MKDIR_POST', 'ENGINE_TOOL_PIN', 'ENGINE_TOOL_VERIFIED_POST', 'FINAL', 'HOST_AFTER_READER', 'HOST_AFTER_WRITE', 'HOST_EMPTY', 'HOST_MOUNTPOINT_MKDIR', 'HOST_MOUNTPOINT_MKDIR_POST', 'HOST_PARENT_MKDIR', 'HOST_PARENT_MKDIR_POST', 'IMAGE_PULL', 'MOUNT', 'PREFLIGHT', 'PREFLIGHT_ROOT', 'PROFILE_FILE_CHMOD', 'PROFILE_FILE_CHMOD_POST', 'PROFILE_FILE_CREATE', 'PROFILE_FILE_CREATE_POST', 'PROFILE_FILE_FSYNC', 'PROFILE_FILE_FSYNC_POST', 'PROFILE_FILE_WRITE', 'PROFILE_FILE_WRITE_POST', 'PROFILE_READBACK', 'PROFILE_READBACK_POST', 'PROFILE_ROOT_MKDIR', 'PROFILE_ROOT_MKDIR_POST', 'READER', 'REVIEW_CHMOD', 'REVIEW_CHMOD_POST', 'REVIEW_LEAF_CHMOD', 'REVIEW_LEAF_CHMOD_POST', 'REVIEW_LEAF_CREATE', 'REVIEW_LEAF_CREATE_POST', 'REVIEW_LEAF_FSYNC', 'REVIEW_LEAF_FSYNC_POST', 'REVIEW_LEAF_READBACK', 'REVIEW_LEAF_READBACK_POST', 'REVIEW_LEAF_WRITE', 'REVIEW_LEAF_WRITE_POST', 'REVIEW_MKDIR', 'REVIEW_MKDIR_POST', 'REVIEW_STAGE', 'REVIEW_STAGE_ADMISSION', 'ROOT_RETURN_AWAIT_EXTERNAL_TERMINAL', 'UMOUNT', 'UMOUNT_POST', 'UNKNOWN', 'UNMOUNT', 'WRITER')
DIAG_CONTROLLER_FIELDS=('operation_started', 'image_pull_attempted', 'mount_created', 'cgroup_parent_ready', 'cgroup_parent_removed', 'writer_pass', 'reader_pass', 'unmount_verified')

ROLE_PHASES=("ADMISSION","CREATE","INSPECT_PRESTART","INIT","OCI_SPEC","START","WAIT","INSPECT_TERMINAL","CLOSURE","CHILD_RECEIPT","TERMINAL")
CMD_KINDS=("CREATE","INSPECT","INIT","SPEC","START","WAIT","LOGS")
CMD_STAGES=("RECHECK","ADMISSION_RECHECK","COMMAND","RETURNED","ENTERED","JSON_PARSE","JSON_REFUSED","CARDINALITY")
CLIENT_STAGES=("ARGV_IDENTIFY","OBSERVER_REQUEST","OBSERVER_RESPONSE")
OBSERVER_PHASES=("AUTHORIZATION","ARGV_PROJECTION","NATIVE","RETURN_VALIDATION","RETURNED")
NATIVE_PHASES=('ADMISSION', 'ARGV', 'SPAWN', 'PIDFD', 'MIGRATE', 'GO', 'OUTPUT', 'WAIT', 'RETURNED')
STDERR_CATEGORIES=('CGROUP', 'MOUNT', 'PERMISSION', 'INVALID_OPTION', 'OCI_RUNTIME', 'SECCOMP', 'STORAGE', 'IMAGE', 'UNKNOWN_NONEMPTY')
PORT_CHECKPOINTS=('ROLE_GUARD_LOCAL', 'ROLE_GUARD_OBSERVER', 'ROLE_GUARD_NAMESPACE', 'ROLE_GUARD_RECHECK', 'ROLE_GUARD_FINAL', 'ROLE_GUARD_PASS', 'START_ADMISSION', 'START_NAMESPACE', 'START_CGROUP_OPEN', 'START_NATIVE_MAPPING', 'START_PARENT_IDENTITY', 'START_OBSERVER_PRE', 'START_OBSERVER_COMPARE', 'START_RESERVE', 'START_NATIVE_COMMAND', 'PARENT_NAMESPACE', 'PARENT_ROOT_ID', 'PARENT_FD_ID', 'PARENT_NAME_ID', 'PARENT_ROOT_CONTROLLERS', 'PARENT_ROOT_SUBTREE', 'PARENT_ROLE_SUBTREE', 'PARENT_PASS', 'START_CHILD_PARENT_ID', 'START_PRE_BASE', 'PARENT_ROLE_TYPE', 'ROLE_GUARD_PARENT')

PARENT_OBS_KEYS=("root_controllers","root_subtree","role_subtree")
PARENT_CONTROLLER_NAMES=("cpu","memory","pids","io","cpuset","hugetlb")
def parent_observation(v):
    if v is None:return None
    if type(v)is not dict or not set(v)<=set(PARENT_OBS_KEYS):return None
    for x in v.values():
        if type(x)is not dict or set(x)!={"expected","observed","equal"} or type(x["equal"])is not bool:return None
        for z in (x["expected"],x["observed"]):
            if z is None:continue
            if type(z)is not dict or set(z)!={"known","unknown_count"} or type(z["known"])is not list or len(z["known"])>6 or any(type(k)is not str or k not in PARENT_CONTROLLER_NAMES for k in z["known"]) or z["known"]!=sorted(set(z["known"])) or type(z["unknown_count"])is not int or not 0<=z["unknown_count"]<=1024:return None
    return v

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
    return dict(role=v["role"],stage=v["stage"],created=boolean(v.get("created")),closure=enum(v.get("closure"),("UNKNOWN","EXITED_PID0_ONLY","INDEPENDENT_ROLE_CLOSURE_VERIFIED")),reconciliation=enum(v.get("reconciliation"),("OBSERVED_NOT_PASS","UNKNOWN","NOT_ADMITTED_CLOCK_HOLD")),command=cmd(v.get("last_command_at_hold")),port_checkpoint=enum(v.get("port_checkpoint"),PORT_CHECKPOINTS),parent_observation=parent_observation(v.get("parent_observation")))
def checked_role_diag(v):
    if v is None:return True
    if type(v)is not dict or set(v)!={"role","stage","created","closure","reconciliation","command","port_checkpoint","parent_observation"} or v["role"] not in ("WRITER","READER") or v["stage"] not in ROLE_PHASES or v["created"] is not None and type(v["created"])is not bool:return False
    if v["closure"] not in (None,"UNKNOWN","EXITED_PID0_ONLY","INDEPENDENT_ROLE_CLOSURE_VERIFIED") or v["reconciliation"] not in (None,"OBSERVED_NOT_PASS","UNKNOWN","NOT_ADMITTED_CLOCK_HOLD"):return False
    if v["port_checkpoint"] is not None and (type(v["port_checkpoint"])is not str or v["port_checkpoint"] not in PORT_CHECKPOINTS):return False
    if v["parent_observation"] is not None and parent_observation(v["parent_observation"]) is None:return False
    c=v["command"]
    if c is None:return True
    if type(c)is not dict:return False
    vals=dict(kind=CMD_KINDS,stage=CMD_STAGES,admission=("ATTEMPTED","PASS","REFUSED","UNCLASSIFIED"),client_stage=CLIENT_STAGES,observer_kind=CMD_KINDS+("OTHER",),observer_phase=OBSERVER_PHASES,native_phase=NATIVE_PHASES,returned_result=("RETURNED_ZERO","RETURNED_NONZERO","CLIENT_TIMEOUT","CLIENT_OS_ERROR","CLIENT_UNCLASSIFIED","DEADLINE_BEFORE_COMMAND"))
    nums=dict(native_returncode=(-255,255),native_stdout_bytes=(0,131072),native_stderr_bytes=(0,131072),returned_code=(-255,255))
    if set(c)!=set(vals)|set(nums)|{"stderr_categories"}:return False
    if not all(c[k] is None or type(c[k])is str and c[k] in a for k,a in vals.items()):return False
    if not all(c[k] is None or type(c[k])is int and a[0]<=c[k]<=a[1] for k,a in nums.items()):return False
    x=c["stderr_categories"];return x is None or type(x)is list and len(x)<=9 and all(type(z)is str and z in STDERR_CATEGORIES for z in x) and x==sorted(set(x))


ROOT_CHECKS=('STAGE_WINDOW_FIRST', 'STAGE_GUARD', 'STAGE_WINDOW_SECOND', 'STAGE_ROW_VALIDATE', 'STAGE_ROW_PASS', 'MOUNT_INTENT', 'MOUNT_COMMAND', 'MOUNT_RECEIPT', 'HOST_NATIVE_SNAPSHOT', 'HOST_OBSERVER_COMPARE', 'HOST_BIND_VIEW', 'ROLE_PORT', 'ROLE_RUN', 'ROLE_BIND_VIEW', 'ALL_VIEWS_VERIFY', 'UMOUNT_INTENT', 'UMOUNT_COMMAND', 'UMOUNT_RECEIPT', 'ROOT_FINAL_RECHECK', 'ROOT_FINAL_OBSERVER', 'ROOT_CONTROLLER_BASELINE', 'ROLE_PARENT_POST', 'ROOT_BASELINE_ID', 'ROOT_BASELINE_FIRST', 'ROOT_BASELINE_RECOGNIZED', 'ROOT_BASELINE_SECOND', 'ROOT_BASELINE_MOUNT')
LOGICAL_STAGES=("PREFLIGHT","CREATE_MOUNT","HOST_EMPTY","WRITER","HOST_AFTER_WRITE","READER","HOST_AFTER_READER","UNMOUNT","FINAL")
ROOT_GUARD_CHECKS=("LOCAL_BEFORE","OBSERVER","NAMESPACE","LOCAL_AFTER","PASS")
OBS_OPS=('BIND_ENGINE', 'BIND_ROOT_NAMESPACE', 'CGROUP_CONTROL_INTENT', 'CGROUP_MAPPING', 'CGROUP_PARENT_INTENT', 'CGROUP_PARENT_READY', 'CGROUP_PARENT_REMOVE_INTENT', 'CGROUP_POST', 'CGROUP_PRE', 'CLI', 'GUARD', 'HOST_VIEW', 'MOUNT_INTENT', 'MOUNT_RECEIPT', 'ROOT_POST', 'ROOT_PREFLIGHT', 'UMOUNT_INTENT', 'UMOUNT_RECEIPT', 'VERIFY_CHILD_SCOPE', 'VERIFY_ROOT_TOOLS')
OBS_CHECKS=('REQUEST_ADMISSION', 'OPERATION', 'MOUNT_RECEIPT_BIND', 'MOUNT_RECEIPT_SNAPSHOT', 'MOUNT_RECEIPT_RETURN', 'UMOUNT_RECEIPT_BIND', 'UMOUNT_RECEIPT_SNAPSHOT', 'UMOUNT_RECEIPT_RETURN', 'CGROUP_PRE_BIND', 'CGROUP_PRE_TOOL', 'CGROUP_PRE_CONMON_FILE', 'CGROUP_PRE_CHILD_IDENTITY', 'CGROUP_PRE_INIT_PIDFD', 'CGROUP_PRE_INIT_COMPARE', 'CGROUP_PRE_CONMON_PIDFD', 'CGROUP_PRE_CONMON_MEMBERSHIP', 'CGROUP_PRE_RETURN', 'INIT_PID_START', 'INIT_PIDFD_OPEN', 'INIT_PIDFD_IDENTITY', 'INIT_PID_RECHECK', 'INIT_PIDFD_RECHECK', 'INIT_CRUN_STOCK_METADATA', 'INIT_CRUN_EXE_LINK', 'INIT_CRUN_EXE_OPEN', 'INIT_CRUN_EXE_METADATA', 'INIT_CRUN_EXE_SEALS', 'INIT_CRUN_EXE_KIND', 'INIT_CRUN_EXE_HASH', 'INIT_CRUN_EXE_STABLE', 'CONMON_PID_START', 'CONMON_PIDFD_OPEN', 'CONMON_PIDFD_IDENTITY', 'CONMON_PID_RECHECK', 'CONMON_PIDFD_RECHECK', 'ROOT_CONTROLLER_BASELINE', 'ROLE_PARENT_BEFORE_CLI', 'ROLE_PARENT_AFTER_CLI', 'ROOT_BEFORE_CLI', 'ROOT_AFTER_CLI', 'ROLE_LEAVES_BEFORE_CLI', 'ROLE_LEAVES_AFTER_CLI')
OBS_GUARDS=("CLOCK","CONTROLLER_IDENTITY","NAMESPACE","PASS")
def root_diagnostic(state,observer_failure):
    def enum(x,values):return x if type(x)is str and x in values else None
    f=observer_failure if type(observer_failure)is dict else {}
    return dict(checkpoint=enum(state.get("checkpoint"),ROOT_CHECKS),logical_stage=enum(state.get("logical_stage"),LOGICAL_STAGES),guard_checkpoint=enum(state.get("guard_checkpoint"),ROOT_GUARD_CHECKS),observer_operation=enum(f.get("operation"),OBS_OPS),observer_checkpoint=enum(f.get("checkpoint"),OBS_CHECKS),observer_guard=enum(f.get("guard"),OBS_GUARDS))
def checked_root_diagnostic(x):
    if type(x)is not dict:return False
    sets=dict(checkpoint=ROOT_CHECKS,logical_stage=LOGICAL_STAGES,guard_checkpoint=ROOT_GUARD_CHECKS,observer_operation=OBS_OPS,observer_checkpoint=OBS_CHECKS,observer_guard=OBS_GUARDS)
    return set(x)==set(sets) and all(x[k] is None or type(x[k])is str and x[k] in v for k,v in sets.items())

def hold_diagnostic(raw,closed,root_closure):
    try:
        need(type(raw)is bytes and 0<len(raw)<=4096 and type(closed)is dict and type(closed.get("exit"))is int and closed["exit"]==2 and closed.get("stdout_eof") is True and closed.get("stderr_eof") is True and root_closure=="PIDFD_EXIT_AND_SUDO_EOF_WAIT")
        x=decode(raw);need(raw==canon(x) and type(x)is dict and set(x)=={"authority","status","loader_phase","outer"} and x["authority"] is False and x["status"]=="HOLD_OUTER_NO_RETRY" and type(x["loader_phase"])is str and x["loader_phase"] in DIAG_LOADER_PHASES)
        y=x["outer"]
        if x["loader_phase"]!="DISPATCH":need(y is None)
        else:
            need(type(y)is dict and set(y)==set(DIAG_BOOL_FIELDS)|{"phase","controller_exit","controller_hold","observer_exit"} and type(y["phase"])is str and y["phase"] in DIAG_OUTER_PHASES)
            need(all(y[k] is None or y[k] is True for k in DIAG_BOOL_FIELDS))
            need(all(y[k] is None or type(y[k])is int and -255<=y[k]<=255 for k in ("controller_exit","observer_exit")))
            z=y["controller_hold"]
            if z is not None:
                need(y["controller_exit"]==2 and type(z)is dict and set(z)==set(DIAG_CONTROLLER_FIELDS)|{"stage","role_diagnostic","root_diagnostic"} and type(z["stage"])is str and z["stage"] in DIAG_CONTROLLER_PHASES and all(z[k] is None or type(z[k])is bool for k in DIAG_CONTROLLER_FIELDS))
            if z is not None:need(checked_role_diag(z["role_diagnostic"]) and checked_root_diagnostic(z["root_diagnostic"]))
        return dict(loader_phase=x["loader_phase"],outer=y)
    except Exception:return None

def positive_terminal(raw,closed,root_closure,go_issued,go_status,startup_fault):
    need(startup_fault is None and go_issued is True and go_status=="ISSUED")
    need(type(closed)is dict and type(closed.get("exit"))is int and closed["exit"]==0 and closed.get("stdout_eof") is True and closed.get("stderr_eof") is True and root_closure=="PIDFD_EXIT_AND_SUDO_EOF_WAIT")
    x=decode(raw);need(raw==canon(x) and type(x)is dict and set(x)=={"status","controller_body_sha256","observer_terminal_sha256","outer_receipt_sha256","authority"})
    need(x["status"]=="FICTIONAL_HANDOFF_EXTERNAL_REVIEW_REQUIRED" and x["authority"] is False and all(h(x[k]) for k in ("controller_body_sha256","observer_terminal_sha256","outer_receipt_sha256")))
    return x
def main(argv,state):
    need(type(argv)is list and len(argv)==1 and h(argv[0]))
    need(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_REF")==BRANCH and os.environ.get("GITHUB_EVENT_NAME")=="push" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1" and os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux" and os.environ.get("ImageOS")=="ubuntu24" and os.environ.get("ImageVersion")=="20261129.29.1")
    need(re.fullmatch(r"[a-f0-9]{40}",os.environ.get("GITHUB_SHA","")) and os.environ.get("APPROVED_PARENT")==PARENT and os.getuid()==os.geteuid()>0)
    base=pathlib.Path(__file__).resolve().parent;g=gate(read(base/"APPROVED_SCOPE.json",8192,argv[0]),argv[0]);scope=argv[0];expiry=g["expiry_unix"]*NS
    def utc(reserve=0):need(g["approval_unix"]*NS<=time.time_ns() and time.time_ns()+reserve*NS<=expiry)
    utc(825);state["phase"]="SOURCE_PINS";src=source(base)
    binder=load("bind_handoff",src["bind_handoff.py"])
    port=load("preflight_port",binder.bind(src["preflight_port.py"],"ACTUAL_SCOPE",scope))
    rp=load("root_preflight",binder.class_bind(binder.bind(src["root_preflight.py"],"ACTUAL_GATE",scope),"ACTUAL_ADAPTER_TYPE","preflight_port","PreflightPort"))
    sv=load("sudo_verify_v010",src["sudo_verify_v010.py"])
    pstart=time.monotonic_ns();preend=pstart+150*NS
    def preguard():utc(660);need(time.monotonic_ns()<preend)
    state["phase"]="ROOT_TOOL_PREFLIGHT";facts=rp.route_preflight(scope,port.PreflightPort(scope,preend,preguard),state);preguard()
    sudo=rp.owned_read("/usr/bin/sudo",64*1024*1024,True);state["phase"]="STRICT_SUDO_VERIFY"
    sv.verify_sudo(preend/NS,state,dict(bytes=len(sudo),sha256=sha(sudo)));preguard()
    receipt=dict(tools=facts,sudo=state["sudo_verify"]);tool_sha=sha(canon(receipt));state.clear();state.update(status="HOLD_NO_RETRY",authority=False,phase="BINDING",tool_receipt_sha256=tool_sha,verified_tool_roles=sorted(facts),tool_facts=facts,sudo_verified=True)
    a=time.monotonic_ns();wall=time.time_ns();origin=time.monotonic_ns();need(0<=origin-a<=100000000)
    em=origin+expiry-wall-(origin-a)-2*NS;need(em-origin>=630*NS);utc(630)
    bind=dict(wall_anchor_ns=wall,mono_anchor_ns=origin,expiry_wall_ns=expiry,tool_receipt_sha256=tool_sha,trust_sha256=g["trust_sha256"])
    rg=dict(schema="FICTIONAL_CGROUPFS_HANDOFF_OWNER_GATE_R002",owner_event_sha256=g["owner_event_sha256"],scope_sha256=scope,nonce=g["nonce"],origin_mono_ns=origin,outer_deadline_ns=origin+600*NS,expiry_mono_ns=em,observer_binding_sha256=sha(canon(bind)))
    bound=binder.make(src,scope,rg,bind);gate_sha=bound["gate_sha256"]
    ready=load("ready_transport",bound["ready"])
    # root_bootstrap imports root_loader inspect_bundle; exact captured inert template only.
    load("root_loader",src["root_loader.py"]);boot=load("root_bootstrap",bound["bootstrap"])
    end=origin+600*NS;startup=origin+30*NS
    def startup_guard():
        n=time.monotonic_ns();w=time.time_ns();need(n<startup and w+600*NS<=expiry and abs((w-wall)-(n-origin))<=2*NS)
    state["phase"]="READY_LISTENER";startup_guard();ls=ready.listener(scope,g["nonce"],startup);startup_guard()
    parent_pid=os.getpid();parent_start=ready.start_of(parent_pid)
    argv=boot.launch_argv(bound["loader"].decode("ascii"),sha(bound["bundle"]),gate_sha,time.monotonic_ns(),em,parent_pid,parent_start)
    state.update(phase="OUTER_READY",go_attempted=False,go_status="NOT_ATTEMPTED",root_outer_closure="UNKNOWN")
    retained=ready.RetainedReady();child=None;spfd=None;closed=None;sudo_closed=False;startup_fault=None
    try:
        startup_guard()
        child=subprocess.Popen(list(argv),stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd="/",env={"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C","HOME":"/nonexistent"},close_fds=True)
        startup_stage="SUDO_PIDFD"
        try:
            spid=child.pid;sstart=ready.start_of(spid);spfd=os.pidfd_open(spid,0);need(not pidfd_exited(spfd))
            startup_stage="SOURCE_FRAME";pump(child,bound["bundle"],startup)
            startup_stage="READY_GO";ready.parent_go(ls,scope,g["nonce"],gate_sha,sha(bound["bundle"]),startup,startup_guard,spid,sstart,retained)
        except Exception:
            # Latch irreversible startup fault even if root later returns a
            # valid terminal. Retain PIDFD to collect actual closure; no retry.
            startup_fault=startup_stage+"_FAULT"
            if startup_stage=="READY_GO":
                startup_fault="READY_GO_POST_ISSUED_FAULT" if retained.go_issued else ("READY_GO_ATTEMPT_UNKNOWN" if retained.go_attempted else "READY_BEFORE_GO_FAULT")
            # Close only already-owned transport endpoints; a close error
            # must not suppress the terminal collection or clear the latch.
            try:
                if not child.stdin.closed:child.stdin.close()
            except Exception:pass
            try:ls[0].close()
            except Exception:pass
        state.update(go_attempted=retained.go_attempted,go_status=retained.go_status,startup_fault=startup_fault,phase="OUTER_TERMINAL")
        # Even ambiguous GO must remain owned through actual terminal; never retry.
        raw,closed=collect(child,end)
        if spfd is not None:need(pidfd_exited(spfd));sudo_closed=True
        else:state["sudo_pidfd_unavailable"]=True
        if retained.pidfd is not None:
            need(pidfd_exited(retained.pidfd));state["root_outer_closure"]="PIDFD_EXIT_AND_SUDO_EOF_WAIT" if sudo_closed else "ROOT_PIDFD_EXIT_SUDO_EOF_WAIT_SUDO_PIDFD_UNAVAILABLE"
            retained.close()
        else:state["root_outer_closure"]="SUDO_EOF_WAIT_ROOT_PIDFD_UNAVAILABLE"
        state["sudo_exit"]=closed["exit"];state["stdout_eof"]=closed["stdout_eof"];state["stderr_eof"]=closed["stderr_eof"]
        state["terminal_sha256"]=sha(raw);state["terminal_bytes"]=len(raw)
        state["terminal_clock"]="ATTEMPTED"
        try:final_clock(origin,wall,expiry,em,end,time.monotonic_ns(),time.time_ns())
        except Exception:state["terminal_clock"]="REFUSED";raise
        state["terminal_clock"]="VERIFIED"
        if closed["exit"]==2:state["hold_diagnostic"]=hold_diagnostic(raw,closed,state["root_outer_closure"])
        x=positive_terminal(raw,closed,state["root_outer_closure"],retained.go_issued,retained.go_status,startup_fault)
        state.update(status="FICTIONAL_HANDOFF_EXTERNAL_REVIEW_REQUIRED",phase="TERMINAL",outer_receipt_sha256=x["outer_receipt_sha256"],controller_body_sha256=x["controller_body_sha256"],observer_terminal_sha256=x["observer_terminal_sha256"],authority=False)
    finally:
        # Never close retained root pidfd on ambiguous GO/closure; no retry or
        # arbitrary cleanup. OS process exit eventually releases unknown FDs.
        if child is not None and closed is not None:
            child.stdout.close();child.stderr.close()
        if spfd is not None and sudo_closed:os.close(spfd)
        ls[0].close()
if __name__=="__main__":
    state=dict(status="HOLD_NO_RETRY",phase="GATE",authority=False)
    try:main(sys.argv[1:],state)
    except Exception:
        # Never expose raw package/proc/namespace/CLI/exception data.
        safe={k:v for k,v in state.items() if k in ("status","phase","tool","tool_receipt_sha256","verified_tool_roles","tool_facts","sudo_verified","go_attempted","go_status","startup_fault","terminal_clock","root_outer_closure","sudo_pidfd_unavailable","sudo_exit","stdout_eof","stderr_eof","terminal_sha256","terminal_bytes","outer_receipt_sha256","controller_body_sha256","observer_terminal_sha256","hold_diagnostic","authority")}
        print(canon(safe).decode("ascii").strip());raise SystemExit(2)
    print(canon(state).decode("ascii").strip())
