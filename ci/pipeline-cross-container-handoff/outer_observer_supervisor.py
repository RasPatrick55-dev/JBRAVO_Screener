"""Outer root supervisor, separately launched observer before gated controller."""
import os,stat,subprocess,socket,selectors,time,hashlib,json,re
from handoff_contract import need,Hold
import observer_protocol as p
from observer_cli import GATE,migrate_exact,controller_path
from native_child import proc
from pid_cgroup_policy import stat_start,unified
from pidfd_observation import fdinfo_pid,poll_exited
from cgroup_parent import node,events,no_children,ident,root_baseline_fd,root_baseline_digest
from mount_controller import validate_complete,check_rows,dig,stage_window
from handoff_contract import verify
ACTUAL_GATE=None
ACTUAL_OBSERVER_LOADER_SHA=None
ACTUAL_CONTROLLER_LOADER_SHA=None
ACTUAL_OWNER_EXPIRY_WALL_NS=None
ACTUAL_WALL_ORIGIN_NS=None
ENV={"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C","HOME":"/nonexistent"}
PY="/usr/bin/python3.12"
DIAG={"phase":"DISPATCH_ADMISSION","outer_mkdir_returned":None,"observer_launch_returned":None,"controller_launch_returned":None,"controller_go_returned":None,"controller_exit":None,"controller_hold":None,"observer_exit":None,"outer_remove_returned":None}

CONTROLLER_PHASES=('AUTH_CHMOD', 'AUTH_CHMOD_POST', 'AUTH_CREATE', 'AUTH_CREATE_POST', 'AUTH_FSYNC', 'AUTH_FSYNC_POST', 'AUTH_READBACK', 'AUTH_READBACK_POST', 'AUTH_WRITE', 'AUTH_WRITE_POST', 'CGROUP_PARENT_CREATE', 'CGROUP_PARENT_CREATE_POST', 'CGROUP_PARENT_REMOVE', 'CGROUP_PARENT_REMOVE_POST', 'CHILD_GATE_CHMOD', 'CHILD_GATE_CHMOD_POST', 'CHILD_GATE_CREATE', 'CHILD_GATE_CREATE_POST', 'CHILD_GATE_FSYNC', 'CHILD_GATE_FSYNC_POST', 'CHILD_GATE_INDEPENDENT_REVIEW', 'CHILD_GATE_READBACK', 'CHILD_GATE_READBACK_POST', 'CHILD_GATE_REVIEW_POST', 'CHILD_GATE_STAGE', 'CHILD_GATE_WRITE', 'CHILD_GATE_WRITE_POST', 'CREATE_MOUNT', 'ENGINE_ADMISSION', 'ENGINE_PREFLIGHT', 'ENGINE_PRIVATE_MKDIR', 'ENGINE_PRIVATE_MKDIR_POST', 'ENGINE_ROOT_MKDIR', 'ENGINE_ROOT_MKDIR_POST', 'ENGINE_SCRATCH_MKDIR', 'ENGINE_SCRATCH_MKDIR_POST', 'ENGINE_TOOL_PIN', 'ENGINE_TOOL_VERIFIED_POST', 'FINAL', 'HOST_AFTER_READER', 'HOST_AFTER_WRITE', 'HOST_EMPTY', 'HOST_MOUNTPOINT_MKDIR', 'HOST_MOUNTPOINT_MKDIR_POST', 'HOST_PARENT_MKDIR', 'HOST_PARENT_MKDIR_POST', 'IMAGE_PULL', 'MOUNT', 'PREFLIGHT', 'PREFLIGHT_ROOT', 'PROFILE_FILE_CHMOD', 'PROFILE_FILE_CHMOD_POST', 'PROFILE_FILE_CREATE', 'PROFILE_FILE_CREATE_POST', 'PROFILE_FILE_FSYNC', 'PROFILE_FILE_FSYNC_POST', 'PROFILE_FILE_WRITE', 'PROFILE_FILE_WRITE_POST', 'PROFILE_READBACK', 'PROFILE_READBACK_POST', 'PROFILE_ROOT_MKDIR', 'PROFILE_ROOT_MKDIR_POST', 'READER', 'REVIEW_CHMOD', 'REVIEW_CHMOD_POST', 'REVIEW_LEAF_CHMOD', 'REVIEW_LEAF_CHMOD_POST', 'REVIEW_LEAF_CREATE', 'REVIEW_LEAF_CREATE_POST', 'REVIEW_LEAF_FSYNC', 'REVIEW_LEAF_FSYNC_POST', 'REVIEW_LEAF_READBACK', 'REVIEW_LEAF_READBACK_POST', 'REVIEW_LEAF_WRITE', 'REVIEW_LEAF_WRITE_POST', 'REVIEW_MKDIR', 'REVIEW_MKDIR_POST', 'REVIEW_STAGE', 'REVIEW_STAGE_ADMISSION', 'ROOT_RETURN_AWAIT_EXTERNAL_TERMINAL', 'UMOUNT', 'UMOUNT_POST', 'UNKNOWN', 'UNMOUNT', 'WRITER')
CONTROLLER_FIELDS=('operation_started', 'image_pull_attempted', 'mount_created', 'cgroup_parent_ready', 'cgroup_parent_removed', 'writer_pass', 'reader_pass', 'unmount_verified')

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

def controller_hold(raw,closed):
    # Only already collected exact exit2/EOF. Generic or malformed remains null.
    try:
        need(type(closed)is dict and type(closed.get("exit"))is int and closed["exit"]==2 and all(closed.get(k)is True for k in ("stdout_eof","stderr_eof","owned_reaped","pidfd_exit")))
        need(type(raw)is bytes and len(raw)<=2048);v=p.decode(raw)
        need(type(v)is dict and set(v)==set(CONTROLLER_FIELDS)|{"status","stage","authority","closure","role_diagnostic","root_diagnostic"} and v["status"]=="HOLD_NO_RETRY" and v["authority"] is False and v["closure"]=="UNKNOWN" and type(v["stage"])is str and v["stage"] in CONTROLLER_PHASES)
        need(all(v[k] is None or type(v[k])is bool for k in CONTROLLER_FIELDS))
        need(checked_role_diag(v["role_diagnostic"]) and checked_root_diagnostic(v["root_diagnostic"]))
        return dict(stage=v["stage"],role_diagnostic=v["role_diagnostic"],root_diagnostic=v["root_diagnostic"],**{k:v[k] for k in CONTROLLER_FIELDS})
    except Exception:return None

def fdid(fd):
    s=os.fstat(fd);return s.st_dev,s.st_ino
def argv_fd(fd):return [str(fd),*(str(x) for x in fdid(fd))]
def create_outer(nonce,end,guard):
    need(time.monotonic_ns()<end)
    DIAG["phase"]="OUTER_MOUNTINFO"
    tab=proc("/proc/self/mountinfo",65536)
    rows=[l.split(b" ") for l in tab.splitlines() if len(l.split(b" "))>5 and l.split(b" ")[4]==b"/sys/fs/cgroup"]
    need(len(rows)==1 and rows[0][3]==b"/" and rows[0][rows[0].index(b"-")+1]==b"cgroup2")
    DIAG["phase"]="OUTER_CGROUP_ROOT_OPEN"
    root=os.open("/sys/fs/cgroup",os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC);fd=None
    try:
        DIAG["phase"]="OUTER_CGROUP_ROOT_ID"
        rid=ident(root);s=os.fstat(root);need(rows[0][0]==str(rid[2]).encode() and rows[0][2]==("%d:%d"%(os.major(s.st_dev),os.minor(s.st_dev))).encode() and (s.st_dev,s.st_ino)==(os.lstat("/sys/fs/cgroup").st_dev,os.lstat("/sys/fs/cgroup").st_ino))
        DIAG["phase"]="OUTER_CGROUP_ANCESTOR_READ"
        def baseline_mark(k):DIAG["phase"]=k
        _,ctr,sub=root_baseline_fd(root,rid,baseline_mark);name=controller_path(nonce)[1:]
        DIAG["phase"]="OUTER_CGROUP_MKDIR"
        guard();need(time.monotonic_ns()<end);os.mkdir(name,0o755,dir_fd=root);DIAG["outer_mkdir_returned"]=True;guard()
        DIAG["phase"]="OUTER_CGROUP_OPEN"
        fd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=root);pi=ident(fd)
        DIAG["phase"]="OUTER_CGROUP_EMPTY_READBACK"
        need(node(fd,"cgroup.type",1024)==b"domain\n" and pi[0]==rid[0] and pi[2]==rid[2] and pi[1]!=rid[1] and events(node(fd,"cgroup.events",1024))=={b"populated":0,b"frozen":0} and node(fd,"cgroup.procs",65536)==b"");no_children(fd)
        DIAG["phase"]="OUTER_CGROUP_ANCESTOR_RECHECK"
        need(root_baseline_fd(root,rid)==(rid,ctr,sub))
        ret=(root,fd,rid,pi,ctr,sub);root=None;fd=None;return ret
    finally:
        if fd is not None:os.close(fd)
        if root is not None:os.close(root)
def process(procobj):
    pid=procobj.pid;start=stat_start(proc("/proc/"+str(pid)+"/stat",4096),pid);fd=os.pidfd_open(pid,0)
    try:need(fdinfo_pid(proc("/proc/self/fdinfo/"+str(fd),1024))==pid and not poll_exited(fd));return pid,start,fd
    except BaseException:os.close(fd);raise
def pump_input(child,raw,end):
    need(type(raw)is bytes and 0<len(raw)<=384*1024)
    fd=child.stdin.fileno();os.set_blocking(fd,False);sel=selectors.DefaultSelector();sel.register(fd,selectors.EVENT_WRITE)
    try:
        off=0
        while off<len(raw):
            left=(end-time.monotonic_ns())/1e9;need(left>0)
            for _,_ in sel.select(min(0.1,left)):
                try:n=os.write(fd,raw[off:off+4096])
                except BlockingIOError:continue
                need(n>0);off+=n
    finally:sel.close();child.stdin.close()
def wait_output(child,pidfd,end,cap=65536):
    sel=selectors.DefaultSelector();out=bytearray();err=bytearray()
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
        left=(end-time.monotonic_ns())/1e9;need(left>0)
        rc=child.wait(timeout=left);need(poll_exited(pidfd))
        return bytes(out),dict(exit=rc,stdin_closed=True,stdout_eof=True,stderr_eof=True,owned_reaped=True,pidfd_exit=True,stderr_bytes=len(err))
    finally:sel.close();child.stdout.close();child.stderr.close()
def prevalidate_body(body,observed,g,now):
    need(type(body)is dict and set(body)=={"result","state"} and type(body["state"])is dict)
    state=body["state"];need(state.get("status")=="ROOT_HANDOFF_BODY_COMPLETE_EXTERNAL_CLOSURE_REQUIRED" and all(state.get(k) is True for k in ("writer_pass","reader_pass","unmount_verified","cgroup_parent_removed")))
    x=body["result"];need(type(x)is dict and set(x)=={"rows","views","closures","final_started_ns","final_deadline_ns","origin_ns","scope_sha256","nonce","authority"})
    scope=g["scope_sha256"];nonce=g["nonce"];need(x["scope_sha256"]==scope and x["nonce"]==nonce and x["authority"] is False)
    need(all(type(x[k])is int for k in ("final_started_ns","final_deadline_ns","origin_ns")) and g["origin_mono_ns"]<=x["origin_ns"]<=x["final_started_ns"]<=now<x["final_deadline_ns"]<=g["outer_deadline_ns"])
    need(x["final_deadline_ns"]==stage_window(x["origin_ns"],x["final_started_ns"],8,g["expiry_mono_ns"]))
    need(type(x["rows"])is list and len(x["rows"])==8 and check_rows(x["rows"],scope,nonce,x["origin_ns"],g["expiry_mono_ns"])=="NEXT_REVIEW_ONLY")
    need(x["rows"][-1]["end_ns"]<=x["final_started_ns"] and now+10**9<=min(x["final_deadline_ns"],x["final_started_ns"]+10*10**9))
    need(type(x["views"])is list and len(x["views"])==5 and type(x["closures"])is list and len(x["closures"])==2)
    views=[]
    for z in x["views"]:
        need(type(z)is dict and type(z.get("namespace"))is list);v=dict(z,namespace=tuple(z["namespace"]));views.append(v)
    cl=x["closures"];verify(views[0],views[1],cl[0],views[2],views[3],cl[1],views[4])
    need(type(observed)is dict and observed.get("role_count")==2 and type(observed.get("role_count"))is int and observed.get("scope")==scope and observed.get("nonce")==nonce and type(observed.get("observer_namespace"))is list and tuple(observed["observer_namespace"])==views[0]["namespace"])
    ro=observed.get("role_receipts");need(type(ro)is list and len(ro)==2 and all(type(r)is dict and set(r)=={"role","cid_sha256","child_sha256","closure_sha256"} for r in ro) and [r["role"] for r in ro]==["WRITER","READER"] and ro[0]["cid_sha256"]!=ro[1]["cid_sha256"] and all(p.h(r["cid_sha256"]) for r in ro))
    need(observed.get("host_view_sha256")==[views[j]["receipt_sha256"] for j in (0,2,4)])
    for row,v in zip((2,4,6),(views[0],views[2],views[4])):need(x["rows"][row]["evidence_sha256"]==v["receipt_sha256"])
    for j,row,idx in ((0,3,1),(1,5,3)):
        need(ro[j]["child_sha256"]==views[idx]["receipt_sha256"] and ro[j]["closure_sha256"]==cl[j]["terminal_sha256"] and x["rows"][row]["evidence_sha256"]==dig(dict(view_sha256=views[idx]["receipt_sha256"],closure_sha256=cl[j]["terminal_sha256"])))
    return x,views,cl
def ready_guard(g):
    need(ACTUAL_GATE is not None and p.sha(p.canon(g))==ACTUAL_GATE and type(ACTUAL_OWNER_EXPIRY_WALL_NS)is int and type(ACTUAL_WALL_ORIGIN_NS)is int)
    n=time.monotonic_ns();w=time.time_ns();origin=g["origin_mono_ns"]
    need(type(origin)is int and 0<=n-origin<=30*10**9 and g["outer_deadline_ns"]==origin+600*10**9 and g["expiry_mono_ns"]>=g["outer_deadline_ns"]+30*10**9 and w+30*10**9<=ACTUAL_OWNER_EXPIRY_WALL_NS and abs((w-ACTUAL_WALL_ORIGIN_NS)-(n-origin))<=2*10**9)
def dispatch(g,observer_loader,observer_bundle,controller_loader,controller_bundle):
    need(ACTUAL_GATE is not None and p.sha(p.canon(g))==ACTUAL_GATE and ACTUAL_OBSERVER_LOADER_SHA is not None and ACTUAL_CONTROLLER_LOADER_SHA is not None)
    need(p.sha(observer_loader.encode("ascii"))==ACTUAL_OBSERVER_LOADER_SHA and p.sha(controller_loader.encode("ascii"))==ACTUAL_CONTROLLER_LOADER_SHA)
    DIAG["phase"]="DISPATCH_POST_GO_GUARD"
    ready_guard(g);need(os.getuid()==os.geteuid()==0 and type(ACTUAL_OWNER_EXPIRY_WALL_NS)is int and type(ACTUAL_WALL_ORIGIN_NS)is int)
    origin=g["origin_mono_ns"];now=time.monotonic_ns();need(type(origin)is int and 0<=now-origin<=30*10**9 and g["outer_deadline_ns"]==origin+600*10**9 and g["expiry_mono_ns"]>=g["outer_deadline_ns"]+30*10**9)
    end=g["outer_deadline_ns"];nonce=g["nonce"];scope=g["scope_sha256"]
    outer_hold=None
    def guard():
        n=time.monotonic_ns();w=time.time_ns();need(n<end and w+30*10**9<=ACTUAL_OWNER_EXPIRY_WALL_NS and abs((w-ACTUAL_WALL_ORIGIN_NS)-(n-origin))<=2*10**9)
        if outer_hold is not None:
            r,_,rid0,_,ctr0,sub0=outer_hold;need(root_baseline_fd(r,rid0)==(rid0,ctr0,sub0))
    guard()
    DIAG["phase"]="OUTER_CGROUP_CREATE"
    guard();hold=create_outer(nonce,end,guard);outer_hold=hold;guard();root,cgfd,rid,pi,ctr,sub=hold
    DIAG["phase"]="PRIVATE_SOCKETPAIR"
    ctrl_a,ctrl_b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    role_a,role_b=socket.socketpair(socket.AF_UNIX,socket.SOCK_SEQPACKET)
    observer=None;controller=None;opfd=None;cpfd=None;go_r=None;go_w=None
    try:
        # Exact observer outside dedicated controller cgroup, launched first.
        oargs=[PY,"-I","-B","-S","-c",observer_loader,p.sha(observer_bundle),ACTUAL_GATE,*argv_fd(ctrl_b.fileno()),*argv_fd(role_b.fileno()),*argv_fd(cgfd)]
        DIAG["phase"]="OBSERVER_LAUNCH"
        guard();observer=subprocess.Popen(oargs,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd="/",env=ENV,close_fds=True,pass_fds=(ctrl_b.fileno(),role_b.fileno(),cgfd))
        DIAG["observer_launch_returned"]=True
        DIAG["phase"]="OBSERVER_PIDFD"
        opid,ostart,opfd=process(observer);need(unified(proc("/proc/"+str(opid)+"/cgroup",1024))!=controller_path(nonce))
        DIAG["phase"]="OBSERVER_SOURCE_FRAME"
        ctrl_b.close();role_b.close();pump_input(observer,observer_bundle,end)
        DIAG["phase"]="OBSERVER_READY"
        ready,_=p.receive(ctrl_a,end);need(ready==dict(scope=scope,nonce=nonce,status="OBSERVER_READY"))
        DIAG["phase"]="CONTROLLER_GATE_PIPE"
        go_r,go_w=os.pipe2(os.O_CLOEXEC)
        argv=["/usr/bin/unshare","--mount","--propagation","private","--",PY,"-I","-B","-S","-c",controller_loader,p.sha(controller_bundle),ACTUAL_GATE,*argv_fd(role_a.fileno())]
        ah=p.sha(json.dumps(argv,separators=(",",":"),ensure_ascii=True).encode("ascii"))
        DIAG["phase"]="CONTROLLER_LAUNCH"
        guard();controller=subprocess.Popen([PY,"-I","-B","-S","-c",GATE,str(go_r),ah,*argv],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd="/",env=ENV,close_fds=True,pass_fds=(go_r,role_a.fileno()))
        os.close(go_r);go_r=None
        DIAG["controller_launch_returned"]=True
        DIAG["phase"]="CONTROLLER_PIDFD"
        cpid,cstart,cpfd=process(controller);guard();DIAG["phase"]="CONTROLLER_MIGRATE";migrate_exact(cgfd,cpid,controller_path(nonce))
        DIAG["phase"]="CONTROLLER_MIGRATION_READBACK"
        need(stat_start(proc("/proc/"+str(cpid)+"/stat",4096),cpid)==cstart)
        DIAG["phase"]="OBSERVER_CONTROLLER_BIND"
        p.send(ctrl_a,dict(scope=scope,nonce=nonce,status="BIND_CONTROLLER",pid=cpid,start=cstart,root_baseline_sha256=root_baseline_digest((rid,ctr,sub))),end)
        DIAG["phase"]="OBSERVER_CONTROLLER_BOUND"
        ack,_=p.receive(ctrl_a,end);need(ack==dict(scope=scope,nonce=nonce,status="CONTROLLER_BOUND",root_baseline_sha256=root_baseline_digest((rid,ctr,sub))))
        DIAG["phase"]="CONTROLLER_GO"
        guard();need(os.write(go_w,b"G")==1);DIAG["controller_go_returned"]=True;os.close(go_w);go_w=None;role_a.close();pump_input(controller,controller_bundle,end)
        DIAG["phase"]="CONTROLLER_TERMINAL"
        raw,closed=wait_output(controller,cpfd,end);DIAG["controller_exit"]=closed["exit"]
        if closed["exit"]==2:DIAG["controller_hold"]=controller_hold(raw,closed)
        need(closed["exit"]==0)
        DIAG["phase"]="OBSERVER_VERIFY_TERMINAL"
        p.send(ctrl_a,dict(scope=scope,nonce=nonce,status="VERIFY_CONTROLLER_TERMINAL",terminal_sha256=p.sha(raw),closure=closed),end)
        DIAG["phase"]="OBSERVER_RESULT"
        result,_=p.receive(ctrl_a,end);need(type(result)is dict and result.get("scope")==scope and result.get("nonce")==nonce and result.get("status")=="OUTER_CONTROLLER_CGROUP_EMPTY" and result.get("controller_terminal_sha256")==p.sha(raw) and result.get("role_count")==2)
        DIAG["phase"]="OBSERVER_TERMINAL"
        obsraw,obsclosed=wait_output(observer,opfd,end);DIAG["observer_exit"]=obsclosed["exit"];need(obsclosed["exit"]==0)
        DIAG["phase"]="OUTER_CGROUP_FINAL_READBACK"
        need(ident(root)==rid and ident(cgfd)==pi and events(node(cgfd,"cgroup.events",1024))=={b"populated":0,b"frozen":0} and node(cgfd,"cgroup.procs",65536)==b"")
        no_children(cgfd);need(node(root,"cgroup.controllers",1024)==ctr and node(root,"cgroup.subtree_control",1024)==sub)
        need(p.decode(obsraw)==result)
        DIAG["phase"]="FINAL_BODY_PREVALIDATE"
        body=p.decode(raw);x,views,closures=prevalidate_body(body,result,g,time.monotonic_ns())
        final_start=x["final_started_ns"];final_deadline=min(x["final_deadline_ns"],final_start+10*10**9)
        DIAG["phase"]="OUTER_CGROUP_REMOVE"
        guard();need(time.monotonic_ns()+10**9<=final_deadline);os.rmdir(controller_path(nonce)[1:],dir_fd=root);DIAG["outer_remove_returned"]=True;guard()
        DIAG["phase"]="OUTER_CGROUP_ABSENCE"
        try:os.stat(controller_path(nonce)[1:],dir_fd=root,follow_symlinks=False)
        except FileNotFoundError:pass
        else:raise Hold("HOLD_OUTER_PARENT_REMOVE")
        need(ident(root)==rid and node(root,"cgroup.controllers",1024)==ctr and node(root,"cgroup.subtree_control",1024)==sub)
        final_end=time.monotonic_ns();need(final_start<=final_end<=final_deadline)
        need(tuple(result["observer_namespace"])==views[0]["namespace"])
        outer_receipt=dict(controller_body_sha256=p.sha(raw),observer_terminal_sha256=p.sha(obsraw),controller_closure=closed,observer_closure=obsclosed,outer_cgroup_empty=True,outer_cgroup_removed=True,final_end_ns=final_end)
        terminal_sha=p.sha(p.canon(outer_receipt))
        host=dict(mount_parent_identity_verified=True,mount_namespace=views[0]["namespace"],same_namespace_continuity=True,ordinary_umount_verified=True,underlying_identity_unchanged=True,owned_root_controller_reaped=True,no_unknown_children=True,terminal_sha256=terminal_sha)
        rows=x["rows"];rows.append(dict(phase="FINAL",scope_sha256=scope,nonce=nonce,start_ns=final_start,end_ns=final_end,status="PASS",evidence_sha256=terminal_sha))
        DIAG["phase"]="FINAL_PROOF"
        proof=validate_complete(rows,scope,nonce,x["origin_ns"],g["expiry_mono_ns"],tuple(views),tuple(closures),host)
        return dict(status="FICTIONAL_HANDOFF_EXTERNAL_REVIEW_REQUIRED",controller_body_sha256=p.sha(raw),observer_terminal_sha256=p.sha(obsraw),outer_receipt_sha256=terminal_sha,authority=False)
    finally:
        # No kill/container/force cleanup on uncertain role/outer closure.
        # External hard cutoff must cover unknown process lifetime.
        for f in (go_r,go_w,opfd,cpfd,cgfd,root):
            if f is not None:os.close(f)
        for q in (ctrl_a,ctrl_b,role_a,role_b):q.close()
