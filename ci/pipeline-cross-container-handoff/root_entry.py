"""Single root controller: fixed image, mount, writer, reader, normal umount.
Actual source/owner/observer/child bootstrap remains deliberately unbound.
"""
import hashlib,json,os,pathlib,re,stat,tempfile,time
from handoff_contract import need,Hold,verify
import native_host_bound as host
import mount_controller as ctl
import cgroup_parent as cp
from root_command import command
from root_route import RootRoute,private_read
from root_port import RootPort
from role_operator import run_role
ACTUAL_SEAL=None
ACTUAL_OBSERVER_TYPE=None
ACTUAL_CHILD_SOURCE_PINS=None
NS=10**9
def sha(raw):return hashlib.sha256(raw).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def row_raw(x):return canon(x)+b"\n"
def stage_review(wd,source,root_identity,guard,deadline):
    # Actual fixed final executable child loader/source schema separately reviewed.
    need(type(ACTUAL_CHILD_SOURCE_PINS)is dict and type(source)is dict and set(source)==set(ACTUAL_CHILD_SOURCE_PINS))
    need(all(type(n)is str and re.fullmatch(r"[a-zA-Z0-9_.-]+",n) and n not in (".","..") for n in source))
    guard("REVIEW_STAGE",deadline,5*NS)
    review=wd/"review";guard("REVIEW_MKDIR",deadline,NS);review.mkdir(mode=0o755);guard("REVIEW_MKDIR_POST",deadline,NS)
    guard("REVIEW_CHMOD",deadline,NS);review.chmod(0o755);guard("REVIEW_CHMOD_POST",deadline,NS)
    total=0
    for name in sorted(source):
        raw=source[name];need(type(raw)is bytes and 0<len(raw)<=65536 and sha(raw)==ACTUAL_CHILD_SOURCE_PINS[name])
        total+=len(raw);need(total<=262144)
        p=review/name;guard("REVIEW_LEAF_CREATE",deadline,NS);fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o400)
        try:
            guard("REVIEW_LEAF_CREATE_POST",deadline,NS);offset=0
            while offset<len(raw):
                guard("REVIEW_LEAF_WRITE",deadline,NS);n=os.write(fd,raw[offset:]);need(0<n<=len(raw)-offset);offset+=n;guard("REVIEW_LEAF_WRITE_POST",deadline,NS)
            guard("REVIEW_LEAF_CHMOD",deadline,NS);os.fchmod(fd,0o444);guard("REVIEW_LEAF_CHMOD_POST",deadline,NS)
            guard("REVIEW_LEAF_FSYNC",deadline,NS);os.fsync(fd);guard("REVIEW_LEAF_FSYNC_POST",deadline,NS)
            s=os.fstat(fd);need(stat.S_ISREG(s.st_mode) and s.st_uid==s.st_gid==0 and s.st_nlink==1 and s.st_size==len(raw) and stat.S_IMODE(s.st_mode)==0o444)
        finally:os.close(fd)
        guard("REVIEW_LEAF_READBACK",deadline,NS);need(private_read(wd,root_identity,p,65536)==raw);guard("REVIEW_LEAF_READBACK_POST",deadline,0)
    return review
def stage_child_gate(review,scope,nonce,root,source,root_identity,guard,deadline):
    need(type(root)is dict and set(root)=={"device","inode","uid","gid","mode"})
    gate=dict(schema="FIXED_NEUTRAL_CHILD_SCOPE_R001",owner_scope_sha256=scope,nonce=nonce,root=root,roles=["WRITER","READER"],source_manifest_sha256=sha(canon({k:sha(v) for k,v in source.items()})))
    raw=row_raw(gate);p=review/"ROLE_SCOPE.json";guard("CHILD_GATE_STAGE",deadline,5*NS)
    guard("CHILD_GATE_CREATE",deadline,NS);fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o400)
    try:
        guard("CHILD_GATE_CREATE_POST",deadline,NS);off=0
        while off<len(raw):
            guard("CHILD_GATE_WRITE",deadline,NS);n=os.write(fd,raw[off:]);need(0<n<=len(raw)-off);off+=n;guard("CHILD_GATE_WRITE_POST",deadline,NS)
        guard("CHILD_GATE_CHMOD",deadline,NS);os.fchmod(fd,0o444);guard("CHILD_GATE_CHMOD_POST",deadline,NS)
        guard("CHILD_GATE_FSYNC",deadline,NS);os.fsync(fd);guard("CHILD_GATE_FSYNC_POST",deadline,NS)
        s=os.fstat(fd);need(stat.S_ISREG(s.st_mode) and s.st_uid==s.st_gid==0 and stat.S_IMODE(s.st_mode)==0o444 and s.st_nlink==1 and s.st_size==len(raw))
    finally:os.close(fd)
    guard("CHILD_GATE_READBACK",deadline,NS);need(private_read(review.parent,root_identity,p,4096)==raw);guard("CHILD_GATE_READBACK_POST",deadline,0)
    return raw,sha(raw)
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


def dispatch(scope,nonce,expiry_mono,outer_deadline,observer,profile_raw,source,state):
    need(ACTUAL_SEAL is not None and scope==ACTUAL_SEAL and ACTUAL_OBSERVER_TYPE is not None and type(observer)is ACTUAL_OBSERVER_TYPE and type(ACTUAL_CHILD_SOURCE_PINS)is dict)
    need(type(state)is dict and not state and type(expiry_mono)is int and type(outer_deadline)is int and outer_deadline+30*NS<=expiry_mono)
    start=time.monotonic_ns();need(start+300*NS<=outer_deadline)
    ctl.paths(nonce);expected_namespace=observer.bind_current_root_namespace(scope,nonce,outer_deadline);host.preflight(scope,expected_namespace)
    state.update(status="HOLD_NO_RETRY",stage="PREFLIGHT_ROOT",operation_started=False,mount_created=False,cgroup_parent_ready=False,cgroup_parent_removed=False,writer_pass=False,reader_pass=False,unmount_verified=False,authority=False)
    rows=[];views=[];closures=[];wd=None;mounted=False
    def guard(stage,end,reserve):
        state["stage"]=stage;state["guard_checkpoint"]="LOCAL_BEFORE";need(time.monotonic_ns()+reserve<=end and end<=outer_deadline)
        state["guard_checkpoint"]="OBSERVER";observer.guard_clock_and_owner(stage,end,reserve);state["guard_checkpoint"]="NAMESPACE";host.preflight(scope,expected_namespace)
        state["guard_checkpoint"]="LOCAL_AFTER";need(time.monotonic_ns()+reserve<=end);state["guard_checkpoint"]="PASS"
    # One root-private engine and one pinned image pull; no role root created until both qualify.
    guard("ENGINE_PREFLIGHT",outer_deadline,300*NS)
    state["checkpoint"]="ROOT_CONTROLLER_BASELINE"
    baseline=cp.root_snapshot(scope,expected_namespace,lambda k:state.__setitem__("checkpoint",k))
    observer.verify_root_tools_and_owner(scope,nonce,baseline,outer_deadline-300*NS)
    state["operation_started"]=True
    guard("ENGINE_SCRATCH_MKDIR",outer_deadline-300*NS,NS);wd=pathlib.Path(tempfile.mkdtemp(prefix="jbravo-cp312-",dir="/tmp"));guard("ENGINE_SCRATCH_MKDIR_POST",outer_deadline-300*NS,NS)
    route=RootRoute(wd,(outer_deadline-300*NS)/NS,state,profile_raw,scope,expected_namespace,guard,observer)
    route.admission_guard=lambda end,reserve:guard("ENGINE_ADMISSION",int(end*NS),int(reserve*NS))
    guard("IMAGE_PULL",outer_deadline-300*NS,1*NS)
    state["image_pull_attempted"]=None
    route.pull((outer_deadline-300*NS)/NS,{})
    state["image_pull_attempted"]=True
    route.verify_image((outer_deadline-300*NS)/NS)
    guard("REVIEW_STAGE_ADMISSION",outer_deadline-300*NS,5*NS)
    review=stage_review(wd,source,route.wd_identity,guard,outer_deadline-300*NS)
    origin=time.monotonic_ns();need(origin+300*NS<=outer_deadline)
    def begin(j):
        state["checkpoint"]="STAGE_WINDOW_FIRST";state["logical_stage"]=ctl.STAGES[j][0];now=time.monotonic_ns();latest=ctl.stage_window(origin,now,j,expiry_mono)
        state["checkpoint"]="STAGE_GUARD";guard(ctl.STAGES[j][0],latest,ctl.STAGES[j][1]*NS)
        state["checkpoint"]="STAGE_WINDOW_SECOND";now=time.monotonic_ns();latest=ctl.stage_window(origin,now,j,expiry_mono)
        return now,latest
    def done(j,st,evidence):
        state["checkpoint"]="STAGE_ROW_VALIDATE";end=time.monotonic_ns();need(type(evidence)is str and re.fullmatch(r"[a-f0-9]{64}",evidence))
        rows.append(dict(phase=ctl.STAGES[j][0],scope_sha256=scope,nonce=nonce,start_ns=st,end_ns=end,status="PASS",evidence_sha256=evidence))
        ctl.check_rows(rows,scope,nonce,origin,expiry_mono);state["checkpoint"]="STAGE_ROW_PASS"
    st,end=begin(0)
    # Actual root namespace/tool/source/sole actor must be independently accepted.
    proof=observer.root_preflight(scope,nonce,{k:sha(v) for k,v in source.items()},end);done(0,st,proof)
    st,end=begin(1);state["operation_started"]=True
    state["cgroup_parent_ready"]=None
    guard("CGROUP_PARENT_CREATE",end,NS);parent_hold=cp.new_parent(scope,nonce,expected_namespace,observer,end,baseline)
    state["cgroup_parent_ready"]=True
    try:
        return _run_after_parent(scope,nonce,expiry_mono,outer_deadline,observer,source,state,route,review,origin,expected_namespace,rows,views,closures,guard,begin,done,parent_hold,st,end)
    finally:cp.close_parent(parent_hold)
def _run_after_parent(scope,nonce,expiry_mono,outer_deadline,observer,source,state,route,review,origin,expected_namespace,rows,views,closures,guard,begin,done,parent_hold,st,end):
    guard("CGROUP_PARENT_CREATE_POST",end,NS);expected=host.create_empty_parent(scope,nonce,expected_namespace,lambda stage:guard(stage,end,NS))
    state["checkpoint"]="MOUNT_INTENT";observer.record_mount_intent(scope,nonce,expected,end)
    guard("MOUNT",end,1*NS);d={};state["mount_created"]=None
    state["checkpoint"]="MOUNT_COMMAND";observer.command(list(ctl.mount_args(nonce)),end/NS,4096,d);mounted=True;state["mount_created"]=True
    state["checkpoint"]="MOUNT_RECEIPT";done(1,st,observer.capture_mount_command(scope,nonce,d,expected,end))
    def snapshot(j,role):
        st,end=begin(j);state["checkpoint"]="HOST_NATIVE_SNAPSHOT";x=host.mounted_snapshot(scope,nonce,expected,role,expected_namespace);raw=row_raw(x)
        state["checkpoint"]="HOST_OBSERVER_COMPARE";digest=sha(raw);observer.compare_host_view(raw,digest,end)
        state["checkpoint"]="HOST_BIND_VIEW";v=ctl.bind_view(raw,digest,scope,role);views.append(v);done(j,st,digest);return v
    initial=snapshot(2,"HOST_EMPTY")
    # Root identity and current owner proof must be bound to final child source
    # without mutating previously reviewed inert module variables at runtime.
    gate_deadline=origin+(15+35+20+10)*NS
    gate_raw,child_gate_sha=stage_child_gate(review,scope,nonce,initial["root"],source,route.wd_identity,guard,gate_deadline)
    guard("CHILD_GATE_INDEPENDENT_REVIEW",gate_deadline,NS);observer.verify_child_scope(scope,initial["root"],str(review),gate_raw,child_gate_sha,gate_deadline);guard("CHILD_GATE_REVIEW_POST",gate_deadline,0)
    for j,role in ((3,"WRITER"),(5,"READER")):
        st,end=begin(j)
        state["checkpoint"]="ROLE_PORT";port=RootPort(route,observer,scope,role,expiry_mono,nonce,str(review),child_gate_sha,parent_hold)
        role_state={}
        state["role_diagnostic"]=role_state
        try:
            state["checkpoint"]="ROLE_RUN";raw,v,cl=run_role(port,route.profile,str(review),nonce,role,scope,child_gate_sha,st,expiry_mono,role_state)
            state.pop("role_diagnostic")
        finally:port.close()
        state["checkpoint"]="ROLE_PARENT_POST";cp.check_parent(scope,nonce,expected_namespace,parent_hold);state["checkpoint"]="ROLE_BIND_VIEW";need(v==ctl.bind_view(raw,sha(raw),scope,role));views.append(v);closures.append(cl)
        done(j,st,ctl.dig(dict(view_sha256=v["receipt_sha256"],closure_sha256=cl["terminal_sha256"])))
        state["writer_pass" if role=="WRITER" else "reader_pass"]=True
        snapshot(j+1,"HOST_AFTER_WRITE" if role=="WRITER" else "HOST_AFTER_READER")
    # Validate all five actual same-object views and both independent role
    # closures before ordinary unmount. No cleanup path on any prior exception.
    state["checkpoint"]="ALL_VIEWS_VERIFY";verify(views[0],views[1],closures[0],views[2],views[3],closures[1],views[4])
    st,end=begin(7);state["cgroup_parent_removed"]=None
    guard("CGROUP_PARENT_REMOVE",end,NS);need(cp.remove_parent(scope,nonce,expected_namespace,parent_hold,observer,end));state["cgroup_parent_removed"]=True;guard("CGROUP_PARENT_REMOVE_POST",end,NS)
    state["checkpoint"]="UMOUNT_INTENT";observer.record_unmount_intent(scope,nonce,end)
    guard("UMOUNT",end,1*NS);d={};state["unmount_verified"]=None;state["checkpoint"]="UMOUNT_COMMAND";observer.command(list(ctl.umount_args(nonce)),end/NS,4096,d)
    guard("UMOUNT_POST",end,NS);need(host.underlying_after_umount(scope,nonce,expected,expected_namespace));mounted=False;state["unmount_verified"]=True
    state["checkpoint"]="UMOUNT_RECEIPT";done(7,st,observer.capture_unmount(scope,nonce,d,expected,end))
    st,end=begin(8);state["checkpoint"]="ROOT_FINAL_RECHECK";route.recheck();state["checkpoint"]="ROOT_FINAL_OBSERVER";observer.verify_root_post(scope,nonce,str(review),end)
    # Root process cannot prove its own reaping. Outer observer will append
    # independent FINAL SHA and row AFTER actual parent/EOF/cgroup closure.
    for k in ("checkpoint","logical_stage","guard_checkpoint"):state.pop(k,None)
    state["stage"]="ROOT_RETURN_AWAIT_EXTERNAL_TERMINAL"
    state["status"]="ROOT_HANDOFF_BODY_COMPLETE_EXTERNAL_CLOSURE_REQUIRED"
    return dict(rows=rows,views=views,closures=closures,final_started_ns=st,final_deadline_ns=end,origin_ns=origin,scope_sha256=scope,nonce=nonce,authority=False)
if __name__=="__main__":raise SystemExit("HOLD_COMBINED_ROOT_ENTRY_UNBOUND")
