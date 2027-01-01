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
    observer.verify_root_tools_and_owner(scope,nonce,outer_deadline-300*NS)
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
    guard("CGROUP_PARENT_CREATE",end,NS);parent_hold=cp.new_parent(scope,nonce,expected_namespace,observer,end)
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
        state["checkpoint"]="ROLE_BIND_VIEW";need(v==ctl.bind_view(raw,sha(raw),scope,role));views.append(v);closures.append(cl)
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
