"""Fixed fresh owned cgroupfs parent; root ancestor controller never written."""
import os,re,stat,time,hashlib,json,base64
from handoff_contract import need,Hold
from native_host_bound import preflight
from native_child import proc,bounded,key
from pid_cgroup_policy import parent_path
from cgroup_contract import events
ACTUAL_SEAL=None
# Exact crun1.14.1 recognized names, upstream write_controller_file order.
CONTROLLER_ORDER=(b"cpu",b"io",b"memory",b"pids",b"cpuset",b"hugetlb")
NEEDED={b"cpu",b"memory",b"pids"}
def recognized(ctr,sub):
    available=tokens(ctr);enabled=tokens(sub);r=available&set(CONTROLLER_ORDER)
    need(NEEDED<=r and r<=enabled and enabled<=available)
    return r
def control_for(ctr,sub):return b" ".join(b"+"+k for k in CONTROLLER_ORDER if k in recognized(ctr,sub))
CGROOT="/sys/fs/cgroup"
def tokens(raw):
    need(type(raw)is bytes and len(raw)<=1024 and (raw==b"" or raw.endswith(b"\n")))
    body=raw[:-1] if raw else b""
    if body==b"":return set()
    xs=body.split(b" ");need(len(xs)==len(set(xs)) and all(re.fullmatch(rb"[a-z][a-z0-9_]*",x) for x in xs))
    return set(xs)
def mid(fd):
    r=[x[len(b"mnt_id:"):].strip() for x in proc("/proc/self/fdinfo/"+str(fd),1024).splitlines() if x.startswith(b"mnt_id:")]
    need(len(r)==1 and re.fullmatch(rb"[1-9][0-9]*",r[0]));return int(r[0])
def ident(fd):
    s=os.fstat(fd);need(stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==0 and not s.st_mode&0o022)
    return (s.st_dev,s.st_ino,mid(fd))
def node(fd,name,cap):
    need(name in ("cgroup.controllers","cgroup.subtree_control","cgroup.events","cgroup.procs","cgroup.type"))
    a=os.stat(name,dir_fd=fd,follow_symlinks=False);need(stat.S_ISREG(a.st_mode) and a.st_uid==a.st_gid==0)
    f=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=fd)
    try:
        b=os.fstat(f);need(key(a)==key(b) and mid(f)==mid(fd));v=bounded(f,cap)
        need(key(a)==key(os.fstat(f))==key(os.stat(name,dir_fd=fd,follow_symlinks=False)));return v
    finally:os.close(f)
def empty(fd):
    need(events(node(fd,"cgroup.events",1024))=={b"populated":0,b"frozen":0} and node(fd,"cgroup.procs",65536)==b"")
def no_children(fd):
    names=os.listdir(fd);need(len(names)<=128 and len(names)==len(set(names)))
    for n in names:
        need(type(n)is str and re.fullmatch(r"[A-Za-z0-9_.-]+",n) and n not in (".",".."))
        s=os.stat(n,dir_fd=fd,follow_symlinks=False);need(stat.S_ISREG(s.st_mode) and s.st_uid==0)
def root_open(scope,expected_ns):
    need(ACTUAL_SEAL is not None and scope==ACTUAL_SEAL)
    table=preflight(scope,expected_ns);r=[l.split(b" ") for l in table.splitlines() if len(l.split(b" "))>5 and l.split(b" ")[4]==CGROOT.encode()]
    need(len(r)==1 and r[0][3]==b"/" and r[0][r[0].index(b"-")+1]==b"cgroup2")
    fd=os.open(CGROOT,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        i=ident(fd);s=os.fstat(fd);need(r[0][0]==str(i[2]).encode() and r[0][2]==("%d:%d"%(os.major(s.st_dev),os.minor(s.st_dev))).encode() and key(s)==key(os.lstat(CGROOT)))
        return fd,i
    except BaseException:os.close(fd);raise
def root_baseline_fd(root,rid,mark=lambda k:None):
    mark("ROOT_BASELINE_ID");need(ident(root)==rid and key(os.fstat(root))==key(os.lstat(CGROOT)))
    mark("ROOT_BASELINE_FIRST");ctr=node(root,"cgroup.controllers",1024);sub=node(root,"cgroup.subtree_control",1024)
    mark("ROOT_BASELINE_RECOGNIZED");recognized(ctr,sub)
    mark("ROOT_BASELINE_SECOND");need(node(root,"cgroup.controllers",1024)==ctr and node(root,"cgroup.subtree_control",1024)==sub)
    need(ident(root)==rid and key(os.fstat(root))==key(os.lstat(CGROOT)))
    return rid,ctr,sub
def root_baseline_digest(x):
    need(type(x)is tuple and len(x)==3 and type(x[0])is tuple and len(x[0])==3 and all(type(v)is int and v>0 for v in x[0]))
    rid,ctr,sub=x;recognized(ctr,sub)
    # Deliberately omit namespace-local numeric mount ID; both sides
    # independently validate their own mount root and held FD.
    body=json.dumps(dict(dev=rid[0],ino=rid[1],controllers=base64.b64encode(ctr).decode("ascii"),subtree=base64.b64encode(sub).decode("ascii")),sort_keys=True,separators=(",",":"),ensure_ascii=True).encode("ascii")
    return hashlib.sha256(body).hexdigest()
def role_child_layout(fd,cid,required):
    need(type(cid)is str and re.fullmatch(r"[a-f0-9]{64}",cid) and type(required)is bool)
    names=os.listdir(fd);need(len(names)<=128 and len(names)==len(set(names)))
    children=[]
    for n in names:
        need(type(n)is str and re.fullmatch(r"[A-Za-z0-9_.-]+",n) and n not in (".",".."))
        x=os.stat(n,dir_fd=fd,follow_symlinks=False);need(x.st_uid==0)
        if stat.S_ISDIR(x.st_mode):children.append(n)
        else:need(stat.S_ISREG(x.st_mode))
    need(children==["libpod-"+cid] or (not required and not children))
    if not children:return None
    n=children[0];parent=ident(fd)
    a=os.stat(n,dir_fd=fd,follow_symlinks=False)
    need(stat.S_ISDIR(a.st_mode) and a.st_uid==a.st_gid==0 and not a.st_mode&0o022)
    child=os.open(n,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=fd)
    try:
        observed=ident(child)
        need(key(a)==key(os.fstat(child)) and observed[0]==parent[0] and observed[2]==parent[2] and observed[1]!=parent[1])
        need(node(child,"cgroup.type",1024)==b"domain\n")
        need(ident(child)==observed and key(os.fstat(child))==key(os.stat(n,dir_fd=fd,follow_symlinks=False)) and ident(fd)==parent)
        return observed
    finally:os.close(child)
def root_snapshot(scope,expected_ns,mark=lambda k:None):
    mark("ROOT_BASELINE_MOUNT");root,rid=root_open(scope,expected_ns)
    try:return root_baseline_fd(root,rid,mark)
    finally:os.close(root)
def new_parent(scope,nonce,expected_ns,observer,end,baseline):
    root,rid=root_open(scope,expected_ns);fd=None
    try:
        need(root_baseline_fd(root,rid)==baseline);_,ctr,sub=baseline
        r=recognized(ctr,sub);control=control_for(ctr,sub);name=parent_path(nonce)[1:]
        # No root ancestor write. One exclusive new parent only.
        observer.record_cgroup_parent_intent(scope,nonce,rid,ctr,sub,end)
        observer.guard_clock_and_owner("CGROUP_PARENT_MKDIR",end,10**9);need(time.monotonic_ns()<end);os.mkdir(name,0o755,dir_fd=root);observer.guard_clock_and_owner("CGROUP_PARENT_MKDIR_POST",end,10**9)
        fd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=root)
        pi=ident(fd);need(pi[0]==rid[0] and pi[2]==rid[2] and pi[1]!=rid[1] and key(os.fstat(fd))==key(os.stat(name,dir_fd=root,follow_symlinks=False)))
        empty(fd);no_children(fd)
        need(node(fd,"cgroup.type",1024)==b"domain\n" and r<=tokens(node(fd,"cgroup.controllers",1024)) and tokens(node(fd,"cgroup.subtree_control",1024))==set())
        a=os.stat("cgroup.subtree_control",dir_fd=fd,follow_symlinks=False);need(stat.S_ISREG(a.st_mode) and a.st_uid==a.st_gid==0)
        observer.record_cgroup_control_intent(scope,nonce,pi,control,end)
        observer.guard_clock_and_owner("CGROUP_CONTROL_OPEN",end,10**9);need(time.monotonic_ns()<end);f=os.open("cgroup.subtree_control",os.O_WRONLY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=fd)
        try:
            b=os.fstat(f);need(key(a)==key(b) and mid(f)==pi[2] and ident(fd)==pi)
            observer.guard_clock_and_owner("CGROUP_CONTROL_WRITE",end,10**9);need(time.monotonic_ns()<end and os.write(f,control)==len(control));observer.guard_clock_and_owner("CGROUP_CONTROL_WRITE_POST",end,10**9)
            c=os.fstat(f);s=os.stat("cgroup.subtree_control",dir_fd=fd,follow_symlinks=False)
            need((b.st_dev,b.st_ino,b.st_uid,b.st_gid,b.st_mode)==(c.st_dev,c.st_ino,c.st_uid,c.st_gid,c.st_mode)==(s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode))
        finally:os.close(f)
        need(node(fd,"cgroup.type",1024)==b"domain\n" and tokens(node(fd,"cgroup.subtree_control",1024))==r and root_baseline_fd(root,rid)==baseline)
        need(ident(fd)==pi and ident(root)==rid and key(os.fstat(fd))==key(os.stat(name,dir_fd=root,follow_symlinks=False)))
        empty(fd);no_children(fd)
        observer.capture_cgroup_parent_ready(scope,nonce,rid,pi,ctr,sub,control,end)
        # Transfer retained FDs to owner only on success. No auto-removal on any failure.
        out=(root,fd,rid,pi,ctr,sub);root=None;fd=None;return out
    finally:
        if fd is not None:os.close(fd)
        if root is not None:os.close(root)
PARENT_CHECKS=("PARENT_NAMESPACE","PARENT_ROOT_ID","PARENT_FD_ID","PARENT_NAME_ID","PARENT_ROOT_CONTROLLERS","PARENT_ROOT_SUBTREE","PARENT_ROLE_TYPE","PARENT_ROLE_SUBTREE","PARENT_PASS")
CONTROLLER_NAMES=frozenset((b"cpu",b"memory",b"pids",b"io",b"cpuset",b"hugetlb"))
def projected_tokens(v):
    # Fixed known controller names only; unknown names never exposed.
    try:
        xs=tokens(v)
        return dict(known=sorted(x.decode("ascii") for x in xs&CONTROLLER_NAMES),unknown_count=len(xs-CONTROLLER_NAMES))
    except Exception:return None
def check_parent(scope,nonce,expected_ns,hold,mark=lambda k:None,obs=None):
    mark("PARENT_NAMESPACE");preflight(scope,expected_ns);root,fd,rid,pi,ctr,sub=hold
    mark("PARENT_ROOT_ID");need(ident(root)==rid)
    mark("PARENT_FD_ID");need(ident(fd)==pi)
    mark("PARENT_NAME_ID");need(key(os.fstat(fd))==key(os.stat(parent_path(nonce)[1:],dir_fd=root,follow_symlinks=False)))
    mark("PARENT_ROOT_CONTROLLERS");r=node(root,"cgroup.controllers",1024)
    if obs is not None:obs["root_controllers"]=dict(expected=projected_tokens(ctr),observed=projected_tokens(r),equal=r==ctr)
    need(r==ctr)
    mark("PARENT_ROOT_SUBTREE");r=node(root,"cgroup.subtree_control",1024)
    if obs is not None:obs["root_subtree"]=dict(expected=projected_tokens(sub),observed=projected_tokens(r),equal=r==sub)
    need(r==sub)
    mark("PARENT_ROLE_TYPE");need(node(fd,"cgroup.type",1024)==b"domain\n")
    expected=recognized(ctr,sub);expect_raw=b" ".join(sorted(expected))+b"\n"
    mark("PARENT_ROLE_SUBTREE");r=node(fd,"cgroup.subtree_control",1024)
    if obs is not None:obs["role_subtree"]=dict(expected=projected_tokens(expect_raw),observed=projected_tokens(r),equal=projected_tokens(r)==projected_tokens(expect_raw))
    need(tokens(r)==expected)
    mark("PARENT_PASS");return pi
def retained(scope,nonce,expected_ns,hold):
    check_parent(scope,nonce,expected_ns,hold);root,fd,rid,pi,ctr,sub=hold
    e=node(fd,"cgroup.events",1024);ps=node(fd,"cgroup.procs",65536)
    need(events(e)=={b"populated":0,b"frozen":0} and ps==b"")
    return e,ps
def remove_parent(scope,nonce,expected_ns,hold,observer,end):
    retained(scope,nonce,expected_ns,hold);root,fd,rid,pi,ctr,sub=hold
    no_children(fd);observer.record_cgroup_parent_remove_intent(scope,nonce,pi,end)
    observer.guard_clock_and_owner("CGROUP_PARENT_RMDIR",end,10**9);need(time.monotonic_ns()<end);os.rmdir(parent_path(nonce)[1:],dir_fd=root);observer.guard_clock_and_owner("CGROUP_PARENT_RMDIR_POST",end,10**9)
    try:os.stat(parent_path(nonce)[1:],dir_fd=root,follow_symlinks=False)
    except FileNotFoundError:pass
    else:raise Hold("HOLD_CGROUP_REMOVE")
    need(ident(root)==rid and node(root,"cgroup.controllers",1024)==ctr and node(root,"cgroup.subtree_control",1024)==sub)
    return True
def close_parent(hold):
    root,fd,*_=hold
    try:os.close(fd)
    finally:os.close(root)
