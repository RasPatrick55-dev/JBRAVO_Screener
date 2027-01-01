"""Fixed fresh owned cgroupfs parent; root ancestor controller never written."""
import os,re,stat,time
from handoff_contract import need,Hold
from native_host_bound import preflight
from native_child import proc,bounded,key
from pid_cgroup_policy import parent_path
from cgroup_contract import events
ACTUAL_SEAL=None
CONTROL=b"+cpu +memory +pids"
NEEDED={b"cpu",b"memory",b"pids"}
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
    need(name in ("cgroup.controllers","cgroup.subtree_control","cgroup.events","cgroup.procs"))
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
def new_parent(scope,nonce,expected_ns,observer,end):
    root,rid=root_open(scope,expected_ns);fd=None
    try:
        ctr=node(root,"cgroup.controllers",1024);sub=node(root,"cgroup.subtree_control",1024)
        need(NEEDED<=tokens(ctr) and NEEDED<=tokens(sub));name=parent_path(nonce)[1:]
        # No root ancestor write. One exclusive new parent only.
        observer.record_cgroup_parent_intent(scope,nonce,rid,ctr,sub,end)
        observer.guard_clock_and_owner("CGROUP_PARENT_MKDIR",end,10**9);need(time.monotonic_ns()<end);os.mkdir(name,0o755,dir_fd=root);observer.guard_clock_and_owner("CGROUP_PARENT_MKDIR_POST",end,10**9)
        fd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=root)
        pi=ident(fd);need(pi[0]==rid[0] and pi[2]==rid[2] and pi[1]!=rid[1] and key(os.fstat(fd))==key(os.stat(name,dir_fd=root,follow_symlinks=False)))
        empty(fd);no_children(fd)
        need(NEEDED<=tokens(node(fd,"cgroup.controllers",1024)) and tokens(node(fd,"cgroup.subtree_control",1024))==set())
        a=os.stat("cgroup.subtree_control",dir_fd=fd,follow_symlinks=False);need(stat.S_ISREG(a.st_mode) and a.st_uid==a.st_gid==0)
        observer.record_cgroup_control_intent(scope,nonce,pi,CONTROL,end)
        observer.guard_clock_and_owner("CGROUP_CONTROL_OPEN",end,10**9);need(time.monotonic_ns()<end);f=os.open("cgroup.subtree_control",os.O_WRONLY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=fd)
        try:
            b=os.fstat(f);need(key(a)==key(b) and mid(f)==pi[2] and ident(fd)==pi)
            observer.guard_clock_and_owner("CGROUP_CONTROL_WRITE",end,10**9);need(time.monotonic_ns()<end and os.write(f,CONTROL)==len(CONTROL));observer.guard_clock_and_owner("CGROUP_CONTROL_WRITE_POST",end,10**9)
            c=os.fstat(f);s=os.stat("cgroup.subtree_control",dir_fd=fd,follow_symlinks=False)
            need((b.st_dev,b.st_ino,b.st_uid,b.st_gid,b.st_mode)==(c.st_dev,c.st_ino,c.st_uid,c.st_gid,c.st_mode)==(s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode))
        finally:os.close(f)
        need(tokens(node(fd,"cgroup.subtree_control",1024))==NEEDED and node(root,"cgroup.controllers",1024)==ctr and node(root,"cgroup.subtree_control",1024)==sub)
        need(ident(fd)==pi and ident(root)==rid and key(os.fstat(fd))==key(os.stat(name,dir_fd=root,follow_symlinks=False)))
        empty(fd);no_children(fd)
        observer.capture_cgroup_parent_ready(scope,nonce,rid,pi,ctr,sub,CONTROL,end)
        # Transfer retained FDs to owner only on success. No auto-removal on any failure.
        out=(root,fd,rid,pi,ctr,sub);root=None;fd=None;return out
    finally:
        if fd is not None:os.close(fd)
        if root is not None:os.close(root)
def check_parent(scope,nonce,expected_ns,hold):
    preflight(scope,expected_ns);root,fd,rid,pi,ctr,sub=hold
    need(ident(root)==rid and ident(fd)==pi and key(os.fstat(fd))==key(os.stat(parent_path(nonce)[1:],dir_fd=root,follow_symlinks=False)))
    need(node(root,"cgroup.controllers",1024)==ctr and node(root,"cgroup.subtree_control",1024)==sub and tokens(node(fd,"cgroup.subtree_control",1024))==NEEDED)
    return pi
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
