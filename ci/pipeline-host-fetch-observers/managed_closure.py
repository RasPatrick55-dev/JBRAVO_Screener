"""Conventional systemd scope observation. No cgroup writes/signals."""
import os,re,stat,select,time
from handoff_contract import need,h
ACTUAL_SCOPE="d0c3a88ae9ffe6835fd24479cce3cc9b13c8e6f1a33c7b8bbd022baf5f242405"
def read(fd,cap):
    b=bytearray()
    while True:
        c=os.read(fd,min(4096,cap+1-len(b)))
        if not c:return bytes(b)
        b.extend(c);need(len(b)<=cap)
def small(path,cap,dirfd=None):
    f=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=dirfd)
    try:return read(f,cap)
    finally:os.close(f)
def tick(raw,pid):
    need(type(raw)is bytes and raw.startswith(str(pid).encode()+b" ("))
    tail=raw.rsplit(b") ",1)[1].split();need(len(tail)>=20 and tail[0] not in (b"Z",b"X") and re.fullmatch(rb"[1-9][0-9]*",tail[19]))
    return int(tail[19])
def paths(cid):
    need(h(cid));return ("/machine.slice/libpod-"+cid+".scope","/machine.slice/libpod-conmon-"+cid+".scope")
def membership(raw,expected):
    need(type(raw)is bytes and raw==b"0::"+expected.encode("ascii")+b"\n")
def fdnum(f):
    a=[x.split(b":",1)[1].strip() for x in small("/proc/self/fdinfo/"+str(f),4096).splitlines() if x.startswith(b"Pid:")]
    need(len(a)==1 and re.fullmatch(rb"-1|[1-9][0-9]*",a[0]));return int(a[0])
def exited(f):
    p=select.poll();p.register(f,select.POLLIN);x=p.poll(0)
    if not x:return False
    need(len(x)==1 and x[0][0]==f and x[0][1]&select.POLLIN and not x[0][1]&(select.POLLERR|select.POLLNVAL));return True
def bind_pid(pid,path):
    need(type(pid)is int and pid>0)
    base="/proc/"+str(pid);t=tick(small(base+"/stat",8192),pid);membership(small(base+"/cgroup",1024),path)
    f=os.pidfd_open(pid,0)
    try:
        need(fdnum(f)==pid and not exited(f) and tick(small(base+"/stat",8192),pid)==t);membership(small(base+"/cgroup",1024),path)
        return (pid,t,f,path)
    except BaseException:os.close(f);raise
def same_pid(x):
    p,t,f,path=x;need(fdnum(f)==p and not exited(f) and tick(small("/proc/"+str(p)+"/stat",8192),p)==t);membership(small("/proc/"+str(p)+"/cgroup",1024),path)
def ident(s):
    need(stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==0 and not s.st_mode&0o022)
    return s.st_dev,s.st_ino
def mnt(f):
    a=[x.split(b":",1)[1].strip() for x in small("/proc/self/fdinfo/"+str(f),4096).splitlines() if x.startswith(b"mnt_id:")]
    need(len(a)==1 and re.fullmatch(rb"[1-9][0-9]*",a[0]));return int(a[0])
def cgdir(path):
    f=os.open(path,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:need(ident(os.fstat(f))==ident(os.lstat(path)));return f
    except BaseException:os.close(f);raise
def binding(cid,inspect):
    need(ACTUAL_SCOPE is not None)
    ip,cp=paths(cid);a=inspect["State"];need(a["Pid"]!=a["ConmonPid"])
    r=cgdir("/sys/fs/cgroup");parent=None;owned=[]
    try:
        st=os.fstat(r);mid=mnt(r)
        rows=[l.split(b" ") for l in small("/proc/self/mountinfo",65536).splitlines() if len(l.split(b" "))>6 and l.split(b" ")[4]==b"/sys/fs/cgroup"]
        need(len(rows)==1);row=rows[0];j=row.index(b"-")
        need(row[0]==str(mid).encode() and row[2]==("%d:%d"%(os.major(st.st_dev),os.minor(st.st_dev))).encode() and row[3]==b"/" and row[j+1]==b"cgroup2")
        parent=cgdir("/sys/fs/cgroup/machine.slice");need(mnt(parent)==mid)
        for pid,path,actual in ((a["Pid"],ip,ip+"/container"),(a["ConmonPid"],cp,cp)):
            p=bind_pid(pid,actual);owned.append([p,None,None,path,None,None])
            f=cgdir("/sys/fs/cgroup"+path);owned[-1][1]=f;owned[-1][2]=ident(os.fstat(f));need(mnt(f)==mid)
            leaf=cgdir("/sys/fs/cgroup"+actual);owned[-1][4]=leaf;owned[-1][5]=ident(os.fstat(leaf));need(mnt(leaf)==mid)
            same_pid(p)
        return r,parent,owned
    except BaseException:
        for p,f,_,path,leaf,li in owned:
            os.close(p[2])
            if f is not None:os.close(f)
            if leaf is not None:os.close(leaf)
        if parent is not None:os.close(parent)
        os.close(r);raise
def check_live(b):
    r,parent,owned=b;need(ident(os.fstat(r))==ident(os.lstat("/sys/fs/cgroup")) and ident(os.fstat(parent))==ident(os.lstat("/sys/fs/cgroup/machine.slice")) and mnt(r)==mnt(parent))
    for p,f,i,path,leaf,li in owned:
        same_pid(p);need(ident(os.fstat(f))==i==ident(os.lstat("/sys/fs/cgroup"+path)) and mnt(f)==mnt(r) and ident(os.fstat(leaf))==li==ident(os.lstat("/sys/fs/cgroup"+p[3])) and mnt(leaf)==mnt(r))
def terminal(b,end,guard):
    r,parent,owned=b
    # Conmon finalization can lag wait; passive bounded PIDFD polling only.
    while not all(exited(p[2]) for p,_,_,_,_,_ in owned):
        guard(end,1);need(time.monotonic()<end);time.sleep(.02)
    guard(end,1);need(ident(os.fstat(r))==ident(os.lstat("/sys/fs/cgroup")) and ident(os.fstat(parent))==ident(os.lstat("/sys/fs/cgroup/machine.slice")) and mnt(r)==mnt(parent))
    out=[]
    for p,f,i,scope_path,leaf,li in owned:
        need(fdnum(p[2]) in (p[0],-1))
        path="/sys/fs/cgroup"+scope_path
        try:s=os.lstat(path)
        except FileNotFoundError:
            # Exact scope absent; no historical descendant inference.
            out.append("SCOPE_ABSENT_HISTORICAL_UNKNOWN");continue
        need(ident(s)==ident(os.fstat(f))==i and mnt(f)==mnt(r))
        events=small("cgroup.events",1024,f);procs=small("cgroup.procs",65536,f)
        need(events==b"populated 0\nfrozen 0\n" and procs==b"" and ident(os.lstat(path))==i)
        out.append("SAME_SCOPE_CURRENT_EMPTY")
    need(ident(os.fstat(r))==ident(os.lstat("/sys/fs/cgroup")) and ident(os.fstat(parent))==ident(os.lstat("/sys/fs/cgroup/machine.slice")) and mnt(r)==mnt(parent))
    for (_,f,i,scope_path,leaf,li),status in zip(owned,out):
        path="/sys/fs/cgroup"+scope_path
        if status=="SCOPE_ABSENT_HISTORICAL_UNKNOWN":
            try:os.lstat(path)
            except FileNotFoundError:pass
            else:raise ValueError("HOLD")
        else:
            need(ident(os.lstat(path))==ident(os.fstat(f))==i)
    guard(end,0)
    return {"init":out[0],"conmon":out[1],"both_pidfd_exited":True,"historical_descendant_closure":"UNKNOWN"}
def close(b):
    r,parent,owned=b
    for p,f,_,path,leaf,li in owned:os.close(p[2]);os.close(f);os.close(leaf)
    os.close(parent);os.close(r)
