"""Prospective independent pidfd observer. Only exact mapped init/conmon PIDs."""
import os,re,select,stat,hashlib
from handoff_contract import need
from native_child import proc
from pid_cgroup_policy import stat_start
ACTUAL_SEAL=None
def fdinfo_pid(raw):
    need(type(raw)is bytes and 0<len(raw)<=1024 and raw.endswith(b"\n"))
    rows=[x[len(b"Pid:"):].strip() for x in raw.splitlines() if x.startswith(b"Pid:")]
    need(len(rows)==1 and re.fullmatch(rb"-1|[1-9][0-9]*",rows[0]))
    return int(rows[0])
def poll_exited(fd):
    p=select.poll();p.register(fd,select.POLLIN)
    r=p.poll(0)
    if not r:return False
    need(len(r)==1 and r[0][0]==fd and r[0][1]&select.POLLIN and not r[0][1]&(select.POLLERR|select.POLLNVAL))
    return True
CRUN_VERSION="1.14.1-1"
CRUN_MEMFD="/memfd:crun_cloned:/proc/self/exe (deleted)"
def crun_kind(link,same_inode,readonly,seals):
    need(type(link)is str and len(link)<=256 and type(same_inode)is bool and type(readonly)is bool)
    if link=="/usr/bin/crun" and same_inode:return "STOCK"
    # Upstream exact detached read-only bind form; no arbitrary target lookup.
    if (link=="/" or re.fullmatch(r"/tmp/crun[.][A-Za-z0-9]{6} [(]deleted[)]",link)) and same_inode and readonly:return "RO_STOCK_CLONE"
    if link==CRUN_MEMFD and not same_inode and type(seals)is int and seals==15:return "SEALED_STOCK_MEMFD"
    need(False)
def crun_executable(pid,want,mark):
    import fcntl
    need(type(want)is dict and set(want)=={"bytes","sha256","version"} and want["version"]==CRUN_VERSION and type(want["bytes"])is int and 0<want["bytes"]<=2*1024*1024 and type(want["sha256"])is str and re.fullmatch(r"[a-f0-9]{64}",want["sha256"]))
    stock="/usr/bin/crun";path="/proc/"+str(pid)+"/exe"
    mark("CRUN_STOCK_METADATA");y=os.lstat(stock);need(os.path.realpath(stock)==stock and stat.S_ISREG(y.st_mode) and y.st_uid==y.st_gid==0 and not y.st_mode&0o022 and y.st_size==want["bytes"] and y.st_nlink>=1)
    mark("CRUN_EXE_LINK");link=os.readlink(path);need(type(link)is str and len(link)<=256)
    mark("CRUN_EXE_OPEN");fd=os.open(path,os.O_RDONLY|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        a=os.fstat(fd);same=(a.st_dev,a.st_ino)==(y.st_dev,y.st_ino)
        mark("CRUN_EXE_METADATA");need(stat.S_ISREG(a.st_mode) and a.st_uid==a.st_gid==0 and a.st_size==want["bytes"] and a.st_mode&0o111 and (a.st_dev,a.st_ino)==(os.stat(path).st_dev,os.stat(path).st_ino))
        seals=None
        if link==CRUN_MEMFD:
            mark("CRUN_EXE_SEALS");need(a.st_nlink==0);seals=fcntl.fcntl(fd,fcntl.F_GET_SEALS)
        mark("CRUN_EXE_KIND");kind=crun_kind(link,same,bool(os.fstatvfs(fd).f_flag&os.ST_RDONLY),seals)
        if kind!="SEALED_STOCK_MEMFD":need(not a.st_mode&0o022)
        mark("CRUN_EXE_HASH");n=0;h=hashlib.sha256()
        while True:
            raw=os.read(fd,min(65536,want["bytes"]-n+1))
            if not raw:break
            n+=len(raw);need(n<=want["bytes"]);h.update(raw)
        need(n==want["bytes"] and h.hexdigest()==want["sha256"])
        def key(x):return (x.st_dev,x.st_ino,x.st_mode,x.st_uid,x.st_gid,x.st_size,x.st_nlink,x.st_mtime_ns,x.st_ctime_ns)
        mark("CRUN_EXE_STABLE");need(key(a)==key(os.fstat(fd))==key(os.stat(path)) and os.readlink(path)==link and key(y)==key(os.lstat(stock)))
        if kind=="SEALED_STOCK_MEMFD":need(fcntl.fcntl(fd,fcntl.F_GET_SEALS)==15)
        if kind=="RO_STOCK_CLONE":need(bool(os.fstatvfs(fd).f_flag&os.ST_RDONLY))
        return (a.st_dev,a.st_ino,kind,want["sha256"])
    finally:os.close(fd)
def executable(pid,expected,crun_pin=None,mark=lambda k:None):
    if expected=="/usr/bin/crun":
        return crun_executable(pid,crun_pin,mark)
    need(type(expected)is str and expected in ("/usr/bin/conmon","/usr/bin/crun","/usr/bin/catatonit"))
    p="/proc/"+str(pid)+"/exe";link=os.readlink(p);need(len(link)<=256 and link==expected)
    x=os.stat(p);y=os.lstat(expected)
    need(stat.S_ISREG(y.st_mode) and y.st_uid==0 and not y.st_mode&0o022 and (x.st_dev,x.st_ino)==(y.st_dev,y.st_ino))
    return (x.st_dev,x.st_ino)
def open_exact(scope,pid,expected_exe,crun_pin=None,mark=lambda k:None):
    need(ACTUAL_SEAL is not None and scope==ACTUAL_SEAL and type(pid)is int and pid>0)
    p="/proc/"+str(pid);a=os.lstat(p);need(stat.S_ISDIR(a.st_mode))
    mark("PID_START");start=stat_start(proc(p+"/stat",4096),pid);ex=executable(pid,expected_exe,crun_pin,mark)
    mark("PIDFD_OPEN");fd=os.pidfd_open(pid,0)
    try:
        mark("PIDFD_IDENTITY");need(fdinfo_pid(proc("/proc/self/fdinfo/"+str(fd),1024))==pid and not poll_exited(fd))
        mark("PID_RECHECK");b=os.lstat(p);need((a.st_dev,a.st_ino)==(b.st_dev,b.st_ino) and stat_start(proc(p+"/stat",4096),pid)==start and executable(pid,expected_exe,crun_pin,mark)==ex)
        mark("PIDFD_RECHECK");need(fdinfo_pid(proc("/proc/self/fdinfo/"+str(fd),1024))==pid and not poll_exited(fd) and stat_start(proc(p+"/stat",4096),pid)==start and (a.st_dev,a.st_ino)==(os.lstat(p).st_dev,os.lstat(p).st_ino))
        x=os.fstat(fd);return fd,(x.st_dev,x.st_ino),start,(a.st_dev,a.st_ino),ex
    except BaseException:os.close(fd);raise
def post_exit(scope,held,pid):
    need(ACTUAL_SEAL is not None and scope==ACTUAL_SEAL)
    fd,identity,*_=held;x=os.fstat(fd);need((x.st_dev,x.st_ino)==identity)
    need(poll_exited(fd) and fdinfo_pid(proc("/proc/self/fdinfo/"+str(fd),1024)) in (pid,-1))
    # Non-child pidfd POLLIN proves exit observation, not waitid child reaping.
    return "EXACT_PIDFD_EXIT_OBSERVED_NOT_CHILD_REAP"
def close(held):os.close(held[0])
