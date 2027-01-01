"""Prospective independent pidfd observer. Only exact mapped init/conmon PIDs."""
import os,re,select,stat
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
def executable(pid,expected):
    need(type(expected)is str and expected in ("/usr/bin/conmon","/usr/bin/crun","/usr/bin/catatonit"))
    p="/proc/"+str(pid)+"/exe";link=os.readlink(p);need(len(link)<=256 and link==expected)
    x=os.stat(p);y=os.lstat(expected)
    need(stat.S_ISREG(y.st_mode) and y.st_uid==0 and not y.st_mode&0o022 and (x.st_dev,x.st_ino)==(y.st_dev,y.st_ino))
    return (x.st_dev,x.st_ino)
def open_exact(scope,pid,expected_exe):
    need(ACTUAL_SEAL is not None and scope==ACTUAL_SEAL and type(pid)is int and pid>0)
    p="/proc/"+str(pid);a=os.lstat(p);need(stat.S_ISDIR(a.st_mode))
    start=stat_start(proc(p+"/stat",4096),pid);ex=executable(pid,expected_exe)
    fd=os.pidfd_open(pid,0)
    try:
        need(fdinfo_pid(proc("/proc/self/fdinfo/"+str(fd),1024))==pid and not poll_exited(fd))
        b=os.lstat(p);need((a.st_dev,a.st_ino)==(b.st_dev,b.st_ino) and stat_start(proc(p+"/stat",4096),pid)==start and executable(pid,expected_exe)==ex)
        x=os.fstat(fd);return fd,(x.st_dev,x.st_ino),start,(a.st_dev,a.st_ino),ex
    except BaseException:os.close(fd);raise
def post_exit(scope,held,pid):
    need(ACTUAL_SEAL is not None and scope==ACTUAL_SEAL)
    fd,identity,*_=held;x=os.fstat(fd);need((x.st_dev,x.st_ino)==identity)
    need(poll_exited(fd) and fdinfo_pid(proc("/proc/self/fdinfo/"+str(fd),1024)) in (pid,-1))
    # Non-child pidfd POLLIN proves exit observation, not waitid child reaping.
    return "EXACT_PIDFD_EXIT_OBSERVED_NOT_CHILD_REAP"
def close(held):os.close(held[0])
