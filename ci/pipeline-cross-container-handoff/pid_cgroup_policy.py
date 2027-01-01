"""Exact prospective PID/cgroup-v2 mapping; no runtime observation here."""
import re,os,stat
from handoff_contract import need
from native_child import bounded
ACTUAL_SEAL=None
def parent_path(nonce):
    need(type(nonce)is str and re.fullmatch(r"[a-f0-9]{64}",nonce))
    return "/jbravo-handoff-"+nonce
def stat_start(raw,pid):
    need(type(pid)is int and pid>0 and type(raw)is bytes and 0<len(raw)<=4096 and raw.endswith(b"\n"))
    a=raw.rfind(b")");need(a>0 and raw.startswith(str(pid).encode()+b" (") and raw[a+1:a+2]==b" ")
    f=raw[a+2:].split();need(len(f)>=20 and re.fullmatch(rb"[A-Za-z]",f[0]) and re.fullmatch(rb"[1-9][0-9]*",f[19]))
    return int(f[19])
def unified(raw):
    need(type(raw)is bytes and 0<len(raw)<=1024 and raw.endswith(b"\n"))
    m=re.fullmatch(rb"0::(/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*)\n",raw)
    need(m is not None)
    path=m[1].decode("ascii");need(all(x not in (".","..") for x in path.split("/")[1:]));return path
def exact_membership(nonce,cid,oci_path,cgroup_raw):
    need(type(cid)is str and re.fullmatch(r"[a-f0-9]{64}",cid))
    parent=parent_path(nonce);actual=unified(cgroup_raw)
    # cgroupfs direct absolute path ONLY; actual generated path must match
    # exact observed unified membership, never infer a systemd colon spelling.
    need(type(oci_path)is str and actual==oci_path and actual.startswith(parent+"/"))
    suffix=actual[len(parent)+1:]
    need(suffix=="libpod-"+cid)
    return "/sys/fs/cgroup"+actual
def native_mapping(scope,nonce,cid,pid,oci_path):
    need(ACTUAL_SEAL is not None and scope==ACTUAL_SEAL and type(pid)is int and pid>0)
    flags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC
    procfd=os.open("/proc",flags)
    try:
        name=str(pid);fd=os.open(name,flags,dir_fd=procfd)
        try:
            d=os.fstat(fd);need(stat.S_ISDIR(d.st_mode))
            def same():
                a=os.fstat(fd);b=os.stat(name,dir_fd=procfd,follow_symlinks=False)
                need((a.st_dev,a.st_ino)==(b.st_dev,b.st_ino)==(d.st_dev,d.st_ino))
            def read(n,cap):
                a=os.stat(n,dir_fd=fd,follow_symlinks=False);need(stat.S_ISREG(a.st_mode))
                x=os.open(n,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=fd)
                try:
                    b=os.fstat(x);need(stat.S_ISREG(b.st_mode) and (a.st_dev,a.st_ino)==(b.st_dev,b.st_ino));raw=bounded(x,cap)
                    c=os.stat(n,dir_fd=fd,follow_symlinks=False);need((c.st_dev,c.st_ino)==(b.st_dev,b.st_ino));return raw
                finally:os.close(x)
            same();a=stat_start(read("stat",4096),pid)
            raw=read("cgroup",1024);b=stat_start(read("stat",4096),pid);same()
            need(a==b);path=exact_membership(nonce,cid,oci_path,raw)
            return path,a,(d.st_dev,d.st_ino)
        finally:os.close(fd)
    finally:os.close(procfd)
