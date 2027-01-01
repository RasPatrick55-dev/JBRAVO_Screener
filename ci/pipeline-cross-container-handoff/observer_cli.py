"""Independent observer-owned bounded exact CLI launch and reaping."""
import os,sys,stat,time,subprocess,selectors,hashlib,json
from handoff_contract import need,Hold
from native_child import proc
from pid_cgroup_policy import stat_start,unified
from pidfd_observation import fdinfo_pid,poll_exited
ACTUAL_SEAL=None
ENV={"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C","HOME":"/nonexistent"}
# Fixed source starts in trusted observer cgroup; waits before any target exec.
GATE='import os,sys,json,hashlib;f=int(sys.argv[1]);want=sys.argv[2];a=sys.argv[3:];r=json.dumps(a,separators=(",",":"),ensure_ascii=True).encode("ascii");assert hashlib.sha256(r).hexdigest()==want and os.read(f,1)==b"G" and os.read(f,1)==b"";os.close(f);os.execve(a[0],a,{"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C","HOME":"/nonexistent"})'
def sha(b):return hashlib.sha256(b).hexdigest()
def controller_path(nonce):
    import re
    need(type(nonce)is str and re.fullmatch(r"[a-f0-9]{64}",nonce));return "/jbravo-controller-"+nonce
def migrate_exact(fd,pid,path):
    need(type(pid)is int and pid>0 and type(path)is str and path.startswith("/jbravo-controller-"))
    a=os.stat("cgroup.procs",dir_fd=fd,follow_symlinks=False);need(stat.S_ISREG(a.st_mode) and a.st_uid==0)
    f=os.open("cgroup.procs",os.O_WRONLY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=fd)
    try:
        b=os.fstat(f);need((a.st_dev,a.st_ino)==(b.st_dev,b.st_ino));raw=str(pid).encode("ascii");need(os.write(f,raw)==len(raw))
        c=os.stat("cgroup.procs",dir_fd=fd,follow_symlinks=False);need((b.st_dev,b.st_ino)==(c.st_dev,c.st_ino))
    finally:os.close(f)
    need(unified(proc("/proc/"+str(pid)+"/cgroup",1024))==path)
def stderr_categories(raw):
    need(type(raw)is bytes and len(raw)<=131072)
    v=raw.lower()
    table=(("CGROUP",b"cgroup"),("MOUNT",b"mount"),("PERMISSION",b"permission denied"),("PERMISSION",b"operation not permitted"),("INVALID_OPTION",b"unknown flag"),("INVALID_OPTION",b"invalid argument"),("INVALID_OPTION",b"invalid option"),("OCI_RUNTIME",b"oci runtime"),("SECCOMP",b"seccomp"),("STORAGE",b"storage"),("IMAGE",b"image"))
    out=sorted(set(k for k,t in table if t in v))
    return out if out or not v else ["UNKNOWN_NONEMPTY"]

def run(scope,args,end,cap,controller_fd,nonce,guard,observation=None):
    if observation is not None:observation.update(phase="ADMISSION",returncode=None,stdout_bytes=None,stderr_bytes=None,stderr_categories=None)
    def mark(k):
        if observation is not None:observation["phase"]=k

    need(ACTUAL_SEAL is not None and scope==ACTUAL_SEAL and type(args)is list and 0<len(args)<=128 and 0<cap<=131072)
    need(all(type(v)is str and 0<len(v)<=32768 and "\x00" not in v for v in args))
    need(args[0] in ("/usr/bin/env","/usr/bin/dpkg-query","/usr/bin/dpkg","/usr/bin/mount","/usr/bin/umount"))
    guard(end,10**9)
    go_r,go_w=os.pipe2(os.O_CLOEXEC);p=None;pidfd=None;sel=None;out=bytearray();err=bytearray();result="CLIENT_OS_ERROR";rc=None
    try:
        mark("ARGV")
        argv_sha=sha(json.dumps(args,separators=(",",":"),ensure_ascii=True).encode("ascii"))
        mark("SPAWN")
        p=subprocess.Popen(["/usr/bin/python3.12","-I","-B","-S","-c",GATE,str(go_r),argv_sha,*args],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=ENV,cwd="/",close_fds=True,pass_fds=(go_r,))
        os.close(go_r);go_r=None
        pid=p.pid;start=stat_start(proc("/proc/"+str(pid)+"/stat",4096),pid)
        mark("PIDFD")
        pidfd=os.pidfd_open(pid,0);need(fdinfo_pid(proc("/proc/self/fdinfo/"+str(pidfd),1024))==pid and not poll_exited(pidfd))
        mark("MIGRATE")
        guard(end,10**9);migrate_exact(controller_fd,pid,controller_path(nonce))
        need(stat_start(proc("/proc/"+str(pid)+"/stat",4096),pid)==start and not poll_exited(pidfd))
        mark("GO")
        guard(end,10**9);need(os.write(go_w,b"G")==1);os.close(go_w);go_w=None
        mark("OUTPUT")
        sel=selectors.DefaultSelector()
        for stream,buf in ((p.stdout,out),(p.stderr,err)):
            os.set_blocking(stream.fileno(),False);sel.register(stream,selectors.EVENT_READ,buf)
        while sel.get_map():
            guard(end,0);left=(end-time.monotonic_ns())/1e9
            if left<=0:result="CLIENT_TIMEOUT";raise Hold("HOLD_CLI_TIMEOUT")
            for k,_ in sel.select(min(left,0.1)):
                try:v=os.read(k.fileobj.fileno(),min(4096,cap-len(k.data)+1))
                except BlockingIOError:continue
                if not v:sel.unregister(k.fileobj)
                else:k.data.extend(v);need(len(k.data)<=cap)
        guard(end,0);left=(end-time.monotonic_ns())/1e9;need(left>0)
        mark("WAIT")
        rc=p.wait(timeout=left)
        if observation is not None:observation.update(returncode=rc,stdout_bytes=len(out),stderr_bytes=len(err),stderr_categories=stderr_categories(bytes(err)))
        need(poll_exited(pidfd));result="RETURNED_ZERO" if rc==0 else "RETURNED_NONZERO";guard(end,0)
        d=dict(result=result,returncode=rc,stdout_bytes=len(out),stderr_bytes=len(err),output_cap_ok=True)
        mark("RETURNED");need(rc==0)
        # Private typed exact direct subprocess closure; not whole role closure.
        return bytes(out),d,dict(argv_sha256=argv_sha,stdout_eof=True,stderr_eof=True,exit=0,pidfd_exit=True,owned_reaped=True)
    finally:
        for f in (go_r,go_w):
            if f is not None:os.close(f)
        if sel is not None:sel.close()
        if p is not None:
            if p.poll() is None:
                # Exact own gated CLI only; never signal role/container or arbitrary PID.
                p.kill()
                try:p.wait(timeout=max(0,min(1,(end-time.monotonic_ns())/1e9)))
                except subprocess.TimeoutExpired:pass
            p.stdout.close();p.stderr.close()
        if pidfd is not None:os.close(pidfd)
