"""One bounded trusted-stock unprivileged preflight observer. No root effects."""
import os,sys,subprocess,selectors,time,json,hashlib
ACTUAL_SCOPE=None
ENV={"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C","HOME":"/nonexistent"}
GATE='import os,sys,json,hashlib;f=int(sys.argv[1]);want=sys.argv[2];a=sys.argv[3:];assert hashlib.sha256(json.dumps(a,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()==want and os.read(f,1)==b"G" and os.read(f,1)==b"";os.close(f);os.execve(a[0],a,{"PATH":"/usr/bin:/bin","LANG":"C","LC_ALL":"C","HOME":"/nonexistent"})'
class Hold(ValueError):pass
def need(v):
    if not v:raise Hold("HOLD_PREFLIGHT")
TOOLS=(("dpkg-query","/usr/bin/dpkg-query","dpkg"),("dpkg","/usr/bin/dpkg","dpkg"),("env","/usr/bin/env","coreutils"),("unshare","/usr/bin/unshare","util-linux"),("mount","/usr/bin/mount","mount"),("umount","/usr/bin/umount","mount"),("python","/usr/bin/python3.12","python3.12-minimal"))
def plan():
    out=[];seen=set()
    for _,path,pkg in TOOLS:
        out.append((("/usr/bin/dpkg-query","-S",path),4096))
        if pkg not in seen:
            seen.add(pkg);out.extend(((("/usr/bin/dpkg-query","-W","-f=${Version}",pkg),4096),(("/usr/bin/dpkg-query","--no-pager","--control-show",pkg,"md5sums"),1024*1024),(("/usr/bin/dpkg","--no-pager","--verify-format=rpm","--verify",pkg),8192)))
    return tuple(out)
class PreflightPort:
    def __init__(self,scope,end_ns,guard):
        need(ACTUAL_SCOPE is not None and scope==ACTUAL_SCOPE and os.getuid()==os.geteuid()>0)
        self.end=end_ns;self.guard=guard;self.plan=plan();self.index=0
    def readonly(self,args,cap):
        need(self.index<len(self.plan) and (tuple(args),cap)==self.plan[self.index]);self.index+=1;self.guard()
        r,w=os.pipe2(os.O_CLOEXEC);p=None;pidfd=None;sel=None;out=bytearray();err=bytearray()
        try:
            a=list(args);digest=hashlib.sha256(json.dumps(a,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()
            p=subprocess.Popen(["/usr/bin/python3.12","-I","-B","-S","-c",GATE,str(r),digest,*a],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=ENV,cwd="/",close_fds=True,pass_fds=(r,))
            os.close(r);r=None
            pidfd=os.pidfd_open(p.pid,0)
            import select
            poll=select.poll();poll.register(pidfd,select.POLLIN);need(not poll.poll(0));self.guard();need(os.write(w,b"G")==1);os.close(w);w=None
            sel=selectors.DefaultSelector()
            for stream,b in ((p.stdout,out),(p.stderr,err)):os.set_blocking(stream.fileno(),False);sel.register(stream,selectors.EVENT_READ,b)
            while sel.get_map():
                self.guard();left=(self.end-time.monotonic_ns())/1e9;need(left>0)
                for k,_ in sel.select(min(left,0.1)):
                    try:v=os.read(k.fileobj.fileno(),min(4096,cap-len(k.data)+1))
                    except BlockingIOError:continue
                    if not v:sel.unregister(k.fileobj)
                    else:k.data.extend(v);need(len(k.data)<=cap)
            left=(self.end-time.monotonic_ns())/1e9;need(left>0);rc=p.wait(timeout=left);self.guard()
            need(poll.poll(0) and rc==0)
            # Conditional exact fixed stock unprivileged dpkg-query/dpkg trust,
            # no arbitrary child source or alternate executable accepted.
            return dict(result="RETURNED",returncode=rc,stdout_bytes=len(out),stderr_bytes=len(err),stdout=bytes(out),stderr=bytes(err),owned_reaped=True,no_unknown_descendants=True)
        finally:
            for f in (r,w,pidfd):
                if f is not None:os.close(f)
            if sel is not None:sel.close()
            if p is not None:
                if p.poll() is None:
                    p.kill()
                    try:p.wait(timeout=1)
                    except subprocess.TimeoutExpired:pass
                p.stdout.close();p.stderr.close()
