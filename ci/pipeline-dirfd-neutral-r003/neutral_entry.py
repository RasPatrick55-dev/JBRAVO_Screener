"""Fixed fictional-only child; source pins and prior OCI checks are external prerequisites."""
import os,sys,stat,re,hashlib,json,socket,importlib.util,pathlib
STAGE="SOURCE"
def need(v):
    if not v:raise RuntimeError("HOLD")
def read(p,cap):
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        data=bytearray()
        while True:
            b=os.read(fd,min(4096,cap-len(data)+1))
            if not b:break
            data.extend(b);need(len(data)<=cap)
        return bytes(data)
    finally:os.close(fd)
def load(n,pin):
    p="/review/"+n+".py";raw=read(p,65536);need(hashlib.sha256(raw).hexdigest()==pin)
    spec=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(spec);sys.modules[n]=m
    exec(compile(raw,p,"exec"),m.__dict__);return m
def main():
    global STAGE
    need(len(sys.argv)==2 and re.fullmatch("[a-f0-9]{64}",sys.argv[1]) is not None)
    w=load("dirfd_writer","d58139dfbfa9cdba214a9282e7930a228ed3eff3dcbd50005a4fdba5eb401408");f=load("neutral_fixture","f6e9123938688fe103bf86f990a6cbd9a7ab2d6f9b54155e2da01ba93ed02ee8")
    STAGE="CONTEXT"
    need(sys.version_info[:3]==(3,12,16) and sys.platform=="linux" and os.uname().machine=="x86_64" and os.getuid()==os.geteuid()==65532 and os.getgid()==os.getegid()==65532 and set(os.getgroups())<={65532})
    need(os.getcwd()=="/review" and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode)
    need(set(os.environ)=={"HOME","TMPDIR","PATH","LANG"} and os.environ["HOME"]==os.environ["TMPDIR"]=="/tmp")
    st=dict(l.split(b":",1) for l in read("/proc/self/status",16384).splitlines() if b":" in l)
    need(st[b"NoNewPrivs"].strip()==b"1" and st[b"Seccomp"].strip()==b"2" and all(int(st[k],16)==0 for k in (b"CapEff",b"CapBnd",b"CapPrm",b"CapInh",b"CapAmb")))
    need({n for _,n in socket.if_nameindex()}=={"lo"} and not os.path.exists("/var/run/docker.sock") and not os.path.exists("/run/podman/podman.sock"))
    need(all(os.statvfs(p).f_flag&os.ST_RDONLY for p in ("/","/review")))
    STAGE="MOUNT"
    table=read("/proc/self/mountinfo",65536)
    proc=[l.split(b" ") for l in table.splitlines() if len(l.split(b" "))>5 and l.split(b" ")[4]==b"/proc"]
    need(len(proc)==1 and proc[0][3]==b"/" and proc[0][proc[0].index(b"-")+1]==b"proc")
    ns=os.stat("/proc/self/ns/mnt");flags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC
    work=os.open("/work",flags)
    try:
        s=os.fstat(work);need(s.st_uid==s.st_gid==65532 and stat.S_IMODE(s.st_mode)==0o700 and not os.listdir(work))
        mid=w.parse_fdinfo(read("/proc/self/fdinfo/"+str(work),1024));w.parse_mountinfo(table,mid,(os.major(s.st_dev),os.minor(s.st_dev)))
        need(os.statvfs("/work").f_blocks*os.statvfs("/work").f_frsize<=64*1024*1024)
        os.umask(0o077);os.mkdir("fixture-parent",0o700,dir_fd=work);parent=os.open("fixture-parent",flags,dir_fd=work)
        try:
            p=os.fstat(parent);pid=(p.st_dev,p.st_ino,p.st_uid,p.st_gid,stat.S_IMODE(p.st_mode));need(pid[2:]==(65532,65532,0o700) and w.parse_fdinfo(read("/proc/self/fdinfo/"+str(parent),1024))==mid)
            def factory(fd,name):
                need(fd==parent and name in tuple("jbravo-qa-91a6b3d1e2f0489c83da60b725e4f0a"+c for c in "012345"));return w.LinuxDirfdAdapter(parent,pid,name,65532,65532,mid)
            STAGE="FIXTURE";result=f.run_fixture(w,factory,parent,"91a6b3d1e2f0489c83da60b725e4f0a0")
            STAGE="FINAL";need(set(os.listdir(work))=={"fixture-parent"} and w.parse_mountinfo(read("/proc/self/mountinfo",65536),mid,(os.major(s.st_dev),os.minor(s.st_dev)))==mid)
            now=os.stat("/proc/self/ns/mnt");need((ns.st_dev,ns.st_ino)==(now.st_dev,now.st_ino))
        finally:os.close(parent)
    finally:os.close(work)
    return {"status":"DIRFD_NEUTRAL_PASS","scope_sha256":sys.argv[1],**result,"operational_authority":False}
if __name__=="__main__":
    try:print(json.dumps(main(),sort_keys=True,separators=(",",":")))
    except Exception:print(json.dumps({"status":"HOLD_NO_RETRY","stage":STAGE,"operational_authority":False},sort_keys=True,separators=(",",":")));raise SystemExit(2)
