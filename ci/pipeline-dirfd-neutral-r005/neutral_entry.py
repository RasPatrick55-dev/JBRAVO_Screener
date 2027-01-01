"""Fixed fictional-only child; source pins and prior OCI checks are external prerequisites."""
import os,sys,stat,re,hashlib,json,socket,importlib.util,pathlib
STAGE="SOURCE"
CHECK="ARGV"
class PredicateRefused(RuntimeError):pass
def mark(check):
    global CHECK
    CHECK=check
def need(v):
    if not v:raise PredicateRefused("HOLD")
def test(check,fn):
    mark(check);need(fn())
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
    mark("WRITER_SOURCE");w=load("dirfd_writer","d58139dfbfa9cdba214a9282e7930a228ed3eff3dcbd50005a4fdba5eb401408")
    mark("FIXTURE_SOURCE");f=load("neutral_fixture","29461189d69e15eb759565c0f763cfe004a8319e2e4a58ad22835550296d3a8b")
    STAGE="CONTEXT"
    test("PYTHON_VERSION",lambda:sys.version_info[:3]==(3,12,16))
    test("PLATFORM",lambda:sys.platform=="linux")
    test("ARCHITECTURE",lambda:os.uname().machine=="x86_64")
    test("UID",lambda:os.getuid()==os.geteuid()==65532)
    test("GID",lambda:os.getgid()==os.getegid()==65532)
    test("GROUPS",lambda:set(os.getgroups())<={65532})
    test("CWD",lambda:os.getcwd()=="/review")
    test("ISOLATED",lambda:sys.flags.isolated)
    test("NO_SITE",lambda:sys.flags.no_site)
    test("NO_BYTECODE",lambda:sys.flags.dont_write_bytecode)
    test("ENV_KEYS",lambda:set(os.environ)=={"HOME","TMPDIR","PATH","LANG"})
    test("HOME",lambda:os.environ["HOME"]=="/tmp")
    test("TMPDIR",lambda:os.environ["TMPDIR"]=="/tmp")
    test("PATH",lambda:os.environ["PATH"]=="/usr/local/bin:/usr/bin:/bin")
    test("LANG",lambda:os.environ["LANG"]=="C.UTF-8")
    mark("PROC_STATUS_READ");st=dict(l.split(b":",1) for l in read("/proc/self/status",16384).splitlines() if b":" in l)
    test("NO_NEW_PRIVS",lambda:st[b"NoNewPrivs"].strip()==b"1")
    test("SECCOMP",lambda:st[b"Seccomp"].strip()==b"2")
    for label,key in (("CAP_EFF",b"CapEff"),("CAP_BND",b"CapBnd"),("CAP_PRM",b"CapPrm"),("CAP_INH",b"CapInh"),("CAP_AMB",b"CapAmb")):
        test(label,lambda:int(st[key],16)==0)
    test("NETWORK_INTERFACES",lambda:{n for _,n in socket.if_nameindex()}=={"lo"})
    test("DOCKER_SOCKET_ABSENT",lambda:not os.path.exists("/var/run/docker.sock"))
    test("PODMAN_SOCKET_ABSENT",lambda:not os.path.exists("/run/podman/podman.sock"))
    test("ROOT_READONLY",lambda:os.statvfs("/").f_flag&os.ST_RDONLY)
    test("REVIEW_READONLY",lambda:os.statvfs("/review").f_flag&os.ST_RDONLY)
    STAGE="MOUNT"
    mark("MOUNTINFO_READ");table=read("/proc/self/mountinfo",65536)
    mark("PROCFS_IDENTITY");proc=[l.split(b" ") for l in table.splitlines() if len(l.split(b" "))>5 and l.split(b" ")[4]==b"/proc"]
    need(len(proc)==1 and proc[0][3]==b"/" and proc[0][proc[0].index(b"-")+1]==b"proc")
    mark("MOUNT_NAMESPACE");ns=os.stat("/proc/self/ns/mnt");flags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC
    mark("WORK_OPEN");work=os.open("/work",flags)
    try:
        mark("WORK_OWNER");s=os.fstat(work);need(s.st_uid==s.st_gid==65532)
        test("WORK_MODE",lambda:stat.S_IMODE(s.st_mode)==0o700)
        test("WORK_EMPTY",lambda:not os.listdir(work))
        mark("WORK_FD_MOUNT");mid=w.parse_fdinfo(read("/proc/self/fdinfo/"+str(work),1024));mark("WORK_MOUNTINFO");w.parse_mountinfo(table,mid,(os.major(s.st_dev),os.minor(s.st_dev)))
        mark("WORK_SIZE");need(os.statvfs("/work").f_blocks*os.statvfs("/work").f_frsize<=64*1024*1024)
        mark("PARENT_MKDIR");os.umask(0o077);os.mkdir("fixture-parent",0o700,dir_fd=work);mark("PARENT_OPEN");parent=os.open("fixture-parent",flags,dir_fd=work)
        try:
            mark("PARENT_OWNER_MODE");p=os.fstat(parent);pid=(p.st_dev,p.st_ino,p.st_uid,p.st_gid,stat.S_IMODE(p.st_mode));need(pid[2:]==(65532,65532,0o700));mark("PARENT_FD_MOUNT");need(w.parse_fdinfo(read("/proc/self/fdinfo/"+str(parent),1024))==mid)
            def factory(fd,name):
                need(fd==parent and name in tuple("jbravo-qa-91a6b3d1e2f0489c83da60b725e4f0a"+c for c in "012345"));return w.LinuxDirfdAdapter(parent,pid,name,65532,65532,mid)
            STAGE="FIXTURE";mark("FIXTURE_INPUT");result=f.run_fixture(w,factory,parent,"91a6b3d1e2f0489c83da60b725e4f0a0",mark)
            STAGE="FINAL";test("WORK_ROOT_SET",lambda:set(os.listdir(work))=={"fixture-parent"});mark("WORK_MOUNTINFO");need(w.parse_mountinfo(read("/proc/self/mountinfo",65536),mid,(os.major(s.st_dev),os.minor(s.st_dev)))==mid)
            mark("MOUNT_NAMESPACE");now=os.stat("/proc/self/ns/mnt");need((ns.st_dev,ns.st_ino)==(now.st_dev,now.st_ino))
        finally:os.close(parent)
    finally:os.close(work)
    return {"status":"DIRFD_NEUTRAL_PASS","scope_sha256":sys.argv[1],**result,"operational_authority":False}
if __name__=="__main__":
    try:print(json.dumps(main(),sort_keys=True,separators=(",",":")))
    except Exception as exc:print(json.dumps({"status":"HOLD_NO_RETRY","stage":STAGE,"check":CHECK,"check_status":"REFUSED" if isinstance(exc,PredicateRefused) else "ERROR_OR_HOLD","operational_authority":False},sort_keys=True,separators=(",",":")));raise SystemExit(2)
