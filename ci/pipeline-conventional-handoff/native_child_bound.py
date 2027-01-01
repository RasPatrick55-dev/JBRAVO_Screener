"""Fixed fictional native child. Inert until external reviewed launch integration."""
import hashlib,json,os,re,socket,stat,sys
from handoff_contract import PAYLOAD,PAY_SHA,need,view
from native_mount_policy import parse
ACTUAL_OWNER_SCOPE_SHA=None
EXPECTED_SUBTREE=None
ROOT="/handoff"
LEAF="fictional-v1.txt"
UID=65532
def bounded(fd,cap):
    out=bytearray()
    while True:
        b=os.read(fd,min(4096,cap-len(out)+1))
        if not b:return bytes(out)
        out.extend(b);need(len(out)<=cap)
def proc(path,cap):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:return bounded(fd,cap)
    finally:os.close(fd)
def strict_status(raw):
    o={}
    for line in raw.splitlines():
        if b":" in line:
            k,v=line.split(b":",1);need(k not in o);o[k]=v.strip()
    need(o[b"NoNewPrivs"]==b"1" and o[b"Seccomp"]==b"2")
    for k in (b"CapEff",b"CapBnd",b"CapPrm",b"CapInh",b"CapAmb"):need(re.fullmatch(rb"[0-9a-fA-F]+",o[k]) and int(o[k],16)==0)
def context():
    need(sys.version_info[:3]==(3,12,16) and sys.platform=="linux" and os.uname().machine=="x86_64")
    need(os.getuid()==os.geteuid()==os.getgid()==os.getegid()==UID and set(os.getgroups())<={UID})
    need(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode and os.getcwd()=="/review")
    need(set(os.environ)=={"HOME","TMPDIR","PATH","LANG"} and os.environ["HOME"]==os.environ["TMPDIR"]=="/tmp" and os.environ["PATH"]=="/usr/local/bin:/usr/bin:/bin" and os.environ["LANG"]=="C.UTF-8")
    strict_status(proc("/proc/self/status",16384))
    need({n for _,n in socket.if_nameindex()}=={"lo"})
    need(not os.path.exists("/var/run/docker.sock") and not os.path.exists("/run/podman/podman.sock"))
    need(all(os.statvfs(p).f_flag&os.ST_RDONLY for p in ("/","/review")))
def namespace(table):
    rows=[l.split(b" ") for l in table.splitlines() if len(l.split(b" "))>5 and l.split(b" ")[4]==b"/proc"]
    need(len(rows)==1 and rows[0][3]==b"/" and rows[0][rows[0].index(b"-")+1]==b"proc")
    s=os.stat("/proc/self/ns/mnt");return (s.st_dev,s.st_ino)
def root_record(s):
    need(stat.S_ISDIR(s.st_mode) and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))==(UID,UID,0o700))
    return dict(device=s.st_dev,inode=s.st_ino,uid=s.st_uid,gid=s.st_gid,mode=stat.S_IMODE(s.st_mode))
def leaf_meta(s):
    need(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_size==len(PAYLOAD))
    need((s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))==(UID,UID,0o400))
def file_record(s,data):
    leaf_meta(s);need(data==PAYLOAD)
    return dict(device=s.st_dev,inode=s.st_ino,uid=s.st_uid,gid=s.st_gid,mode=stat.S_IMODE(s.st_mode),nlink=s.st_nlink,bytes=s.st_size,sha256=hashlib.sha256(data).hexdigest())
def key(s):return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def mount_view(fd,role):
    table=proc("/proc/self/mountinfo",65536);n=namespace(table);s=os.fstat(fd);r=root_record(s)
    mi=parse(table,proc("/proc/self/fdinfo/"+str(fd),1024),ROOT.encode(),(os.major(s.st_dev),os.minor(s.st_dev)),role=="READER",EXPECTED_SUBTREE)
    v=os.fstatvfs(fd)
    need(bool(v.f_flag&os.ST_RDONLY)==(role=="READER") and v.f_frsize>0 and v.f_blocks>0 and v.f_files>0)
    t=os.lstat(ROOT);need((s.st_dev,s.st_ino)==(t.st_dev,t.st_ino) and root_record(t)==r)
    return n,mi,r
def leaf_mount(fd,mid):
    raw=proc("/proc/self/fdinfo/"+str(fd),1024)
    lines=[x[len(b"mnt_id:"):].strip() for x in raw.splitlines() if x.startswith(b"mnt_id:")]
    need(len(lines)==1 and lines[0]==str(mid).encode("ascii"))
def read_leaf(root,mid):
    need(os.listdir(root)==[LEAF])
    named=os.stat(LEAF,dir_fd=root,follow_symlinks=False);leaf_meta(named)
    f=os.open(LEAF,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=root)
    try:
        leaf_mount(f,mid);before=os.fstat(f);leaf_meta(before);need(key(named)==key(before));data=bounded(f,len(PAYLOAD));after=os.fstat(f);leaf_mount(f,mid)
        need(key(before)==key(after)==key(os.stat(LEAF,dir_fd=root,follow_symlinks=False)))
        return file_record(after,data)
    finally:os.close(f)
def bound_role(role,scope,expected_root):
    # Real adapter must first substitute a reviewed immutable source/authority
    # seal and external supervisor; never accept caller-governed root paths.
    need(ACTUAL_OWNER_SCOPE_SHA is not None and scope==ACTUAL_OWNER_SCOPE_SHA and type(expected_root)is dict)
    need(role in ("WRITER","READER") and type(scope)is str and re.fullmatch(r"[a-f0-9]{64}",scope))
    need(scope==ACTUAL_OWNER_SCOPE_SHA)
    context();os.umask(0o077)
    root=os.open(ROOT,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        first=mount_view(root,role);need(first[2]==expected_root);written=None
        if role=="WRITER":
            need(os.listdir(root)==[])
            fd=os.open(LEAF,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=root)
            try:
                leaf_mount(fd,first[1]);s=os.fstat(fd);need(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_size==0 and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))==(UID,UID,0o600) and s.st_dev==first[2]["device"] and s.st_ino!=first[2]["inode"])
                offset=0
                while offset<len(PAYLOAD):
                    n=os.write(fd,PAYLOAD[offset:]);need(0<n<=len(PAYLOAD)-offset);offset+=n
                os.fchmod(fd,0o400);os.fsync(fd)
                leaf_mount(fd,first[1]);written=os.fstat(fd);need(key(written)==key(os.stat(LEAF,dir_fd=root,follow_symlinks=False)))
            finally:os.close(fd)
            os.fsync(root)
        f=read_leaf(root,first[1]);last=mount_view(root,role);need(first==last and os.listdir(root)==[LEAF])
        if written is not None:need((written.st_dev,written.st_ino)==(f["device"],f["inode"]))
        result=dict(role=role,namespace=list(last[0]),mount_id=last[1],root=last[2],file=f,noexec=True,nosuid=True,nodev=True,private=True,readonly=role=="READER",exact_entries=True)
        need(result["root"]["device"]==f["device"] and result["root"]["inode"]!=f["inode"])
        # External controller hashes canonical raw child bytes; no self-hash.
        return dict(scope_sha256=scope,view=result,status="FICTIONAL_NATIVE_ROLE_PASS",authority=False)
    finally:os.close(root)
if __name__=="__main__":
    # No executable activation in this frozen source.
    raise SystemExit("HOLD_NATIVE_HANDOFF_ACTUAL_SCOPE_UNBOUND")
