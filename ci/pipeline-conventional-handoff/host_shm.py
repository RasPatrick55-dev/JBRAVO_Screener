"""Fixed privileged helper only for this trusted disposable VM fictional fixture.
No cgroup writes, mount, setns, unlink, environmental inheritance, or general path.
"""
import os,stat,sys,re,json,hashlib,base64,time
ACTUAL_SCOPE=None
BASE="/dev/shm"
PAY=b"JBRAVO synthetic handoff fixture v1\n"
UID=65532
def need(v):
    if not v:raise ValueError("HOLD")
def h(b):return hashlib.sha256(b).hexdigest()
def canon(x):return (json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode("ascii")
def key(s):return (s.st_dev,s.st_ino,s.st_mode,s.st_uid,s.st_gid,s.st_size,s.st_nlink,s.st_ctime_ns,s.st_mtime_ns)
def bounded(f,cap):
    b=bytearray()
    while True:
        c=os.read(f,min(4096,cap+1-len(b)))
        if not c:return bytes(b)
        b.extend(c);need(len(b)<=cap)
def proc(path,cap):
    f=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:return bounded(f,cap)
    finally:os.close(f)
def mid(f):
    a=[l.split(b":",1)[1].strip() for l in proc("/proc/self/fdinfo/"+str(f),1024).splitlines() if l.startswith(b"mnt_id:")]
    need(len(a)==1 and re.fullmatch(rb"[1-9][0-9]*",a[0]));return int(a[0])
def mount_record(table,midnum,device,nonce):
    need(type(nonce)is str and re.fullmatch(r"[0-9a-f]{64}",nonce) is not None and type(table)is bytes and 0<len(table)<=65536 and table.endswith(b"\n"))
    root=b"/jbravo-handoff-"+nonce.encode();path=b"/dev/shm"+root;dev=("%d:%d"%device).encode()
    allrows=[l.split(b" ") for l in table.splitlines()]
    for q in allrows:
        need(len(q)>6 and b"" not in q and b"-" in q)
        # No same-subtree alias or nested mount in the provider namespace.
        need(not(q[4]==path or q[4].startswith(path+b"/")))
        need(not(q[2]==dev and (q[3]==root or q[3].startswith(root+b"/"))))
    rows=[q for q in allrows if q[4]==b"/dev/shm"]
    need(len(rows)==1);r=rows[0];i=r.index(b"-");need(i>=6 and len(r)==i+4 and r[0]==str(midnum).encode() and r[2]==("%d:%d"%device).encode() and r[3]==b"/" and r[i+1:i+3]==[b"tmpfs",b"tmpfs"])
    o=r[5].split(b",");need(len(o)==len(set(o)) and all(re.fullmatch(rb"[a-z][a-z0-9_-]*(?:=[a-zA-Z0-9._:-]+)?",x) is not None for x in o) and {b"rw",b"nodev",b"nosuid"}<=set(o) and not {b"ro",b"dev",b"suid"}&set(o) and not {b"exec",b"noexec"}<=set(o))
    # Parent mount can have ordinary provider propagation. Child bind must be rprivate.
    return (midnum,device,"HOST_NOEXEC_OBSERVED" if b"noexec" in o else "HOST_EXEC_NOT_PROHIBITED")
def base_probe(nonce):
    d=os.open(BASE,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        a=os.fstat(d);need(stat.S_ISDIR(a.st_mode) and a.st_uid==a.st_gid==0 and stat.S_IMODE(a.st_mode)==0o1777 and key(a)==key(os.lstat(BASE)))
        m=mid(d);dev=(os.major(a.st_dev),os.minor(a.st_dev));x=mount_record(proc("/proc/self/mountinfo",65536),m,dev,nonce)
        need(mid(d)==m and key(a)==key(os.fstat(d))==key(os.lstat(BASE)))
        return x
    finally:os.close(d)
def root_rec(s):
    need(stat.S_ISDIR(s.st_mode) and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))==(UID,UID,0o700))
    return dict(device=s.st_dev,inode=s.st_ino,uid=UID,gid=UID,mode=0o700)
def named_file(root,m):
    name="fictional-v1.txt"
    def meta(s):
        need(stat.S_ISREG(s.st_mode) and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode),s.st_nlink,s.st_size)==(UID,UID,0o400,1,len(PAY)))
    a=os.stat(name,dir_fd=root,follow_symlinks=False);meta(a)
    f=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=root)
    try:
        b=os.fstat(f);meta(b);need(key(a)==key(b) and mid(f)==m)
        body=bounded(f,len(PAY));need(body==PAY and key(a)==key(os.fstat(f))==key(os.stat(name,dir_fd=root,follow_symlinks=False)) and mid(f)==m)
        return dict(device=b.st_dev,inode=b.st_ino,uid=UID,gid=UID,mode=0o400,nlink=1,bytes=len(body),sha256=h(body))
    finally:os.close(f)
def guard(wall,end):
    need(type(wall)is int and type(end)is int and time.time_ns()+2_000_000_000<=wall and time.monotonic_ns()+2_000_000_000<=end)
def observed(nonce,action,expected,wall,end):
    need(ACTUAL_SCOPE is not None and re.fullmatch(r"[0-9a-f]{64}",nonce) and action in ("CREATE","HOST_BEFORE_WRITE","HOST_AFTER_WRITE","HOST_BEFORE_READER","HOST_AFTER_READER"))
    need(os.geteuid()==os.getuid()==0 and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode)
    guard(wall,end)
    name="jbravo-handoff-"+nonce
    d=os.open(BASE,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        s=os.fstat(d);need(stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==0 and stat.S_IMODE(s.st_mode)==0o1777 and key(s)==key(os.lstat(BASE)))
        m=mid(d);dev=(os.major(s.st_dev),os.minor(s.st_dev));host_mount=mount_record(proc("/proc/self/mountinfo",65536),m,dev,nonce)
        ns=os.stat("/proc/self/ns/mnt");namespace=[ns.st_dev,ns.st_ino]
        if action=="CREATE":
            need(expected is None);guard(wall,end);os.mkdir(name,0o700,dir_fd=d);guard(wall,end)
        root=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=d)
        try:
            a=os.fstat(root);need(a.st_dev==s.st_dev and a.st_ino!=s.st_ino and mid(root)==m and key(a)==key(os.stat(name,dir_fd=d,follow_symlinks=False)))
            if action=="CREATE":
                need((a.st_uid,a.st_gid,stat.S_IMODE(a.st_mode))==(0,0,0o700) and os.listdir(root)==[])
                guard(wall,end);os.fchown(root,UID,UID);guard(wall,end)
            r=root_rec(os.fstat(root));need(r==root_rec(os.stat(name,dir_fd=d,follow_symlinks=False)))
            if action=="CREATE":need(os.listdir(root)==[]);f=None
            else:
                need(type(expected)is dict and r==expected["root"] and m==expected["mount_id"] and namespace==expected["namespace"] and host_mount[2]==expected["host_exec"])
                if action=="HOST_BEFORE_WRITE":need(os.listdir(root)==[]);f=None
                else:
                    need(os.listdir(root)==["fictional-v1.txt"]);f=named_file(root,m);need(f["device"]==r["device"] and f["inode"]!=r["inode"])
            need(os.listdir(root)==([] if f is None else ["fictional-v1.txt"]) and root_rec(os.fstat(root))==r==root_rec(os.stat(name,dir_fd=d,follow_symlinks=False)))
            need(mid(root)==m==mid(d) and mount_record(proc("/proc/self/mountinfo",65536),m,dev,nonce)==host_mount)
            t=os.fstat(d);need((t.st_dev,t.st_ino,t.st_uid,t.st_gid,t.st_mode)==(s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode));guard(wall,end)
            return dict(root=r,file=f,mount_id=m,namespace=namespace,action=action,host_exec=host_mount[2],authority=False)
        finally:os.close(root)
    finally:os.close(d)
def main():
    need(ACTUAL_SCOPE is not None and len(sys.argv)==3 and sys.argv[1]==ACTUAL_SCOPE)
    raw=base64.b64decode(sys.argv[2],validate=True);need(len(raw)<=4096)
    x=json.loads(raw);need(raw==canon(x) and set(x)=={"nonce","action","expected","wall","end"})
    sys.stdout.buffer.write(canon(observed(**x)))
if __name__=="__main__":
    try:main()
    except Exception:sys.stdout.buffer.write(b'{"authority":false,"status":"HOLD_HOST_NO_RETRY"}\n');raise SystemExit(2)
