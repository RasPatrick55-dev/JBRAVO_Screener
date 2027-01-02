"""Exact prospective private quota host helper. Unbound: no actual operations."""
import base64,hashlib,json,os,re,stat,struct,subprocess,sys,time
ACTUAL_SCOPE="4ca05f509407798a87aecc0bba727a5e740fd38a6755d5f9dee1d7821e3f5182"
UID=65532
MOUNT="/usr/bin/mount"
QUOTAS={"archive":(320*1024*1024,4096),"tree":(640*1024*1024,262144)}
CAPS={"archive":{"marker":(0o400,128,None)},"tree":{"cat":(0o500,1024*1024,"CAT"),"_struct.so":(0o400,2*1024*1024,"STRUCT")}}
MARKER=b"JBRAVO native mount neutral archive marker\n"
ACTIONS=("CREATE","HOST_BEFORE_WRITE","HOST_AFTER_WRITE","HOST_BEFORE_READER","HOST_AFTER_READER")
MIN_AVAILABLE=1472*1024*1024
def need(v):
    if not v:raise ValueError("HOLD")
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(x):return (json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode("ascii")
def hex64(x):return type(x)is str and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def key(s):return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def ident(s):return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode)
def dirrec(s,uid,mode):
    need(stat.S_ISDIR(s.st_mode) and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))==(uid,uid,mode))
    return dict(device=s.st_dev,inode=s.st_ino,uid=uid,gid=uid,mode=mode)
def bounded(fd,cap):
    need(type(cap)is int and cap>0)
    out=bytearray()
    while True:
        b=os.read(fd,min(65536,cap+1-len(out)))
        if not b:return bytes(out)
        out.extend(b);need(len(out)<=cap)
def small(path,cap):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:return bounded(fd,cap)
    finally:os.close(fd)
def mountid(fd):
    a=[ln.split(b":",1)[1].strip() for ln in small("/proc/self/fdinfo/"+str(fd),8192).splitlines() if ln.startswith(b"mnt_id:")]
    need(len(a)==1 and re.fullmatch(rb"[1-9][0-9]*",a[0]) is not None)
    return int(a[0])
def namespace():
    s=os.stat("/proc/self/ns/mnt");return [s.st_dev,s.st_ino]
def process_start():
    raw=small("/proc/self/stat",8192);i=raw.rfind(b")")
    need(i>0 and raw[:raw.find(b" ")]==str(os.getpid()).encode())
    fields=raw[i+2:].split()
    need(len(fields)>19 and re.fullmatch(rb"[0-9]+",fields[19]) is not None)
    return int(fields[19])
def available_memory(raw):
    need(type(raw)is bytes and len(raw)<=8192)
    a=[x for x in raw.splitlines() if x.startswith(b"MemAvailable:")]
    need(len(a)==1 and re.fullmatch(rb"MemAvailable:[ \t]+[1-9][0-9]*[ \t]+kB",a[0]) is not None)
    return int(a[0].split()[1])*1024
def mount_rows(raw):
    need(type(raw)is bytes and 0<len(raw)<=131072 and raw.endswith(b"\n"))
    rows=[]
    for ln in raw.splitlines():
        f=ln.split(b" ");need(len(f)>=10 and b"" not in f and f.count(b"-")==1);i=f.index(b"-");need(i>=6 and len(f)==i+4)
        need(re.fullmatch(rb"[1-9][0-9]*",f[0]) is not None and re.fullmatch(rb"[0-9]+:[0-9]+",f[2]) is not None)
        rows.append((int(f[0]),f[2],f[3],f[4],f[5].split(b","),f[6:i],f[i+1],f[i+2],f[i+3].split(b",")))
    need(len({q[0] for q in rows})==len(rows));return rows
def props(opts,want,forbid):
    need(type(opts)is list and len(opts)==len(set(opts)) and all(re.fullmatch(rb"[A-Za-z0-9_:/.-]+(?:=[A-Za-z0-9_:/.-]+)?",x) is not None for x in opts))
    need(set(want)<=set(opts) and not(set(forbid)&set(opts)))
def devnum(st):return ("%d:%d"%(os.major(st.st_dev),os.minor(st.st_dev))).encode()
def check_run(rows,s,mid):
    q=[x for x in rows if x[3]==b"/run"]
    need(len(q)==1 and q[0][0]==mid and q[0][1]==devnum(s) and q[0][2]==b"/" and q[0][6]==b"tmpfs")
    props(q[0][4],(b"rw",b"nosuid",b"nodev"),(b"ro",b"suid",b"dev"))
def check_mount(rows,path,dev,mid):
    pb=path.encode("ascii")
    q=[x for x in rows if x[3]==pb];need(len(q)==1)
    r=q[0];need(r[0]==mid and r[1]==dev and r[2]==b"/" and r[6:8]==(b"tmpfs",b"tmpfs"))
    props(r[4],(b"rw",b"nosuid",b"nodev",b"noexec"),(b"ro",b"suid",b"dev",b"exec"))
    need(not r[5] and len([x for x in rows if x[1]==dev])==1 and not any(x[3].startswith(pb+b"/") for x in rows))
def assert_absent(rows,parent):
    pb=parent.encode("ascii");need(not any(x[3]==pb or x[3].startswith(pb+b"/") for x in rows))
def elf_shape(b,kind):
    need(type(b)is bytes and len(b)>=64 and b[:7]==b"\x7fELF\x02\x01\x01")
    et,mach,ver,entry,phoff,shoff,flags,ehsize,phsize,phnum,shsize,shnum,shstr=struct.unpack_from("<HHIQQQIHHHHHH",b,16)
    need(kind in ("CAT","STRUCT") and mach==62 and ver==1 and ehsize==64 and phsize==56 and 1<=phnum<=128)
    need(et in ((2,3) if kind=="CAT" else (3,)) and 64<=phoff and phoff+phsize*phnum<=len(b))
    hasx=False;interp=0
    for i in range(phnum):
        pt,pflags,off,va,pa,filesz,memsz,align=struct.unpack_from("<IIQQQQQQ",b,phoff+i*phsize)
        need(off<=len(b) and filesz<=len(b)-off)
        if pt==1:
            need(filesz<=memsz and not(pflags&2 and pflags&1));hasx=hasx or bool(pflags&1 and filesz)
        if pt==3:
            interp+=1;need(1<filesz<=128 and b[off:off+filesz].endswith(b"\0"))
    need(hasx and (interp==1 if kind=="CAT" else interp==0))
def mount_pin(path,pin):
    need(path==MOUNT and type(pin)is dict and set(pin)=={"bytes","sha256"} and type(pin["bytes"])is int and 0<pin["bytes"]<=4*1024*1024 and hex64(pin["sha256"]))
    for d in ("/usr","/usr/bin"):
        a=os.lstat(d);need(stat.S_ISDIR(a.st_mode) and a.st_uid==a.st_gid==0 and not a.st_mode&0o022)
    a=os.lstat(path);need(stat.S_ISREG(a.st_mode) and a.st_uid==a.st_gid==0 and not a.st_mode&0o022 and a.st_mode&0o100 and a.st_size==pin["bytes"])
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        need(key(os.fstat(fd))==key(a));b=bounded(fd,pin["bytes"]);need(len(b)==pin["bytes"] and sha(b)==pin["sha256"])
        need(key(a)==key(os.fstat(fd))==key(os.lstat(path)))
    finally:os.close(fd)
    return key(a)
def mount_args(parent,name):
    need(type(parent)is str and re.fullmatch(r"/run/jbravo-native-[a-f0-9]{64}",parent) is not None and name in QUOTAS)
    b,i=QUOTAS[name]
    opts="rw,nosuid,nodev,noexec,size=%d,nr_inodes=%d,uid=65532,gid=65532,mode=0700"%(b,i)
    # v2.39.3 docs: propagation appended as additional native operation, not atomic.
    return [MOUNT,"-n","-i","--make-private","-t","tmpfs","-o",opts,"tmpfs",parent+"/"+name]
def read_leaf(root,name,kind,cap,mode,rec):
    a=os.stat(name,dir_fd=root,follow_symlinks=False)
    def meta(s):
        need(stat.S_ISREG(s.st_mode) and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode),s.st_nlink)==(UID,UID,mode,1))
        need(s.st_dev==rec["device"] and s.st_ino!=rec["inode"] and 0<s.st_size<=cap)
    meta(a)
    fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=root)
    try:
        b=os.fstat(fd);meta(b);need(key(a)==key(b) and mountid(fd)==rec["mount_id"])
        body=bounded(fd,cap);need(len(body)==a.st_size and key(a)==key(os.fstat(fd))==key(os.stat(name,dir_fd=root,follow_symlinks=False)) and mountid(fd)==rec["mount_id"])
        if kind is None:need(body==MARKER)
        else:elf_shape(body,kind)
        return dict(device=a.st_dev,inode=a.st_ino,uid=UID,gid=UID,mode=mode,nlink=1,bytes=len(body),sha256=sha(body))
    finally:os.close(fd)
def snapshot_root(pfd,parent,name,empty,rows,expected_root=None):
    fd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=pfd)
    try:
        a=os.fstat(fd);rec=dirrec(a,UID,0o700);mid=mountid(fd);check_mount(rows,parent+"/"+name,devnum(a),mid)
        v=os.fstatvfs(fd);cap,inos=QUOTAS[name]
        need(v.f_frsize>0 and v.f_blocks*v.f_frsize==cap and v.f_files==inos)
        need(v.f_flag&os.ST_NOSUID and v.f_flag&os.ST_NODEV and v.f_flag&os.ST_NOEXEC and not v.f_flag&os.ST_RDONLY)
        rec.update(mount_id=mid,bytes=cap,inodes=inos);need(ident(a)==ident(os.stat(name,dir_fd=pfd,follow_symlinks=False)))
        if expected_root is not None:need(rec==expected_root)
        names=[] if empty else sorted(CAPS[name]);need(sorted(os.listdir(fd))==names)
        files={}
        for leaf in names:
            mode,size,kind=CAPS[name][leaf];files[leaf]=read_leaf(fd,leaf,kind,size,mode,rec)
        need(len({x["inode"] for x in files.values()})==len(files) and sorted(os.listdir(fd))==names)
        need(ident(a)==ident(os.fstat(fd))==ident(os.stat(name,dir_fd=pfd,follow_symlinks=False)) and mountid(fd)==mid)
        check_mount(mount_rows(small("/proc/self/mountinfo",131072)),parent+"/"+name,devnum(os.fstat(fd)),mid)
        z=os.fstatvfs(fd);need(z.f_frsize*z.f_blocks==cap and z.f_files==inos and z.f_flag==v.f_flag)
        return rec,files
    finally:os.close(fd)
def observed(nonce,action,expected,wall,end,mount_pin_value):
    need(ACTUAL_SCOPE is not None and hex64(nonce) and action in ACTIONS and type(wall)is int and type(end)is int)
    need(os.getuid()==os.geteuid()==0 and os.getgid()==os.getegid()==0 and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode)
    t0=time.monotonic_ns();w0=time.time_ns();pid=os.getpid();start=process_start();ns=namespace()
    def guard():
        t=time.monotonic_ns();w=time.time_ns()
        need(t>=t0 and w>=w0 and abs((w-w0)-(t-t0))<=2_000_000_000 and t+2_000_000_000<=end and w+2_000_000_000<=wall)
        need(os.getpid()==pid and process_start()==start and namespace()==ns)
    guard();name="jbravo-native-"+nonce;parent="/run/"+name
    rfd=os.open("/run",os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        s=os.fstat(rfd);need(stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==0 and not s.st_mode&0o022 and ident(s)==ident(os.lstat("/run")))
        mid=mountid(rfd)
        def runcheck():
            need(ident(s)==ident(os.fstat(rfd))==ident(os.lstat("/run")) and mountid(rfd)==mid)
            rows=mount_rows(small("/proc/self/mountinfo",131072));check_run(rows,s,mid);return rows
        rows=runcheck()
        if action=="CREATE":
            need(expected is None and available_memory(small("/proc/meminfo",8192))>=MIN_AVAILABLE)
            pin0=mount_pin(MOUNT,mount_pin_value);assert_absent(rows,parent);guard()
            prev=os.umask(0)
            try:os.mkdir(name,0o711,dir_fd=rfd)
            finally:os.umask(prev)
            guard()
        else:
            need(type(expected)is dict and set(expected)=={"action","authority","namespace","parent","roots","files"} and expected["action"]=="CREATE" and expected["authority"] is False and expected["namespace"]==ns)
            need(expected["files"]=={"archive":{},"tree":{}} and type(expected["roots"])is dict and set(expected["roots"])==set(QUOTAS))
        pfd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=rfd)
        try:
            ps=os.fstat(pfd);pr=dirrec(ps,0,0o711)
            def parentcheck():
                need(ident(ps)==ident(os.fstat(pfd))==ident(os.stat(name,dir_fd=rfd,follow_symlinks=False)) and mountid(pfd)==mid)
                return runcheck()
            parentcheck()
            if action=="CREATE":
                need(os.listdir(pfd)==[])
                for leaf in QUOTAS:
                    guard();assert_absent(parentcheck(),parent+"/"+leaf)
                    os.mkdir(leaf,0o700,dir_fd=pfd);guard()
                    x=os.stat(leaf,dir_fd=pfd,follow_symlinks=False);dirrec(x,0,0o700)
                    z=os.open(leaf,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=pfd)
                    try:need(ident(x)==ident(os.fstat(z)) and mountid(z)==mid and os.listdir(z)==[])
                    finally:os.close(z)
                    need(mount_pin(MOUNT,mount_pin_value)==pin0);guard();assert_absent(parentcheck(),parent+"/"+leaf)
                    need(ident(x)==ident(os.stat(leaf,dir_fd=pfd,follow_symlinks=False)))
                    left=min((end-time.monotonic_ns())/1e9,(wall-time.time_ns())/1e9)-2
                    need(left>0)
                    result=subprocess.run(mount_args(parent,leaf),stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,cwd="/",env={"PATH":"/usr/bin:/bin","LANG":"C","HOME":"/nonexistent"},timeout=left,check=False)
                    need(result.returncode==0);guard();need(mount_pin(MOUNT,mount_pin_value)==pin0)
                    snapshot_root(pfd,parent,leaf,True,parentcheck());guard()
            else:need(pr==expected["parent"])
            need(sorted(os.listdir(pfd))==sorted(QUOTAS))
            empty=action in ("CREATE","HOST_BEFORE_WRITE");roots={};files={}
            for leaf in QUOTAS:
                guard();roots[leaf],files[leaf]=snapshot_root(pfd,parent,leaf,empty,parentcheck(),None if action=="CREATE" else expected["roots"][leaf])
                if action!="CREATE":need(roots[leaf]==expected["roots"][leaf])
            need(roots["archive"]["device"]!=roots["tree"]["device"] and roots["archive"]["mount_id"]!=roots["tree"]["mount_id"])
            guard();parentcheck();need(sorted(os.listdir(pfd))==sorted(QUOTAS))
            return dict(action=action,authority=False,namespace=ns,parent=pr,roots=roots,files=files)
        finally:os.close(pfd)
    finally:os.close(rfd)
def main():
    need(ACTUAL_SCOPE is not None and len(sys.argv)==3 and sys.argv[1]==ACTUAL_SCOPE)
    raw=base64.b64decode(sys.argv[2],validate=True);need(0<len(raw)<=16384)
    def unique(pairs):
        o={}
        for k,v in pairs:need(k not in o);o[k]=v
        return o
    x=json.loads(raw,object_pairs_hook=unique);need(raw==canon(x) and set(x)=={"nonce","action","expected","wall","end","mount_pin"})
    out=observed(x["nonce"],x["action"],x["expected"],x["wall"],x["end"],x["mount_pin"])
    sys.stdout.buffer.write(canon(out))
if __name__=="__main__":
    try:main()
    except Exception:sys.stdout.buffer.write(b'{"authority":false,"status":"HOLD_QUOTA_HOST_NO_RETRY"}\n');raise SystemExit(2)
