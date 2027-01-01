"""Fixed neutral native leaf quota proof. Source-only; ACTUAL_SCOPE unbound."""
import hashlib,json,os,re,socket,stat,struct,sys,time
ACTUAL_SCOPE=None
UID=65532
ROOTS={"archive":(320*1024*1024,4096),"tree":(640*1024*1024,262144)}
MARKER=b"JBRAVO native mount neutral archive marker\n"
CAT_INPUT=b"JBRAVO native cat neutral pipe\n"
SOURCES={"cat":("/usr/bin/cat",0o500,1024*1024),"_struct.so":("/usr/local/lib/python3.12/lib-dynload/_struct.cpython-312-x86_64-linux-gnu.so",0o400,2*1024*1024)}
ROOT_FIELDS={"device","inode","uid","gid","mode","mount_id","bytes","inodes"}
FILE_FIELDS={"device","inode","uid","gid","mode","nlink","bytes","sha256"}
ROLE_FIELDS={"schema","owner_scope_sha256","nonce","role","roots","files"}
class Hold(ValueError):pass
def need(v):
    if not v:raise Hold("HOLD_NO_RETRY")
def h(x):return hashlib.sha256(x).hexdigest()
def hex64(x):return type(x)is str and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")+b"\n"
def exact_json(raw):
    def unique(pairs):
        d={}
        for k,v in pairs:need(k not in d);d[k]=v
        return d
    def bad(v):raise Hold("HOLD_NO_RETRY")
    x=json.loads(raw,object_pairs_hook=unique,parse_constant=bad,parse_float=bad)
    need(raw==canonical(x));return x
def intval(x):return type(x)is int and x>0
def key(s):return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def root_key(s):return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode)
def bounded(fd,cap):
    out=bytearray()
    while True:
        b=os.read(fd,min(65536,cap-len(out)+1))
        if not b:return bytes(out)
        out.extend(b);need(len(out)<=cap)
def proc(path,cap):
    f=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:return bounded(f,cap)
    finally:os.close(f)
def fdinfo(fd):
    a=[x[len(b"mnt_id:"):].strip() for x in proc("/proc/self/fdinfo/"+str(fd),1024).splitlines() if x.startswith(b"mnt_id:")]
    need(len(a)==1 and re.fullmatch(rb"[1-9][0-9]*",a[0]) is not None);return int(a[0])
def typed_root(r,n):
    need(type(r)is dict and set(r)==ROOT_FIELDS and all(type(v)is int for v in r.values()))
    need(all(intval(r[k]) for k in ("device","inode","mount_id")) and (r["uid"],r["gid"],r["mode"])==(UID,UID,0o700) and (r["bytes"],r["inodes"])==ROOTS[n]);return r
def typed_leaf(r,mode,cap,root):
    need(type(r)is dict and set(r)==FILE_FIELDS and all(type(r[k])is int for k in FILE_FIELDS-{"sha256"}) and hex64(r["sha256"]))
    need((r["uid"],r["gid"],r["mode"],r["nlink"])==(UID,UID,mode,1) and 0<r["bytes"]<=cap and intval(r["inode"]) and r["device"]==root["device"] and r["inode"]!=root["inode"]);return r
def validate_gate(raw,want,role,scope):
    need(type(raw)is bytes and 0<len(raw)<=8192 and hex64(want) and h(raw)==want and hex64(scope) and role in ("WRITER","READER"))
    x=exact_json(raw);need(type(x)is dict and set(x)==ROLE_FIELDS and x["schema"]=="FIXED_NATIVE_LEAF_CHILD_SCOPE_R001" and x["owner_scope_sha256"]==scope and x["role"]==role and hex64(x["nonce"]))
    roots=x["roots"];files=x["files"];need(type(roots)is dict and set(roots)==set(ROOTS) and type(files)is dict and set(files)==set(ROOTS))
    for n in ROOTS:typed_root(roots[n],n)
    need(roots["archive"]["device"]!=roots["tree"]["device"] and roots["archive"]["mount_id"]!=roots["tree"]["mount_id"])
    if role=="WRITER":need(files=={"archive":{},"tree":{}})
    else:
        need(type(files["archive"])is dict and set(files["archive"])=={"marker"} and type(files["tree"])is dict and set(files["tree"])==set(SOURCES))
        r=typed_leaf(files["archive"]["marker"],0o400,len(MARKER),roots["archive"]);need(r["bytes"]==len(MARKER) and r["sha256"]==h(MARKER))
        for n,(_,mode,cap) in SOURCES.items():typed_leaf(files["tree"][n],mode,cap,roots["tree"])
        need(files["tree"]["cat"]["inode"]!=files["tree"]["_struct.so"]["inode"])
    return x
def read_gate(want,role,scope):
    r=os.open("/review",os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        a=os.fstat(r);need(stat.S_ISDIR(a.st_mode) and a.st_uid==a.st_gid==0 and stat.S_IMODE(a.st_mode)==0o755 and root_key(a)==root_key(os.lstat("/review")) and os.fstatvfs(r).f_flag&os.ST_RDONLY)
        b=os.stat("ROLE_SCOPE.json",dir_fd=r,follow_symlinks=False)
        need(stat.S_ISREG(b.st_mode) and b.st_uid==b.st_gid==0 and stat.S_IMODE(b.st_mode)==0o444 and b.st_nlink==1 and 0<b.st_size<=8192)
        f=os.open("ROLE_SCOPE.json",os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC,dir_fd=r)
        try:
            need(key(b)==key(os.fstat(f)));raw=bounded(f,8192)
            need(len(raw)==b.st_size and key(b)==key(os.fstat(f))==key(os.stat("ROLE_SCOPE.json",dir_fd=r,follow_symlinks=False)))
        finally:os.close(f)
        need(root_key(a)==root_key(os.fstat(r))==root_key(os.lstat("/review")))
        return validate_gate(raw,want,role,scope)
    finally:os.close(r)
def strict_status(raw):
    d={}
    for line in raw.splitlines():
        if b":" in line:
            k,v=line.split(b":",1);need(k not in d);d[k]=v.strip()
    need(d[b"NoNewPrivs"]==b"1" and d[b"Seccomp"]==b"2")
    for k in (b"CapEff",b"CapBnd",b"CapPrm",b"CapInh",b"CapAmb"):need(re.fullmatch(rb"[0-9a-fA-F]+",d[k]) is not None and int(d[k],16)==0)
def context():
    need(sys.version_info[:3]==(3,12,16) and sys.platform=="linux" and os.uname().machine=="x86_64" and os.getuid()==os.geteuid()==os.getgid()==os.getegid()==UID and set(os.getgroups())<={UID})
    need(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode and os.getcwd()=="/review")
    need(dict(os.environ)=={"HOME":"/tmp","TMPDIR":"/tmp","PATH":"/usr/local/bin:/usr/bin:/bin","LANG":"C.UTF-8"})
    strict_status(proc("/proc/self/status",16384));need({n for _,n in socket.if_nameindex()}=={"lo"})
    need(not os.path.lexists("/var/run/docker.sock") and not os.path.lexists("/run/podman/podman.sock") and all(os.statvfs(p).f_flag&os.ST_RDONLY for p in ("/","/review")))
def parse_mounts(table,role):
    need(type(table)is bytes and 0<len(table)<=65536 and table.endswith(b"\n") and role in ("WRITER","READER"))
    wanted={b"/archive",b"/tree"}|({b"/tree/cat",b"/tree/_struct.so"} if role=="READER" else set())
    rows={};proc_rows=0;seenids=set();tmpfs_devs=[]
    for l in table.splitlines():
        f=l.split(b" ");need(b"" not in f and b"-" in f);i=f.index(b"-");need(i>=6 and len(f)==i+4)
        need(re.fullmatch(rb"[1-9][0-9]*",f[0]) is not None and f[0] not in seenids);seenids.add(f[0])
        dst=f[4]
        if f[i+1]==b"tmpfs":tmpfs_devs.append((dst,tuple(int(x) for x in f[2].split(b":"))))
        if dst==b"/proc":proc_rows+=1;need(f[3]==b"/" and f[i+1]==b"proc")
        if not (dst==b"/archive" or dst.startswith(b"/archive/") or dst==b"/tree" or dst.startswith(b"/tree/")):continue
        need(dst in wanted and dst not in rows and i==6 and f[3]==({b"/tree/cat":b"/cat",b"/tree/_struct.so":b"/_struct.so"}.get(dst,b"/")) and f[i+1:i+3]==[b"tmpfs",b"tmpfs"])
        need(re.fullmatch(rb"[0-9]+:[0-9]+",f[2]) is not None)
        opts=f[5].split(b",");sup=f[i+3].split(b",")
        for a in (opts,sup):need(len(a)==len(set(a)) and all(re.fullmatch(rb"[a-z][a-z0-9_-]*(?:=[a-zA-Z0-9._:-]+)?",v) is not None for v in a))
        o=set(opts);leaf=dst in (b"/tree/cat",b"/tree/_struct.so")
        need({b"nosuid",b"nodev",b"ro" if role=="READER" else b"rw"}<=o and not {b"suid",b"dev",b"rw" if role=="READER" else b"ro"}&o)
        # mountinfo omits exec when it is permitted; absence of noexec plus
        # actual ST_NOEXEC check is decisive. Reject contradictory tokens.
        need((b"noexec" not in o) if leaf else (b"noexec" in o and b"exec" not in o))
        need(b"rw" in sup and b"ro" not in sup)
        rows[dst]=(int(f[0]),int(f[1]),tuple(int(x) for x in f[2].split(b":")),leaf)
    need(proc_rows==1 and set(rows)==wanted)
    need(rows[b"/archive"][2]!=rows[b"/tree"][2])
    for dst,dev in tmpfs_devs:
        if dev in (rows[b"/archive"][2],rows[b"/tree"][2]):need(dst in wanted and rows[dst][2]==dev)
    if role=="READER":
        for dst in (b"/tree/cat",b"/tree/_struct.so"):need(rows[dst][1]==rows[b"/tree"][0] and rows[dst][2]==rows[b"/tree"][2])
    return rows
def ns_id():
    s=os.stat("/proc/self/ns/mnt");return [s.st_dev,s.st_ino]
def fd_mode(fd,role,exec_allowed,quota):
    v=os.fstatvfs(fd);need(bool(v.f_flag&os.ST_RDONLY)==(role=="READER") and bool(v.f_flag&os.ST_NOEXEC)==(not exec_allowed) and bool(v.f_flag&os.ST_NOSUID) and bool(v.f_flag&os.ST_NODEV))
    need((v.f_blocks*v.f_frsize,v.f_files)==quota)
def mount_fd(fd,path,rows,role,quota):
    mid,_,dev,leaf=rows[path];s=os.fstat(fd)
    need(fdinfo(fd)==mid and (os.major(s.st_dev),os.minor(s.st_dev))==dev);fd_mode(fd,role,leaf,quota);return s
def root_record(fd,n,rows,role):
    path=("/"+n).encode();s=mount_fd(fd,path,rows,role,ROOTS[n])
    need(stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==UID and stat.S_IMODE(s.st_mode)==0o700 and root_key(s)==root_key(os.lstat(path)))
    return dict(device=s.st_dev,inode=s.st_ino,uid=s.st_uid,gid=s.st_gid,mode=stat.S_IMODE(s.st_mode),mount_id=rows[path][0],bytes=ROOTS[n][0],inodes=ROOTS[n][1])
def same_root(actual,expected):return all(actual[k]==expected[k] for k in ROOT_FIELDS-{"mount_id"})
def leaf_meta(s,mode,cap):need(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and 0<s.st_size<=cap and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))==(UID,UID,mode))
def leaf_record(s,b):return dict(device=s.st_dev,inode=s.st_ino,uid=s.st_uid,gid=s.st_gid,mode=stat.S_IMODE(s.st_mode),nlink=s.st_nlink,bytes=len(b),sha256=h(b))
def read_leaf(root,n,name,mode,cap,rows,role,expected_root):
    path=("/"+n+("/"+name if role=="READER" and n=="tree" else "")).encode()
    a=os.stat(name,dir_fd=root,follow_symlinks=False);leaf_meta(a,mode,cap)
    f=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC,dir_fd=root)
    try:
        s=mount_fd(f,path,rows,role,ROOTS[n]);need(key(a)==key(s) and s.st_dev==expected_root["device"] and s.st_ino!=expected_root["inode"])
        b=bounded(f,cap);need(len(b)==s.st_size and key(s)==key(os.fstat(f))==key(os.stat(name,dir_fd=root,follow_symlinks=False)))
        return f,b,leaf_record(s,b)
    except BaseException:os.close(f);raise
def elf64(data,kind):
    need(type(data)is bytes and kind in SOURCES and 64<=len(data)<=SOURCES[kind][2])
    need(data[:7]==b"\x7fELF\x02\x01\x01")
    typ,machine,ver,entry,phoff,_,_,eh,phsize,phnum,*_=struct.unpack_from("<HHIQQQIHHHHHH",data,16)
    need(machine==62 and ver==1 and eh==64 and phsize==56 and 1<=phnum<=128 and 64<=phoff<=len(data)-56*phnum)
    need(typ in (2,3) if kind=="cat" else typ==3)
    interp=[];exec_load=False
    for i in range(phnum):
        pt,flags,off,va,_,filesz,memsz,align=struct.unpack_from("<IIQQQQQQ",data,phoff+56*i)
        need(off<=len(data) and filesz<=len(data)-off)
        if pt==1:
            need(filesz<=memsz and not(flags&1 and flags&2))
            if flags&1 and memsz>0:
                exec_load=True
                if kind=="cat" and va<=entry<va+memsz:pass
        if pt==3:interp.append(data[off:off+filesz])
    need(exec_load and (interp==[b"/lib64/ld-linux-x86-64.so.2\0"] and entry>0 if kind=="cat" else interp==[]))
    if kind=="cat":
        need(any((lambda z:z[0]==1 and z[1]&1 and z[3]<=entry<z[3]+z[6])(struct.unpack_from("<IIQQQQQQ",data,phoff+56*i)) for i in range(phnum)))
    return True
def stock_source(kind):
    path,_,cap=SOURCES[kind];need(os.path.realpath(path)==path)
    a=os.lstat(path);need(stat.S_ISREG(a.st_mode) and a.st_uid==a.st_gid==0 and a.st_nlink==1 and 0<a.st_size<=cap and not a.st_mode&0o7022)
    f=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC)
    try:
        need(key(a)==key(os.fstat(f)) and os.fstatvfs(f).f_flag&os.ST_RDONLY);b=bounded(f,cap)
        need(len(b)==a.st_size and key(a)==key(os.fstat(f))==key(os.lstat(path)) and elf64(b,kind))
        return b
    finally:os.close(f)
def write_leaf(root,n,name,mode,data,rows,roots):
    path=("/"+n).encode();f=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=root)
    try:
        s=mount_fd(f,path,rows,"WRITER",ROOTS[n]);need(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_size==0 and s.st_dev==roots[n]["device"] and s.st_ino!=roots[n]["inode"] and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))==(UID,UID,0o600))
        off=0
        while off<len(data):
            w=os.write(f,data[off:]);need(0<w<=len(data)-off);off+=w
        os.fchmod(f,mode);os.fsync(f)
        s=mount_fd(f,path,rows,"WRITER",ROOTS[n]);leaf_meta(s,mode,len(data));need(s.st_size==len(data) and key(s)==key(os.stat(name,dir_fd=root,follow_symlinks=False)))
        return (s.st_dev,s.st_ino)
    finally:os.close(f)
def maps_proof(raw,device,inode):
    need(type(raw)is bytes and 0<len(raw)<=262144 and raw.endswith(b"\n"));found=0;exec_found=False
    major,minor=device
    for line in raw.splitlines():
        fields=line.split(None,5);need(len(fields)>=5)
        addr,perm,off,dev,ino=fields[:5];path=fields[5] if len(fields)==6 else b""
        if int(ino)==inode and tuple(int(v,16) for v in dev.split(b":"))==(major,minor):
            need(path==b"/tree/_struct.so" and re.fullmatch(rb"[r-][w-][x-]p",perm) is not None and not(b"w" in perm and b"x" in perm))
            bounds=addr.split(b"-");need(len(bounds)==2 and int(bounds[0],16)<int(bounds[1],16));found+=1;exec_found|=b"x" in perm
    need(found>0 and exec_found);return True
def cat_proof(fd,record):
    # Exact already verified leaf, no alternate path, shell, arguments, host or retry.
    import select,selectors,subprocess
    path="/tree/cat";before=os.fstat(fd);need(key(before)==key(os.lstat(path)) and leaf_record(before,read_exact_again(fd,record["bytes"]))==record)
    until=time.monotonic()+4
    p=subprocess.Popen([path],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,cwd="/review",env={"HOME":"/tmp","TMPDIR":"/tmp","PATH":"/usr/local/bin:/usr/bin:/bin","LANG":"C.UTF-8"})
    pidfd=None
    try:
        pidfd=os.pidfd_open(p.pid,0);poll=select.poll();poll.register(pidfd,select.POLLIN)
        need(not poll.poll(0) and p.poll() is None and time.monotonic()<until)
        seen=os.stat("/proc/"+str(p.pid)+"/exe")
        need((seen.st_dev,seen.st_ino)==(before.st_dev,before.st_ino) and not poll.poll(0) and key(before)==key(os.lstat(path))==key(os.fstat(fd)))
        # Waiting cat is still the independently observed same inode before release.
        need(os.write(p.stdin.fileno(),CAT_INPUT)==len(CAT_INPUT));p.stdin.close()
        streams={p.stdout:bytearray(),p.stderr:bytearray()}
        with selectors.DefaultSelector() as sel:
            for f in streams:
                os.set_blocking(f.fileno(),False);sel.register(f,selectors.EVENT_READ)
            while sel.get_map():
                left=until-time.monotonic();need(left>0)
                for event,_ in sel.select(min(left,0.1)):
                    f=event.fileobj;data=streams[f];cap=len(CAT_INPUT) if f is p.stdout else 0
                    try:b=os.read(f.fileno(),min(4096,cap-len(data)+1))
                    except BlockingIOError:continue
                    if not b:sel.unregister(f)
                    else:data.extend(b);need(len(data)<=cap)
            left=until-time.monotonic();need(left>0);rc=p.wait(timeout=left)
        events=poll.poll(0)
        need(time.monotonic()<=until and rc==0 and bytes(streams[p.stdout])==CAT_INPUT and not streams[p.stderr] and len(events)==1 and events[0][0]==pidfd and events[0][1]&select.POLLIN and not events[0][1]&(select.POLLERR|select.POLLNVAL))
        need(key(before)==key(os.lstat(path))==key(os.fstat(fd)))
        return {"same_exe_identity":True,"pidfd_exited":True,"fixed_pipe_eof":True,"exit_zero":True}
    finally:
        if pidfd is not None:os.close(pidfd)
        for stream in (p.stdin,p.stdout,p.stderr):
            if stream is not None and not stream.closed:stream.close()
        # No retry or forced cleanup on uncertainty; outer provider deadline owns VM.
def read_exact_again(fd,n):
    os.lseek(fd,0,os.SEEK_SET);b=bounded(fd,n);need(len(b)==n);return b
def struct_proof(fd,record):
    import ctypes
    path="/tree/_struct.so";s=os.fstat(fd)
    need(key(s)==key(os.lstat(path)) and leaf_record(s,read_exact_again(fd,record["bytes"]))==record)
    obj=ctypes.CDLL(path,mode=os.RTLD_LOCAL|os.RTLD_NOW)
    need(bool(obj._handle) and maps_proof(proc("/proc/self/maps",262144),(os.major(s.st_dev),os.minor(s.st_dev)),s.st_ino))
    need(key(s)==key(os.fstat(fd))==key(os.lstat(path)))
    return {"exact_readonly_leaf_mapping":True,"executable_segment":True,"no_writable_executable_segment":True}
def run(role,scope,gate):
    need(ACTUAL_SCOPE is not None and ACTUAL_SCOPE==scope and role==gate["role"]);context();os.umask(0o077)
    first_ns=ns_id();rows=parse_mounts(proc("/proc/self/mountinfo",65536),role);roots={};fds={};leaves={};written={};files={"archive":{},"tree":{}}
    try:
        for n in ROOTS:
            fds[n]=os.open("/"+n,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC);roots[n]=root_record(fds[n],n,rows,role)
            need(same_root(roots[n],gate["roots"][n]))
        original={k:stock_source(k) for k in SOURCES}
        if role=="WRITER":
            need(all(os.listdir(fd)==[] for fd in fds.values()))
            written[("archive","marker")]=write_leaf(fds["archive"],"archive","marker",0o400,MARKER,rows,roots)
            for k,(_,mode,_) in SOURCES.items():written[("tree",k)]=write_leaf(fds["tree"],"tree",k,mode,original[k],rows,roots)
            for fd in fds.values():os.fsync(fd)
        need(os.listdir(fds["archive"])==["marker"] and set(os.listdir(fds["tree"]))==set(SOURCES))
        for n,k,mode,cap,expected in [("archive","marker",0o400,len(MARKER),MARKER)]+[("tree",k,mode,cap,original[k]) for k,(_,mode,cap) in SOURCES.items()]:
            f,b,rec=read_leaf(fds[n],n,k,mode,cap,rows,role,roots[n]);leaves[(n,k)]=f;need(b==expected)
            if role=="WRITER":need((rec["device"],rec["inode"])==written[(n,k)])
            else:need(rec==gate["files"][n][k])
            files[n][k]=rec
        need(files["tree"]["cat"]["inode"]!=files["tree"]["_struct.so"]["inode"])
        native={"cat":False,"_struct.so":False}
        if role=="READER":
            native={"cat":cat_proof(leaves[("tree","cat")],files["tree"]["cat"]),"_struct.so":struct_proof(leaves[("tree","_struct.so")],files["tree"]["_struct.so"])}
        last=parse_mounts(proc("/proc/self/mountinfo",65536),role);need(rows==last and ns_id()==first_ns)
        for n in ROOTS:need(root_record(fds[n],n,last,role)==roots[n])
        need(os.listdir(fds["archive"])==["marker"] and set(os.listdir(fds["tree"]))==set(SOURCES))
        for (n,k),f in leaves.items():
            s=os.fstat(f);need(key(s)==key(os.stat(k,dir_fd=fds[n],follow_symlinks=False)) and leaf_record(s,read_exact_again(f,files[n][k]["bytes"]))==files[n][k] and key(s)==key(os.fstat(f))==key(os.stat(k,dir_fd=fds[n],follow_symlinks=False)))
            path=("/"+n+("/"+k if role=="READER" and n=="tree" else "")).encode();mount_fd(f,path,last,role,ROOTS[n])
        return {"authority":False,"status":"FICTIONAL_NATIVE_QUOTA_ROLE_PASS","scope_sha256":scope,"role":role,"view":{"namespace":first_ns,"roots":roots,"files":files,"mount_ids":{k.decode("ascii"):v[0] for k,v in rows.items()},"native":native,"source_hashes":{k:h(v) for k,v in original.items()}}}
    finally:
        for fd in leaves.values():os.close(fd)
        for fd in fds.values():os.close(fd)
def main(argv):
    need(ACTUAL_SCOPE is not None and type(argv)is list and len(argv)==3)
    role,scope,want=argv;need(scope==ACTUAL_SCOPE and hex64(scope));context()
    result=run(role,scope,read_gate(want,role,scope));sys.stdout.buffer.write(canonical(result));sys.stdout.buffer.flush()
if __name__=="__main__":
    try:main(sys.argv[1:])
    except Exception:sys.stdout.buffer.write(b'{"authority":false,"status":"HOLD_NO_RETRY"}\n');raise SystemExit(2)
