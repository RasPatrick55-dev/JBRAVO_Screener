"""Fixed neutral native leaf quota proof. Source-only; ACTUAL_SCOPE unbound."""
import hashlib,json,os,re,socket,stat,struct,sys,time
ACTUAL_SCOPE=None
REPORT_CONTEXT=None
CHECK="ADMISSION"
TARGET="NONE"
def target_for(x):
    return {b"/archive":"ARCHIVE",b"/tree":"TREE",b"/tree/cat":"CAT",b"/tree/_struct.so":"STRUCT","archive":"ARCHIVE","tree":"TREE","marker":"MARKER","cat":"CAT","_struct.so":"STRUCT"}.get(x,"OTHER")
def mark(check,target=None):
    global CHECK,TARGET
    CHECK=check
    if target is not None:TARGET=target
def hold_kind(exc):
    import errno
    if type(exc)is Hold:return "CHECK_REFUSED"
    if isinstance(exc,OSError):
        return {errno.EACCES:"OS_EACCES",errno.EPERM:"OS_EPERM",errno.ENOENT:"OS_ENOENT",errno.EINVAL:"OS_EINVAL",errno.ENOSYS:"OS_ENOSYS",errno.EIO:"OS_EIO",errno.ETIMEDOUT:"OS_TIMEOUT"}.get(exc.errno,"OS_OTHER")
    if isinstance(exc,TimeoutError):return "TIMEOUT"
    return "CHECK_ERROR"
def hold_receipt(exc):
    if REPORT_CONTEXT is None:return b'{"authority":false,"status":"HOLD_NO_RETRY"}\n'
    role,scope=REPORT_CONTEXT
    return canonical(dict(authority=False,status="FICTIONAL_NATIVE_QUOTA_ROLE_HOLD",scope_sha256=scope,role=role,check=CHECK,target=TARGET,kind=hold_kind(exc)))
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
    need((mark('GATE_HASH',"REVIEW"),type(raw)is bytes and 0<len(raw)<=8192 and hex64(want) and h(raw)==want and hex64(scope) and role in ("WRITER","READER"))[1])
    x=exact_json(raw);need((mark('GATE_SCHEMA',"REVIEW"),type(x)is dict and set(x)==ROLE_FIELDS and x["schema"]=="FIXED_NATIVE_LEAF_CHILD_SCOPE_R001" and x["owner_scope_sha256"]==scope and x["role"]==role and hex64(x["nonce"]))[1])
    roots=x["roots"];files=x["files"];need((mark('GATE_ROOT_FILE_SETS',"REVIEW"),type(roots)is dict and set(roots)==set(ROOTS) and type(files)is dict and set(files)==set(ROOTS))[1])
    for n in ROOTS:typed_root(roots[n],n)
    need((mark('GATE_DISTINCT_ROOTS',"REVIEW"),roots["archive"]["device"]!=roots["tree"]["device"] and roots["archive"]["mount_id"]!=roots["tree"]["mount_id"])[1])
    if role=="WRITER":need((mark('GATE_WRITER_EMPTY',"REVIEW"),files=={"archive":{},"tree":{}})[1])
    else:
        need((mark('GATE_READER_FILE_SET',"REVIEW"),type(files["archive"])is dict and set(files["archive"])=={"marker"} and type(files["tree"])is dict and set(files["tree"])==set(SOURCES))[1])
        r=typed_leaf(files["archive"]["marker"],0o400,len(MARKER),roots["archive"]);need((mark('GATE_MARKER',"REVIEW"),r["bytes"]==len(MARKER) and r["sha256"]==h(MARKER))[1])
        for n,(_,mode,cap) in SOURCES.items():typed_leaf(files["tree"][n],mode,cap,roots["tree"])
        need((mark('GATE_DISTINCT_LEAVES',"REVIEW"),files["tree"]["cat"]["inode"]!=files["tree"]["_struct.so"]["inode"])[1])
    return x
def read_gate(want,role,scope):
    r=(mark('GATE_OPEN',"REVIEW"),os.open("/review",os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC))[1]
    try:
        a=os.fstat(r);need((mark('GATE_ROOT',"REVIEW"),stat.S_ISDIR(a.st_mode) and a.st_uid==a.st_gid==0 and stat.S_IMODE(a.st_mode)==0o755 and root_key(a)==root_key(os.lstat("/review")) and os.fstatvfs(r).f_flag&os.ST_RDONLY)[1])
        b=(mark('GATE_LEAF_STAT',"REVIEW"),os.stat("ROLE_SCOPE.json",dir_fd=r,follow_symlinks=False))[1]
        need((mark('GATE_LEAF_METADATA',"REVIEW"),stat.S_ISREG(b.st_mode) and b.st_uid==b.st_gid==0 and stat.S_IMODE(b.st_mode)==0o444 and b.st_nlink==1 and 0<b.st_size<=8192)[1])
        f=(mark('GATE_OPEN',"REVIEW"),os.open("ROLE_SCOPE.json",os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC,dir_fd=r))[1]
        try:
            need((mark('GATE_LEAF_IDENTITY',"REVIEW"),key(b)==key(os.fstat(f)))[1]);raw=(mark('GATE_READ',"REVIEW"),bounded(f,8192))[1]
            need((mark('GATE_LEAF_EOF',"REVIEW"),len(raw)==b.st_size and key(b)==key(os.fstat(f))==key((mark('GATE_LEAF_STAT',"REVIEW"),os.stat("ROLE_SCOPE.json",dir_fd=r,follow_symlinks=False))[1]))[1])
        finally:os.close(f)
        need((mark('GATE_ROOT_STABLE',"REVIEW"),root_key(a)==root_key(os.fstat(r))==root_key(os.lstat("/review")))[1])
        return (mark('GATE_SCHEMA',"REVIEW"),validate_gate(raw,want,role,scope))[1]
    finally:os.close(r)
def strict_status(raw):
    d={}
    for line in raw.splitlines():
        if b":" in line:
            k,v=line.split(b":",1);need((mark('STATUS_UNIQUE',"NONE"),k not in d)[1]);d[k]=v.strip()
    need((mark('STATUS_NNP_SECCOMP',"NONE"),d[b"NoNewPrivs"]==b"1" and d[b"Seccomp"]==b"2")[1])
    for k in (b"CapEff",b"CapBnd",b"CapPrm",b"CapInh",b"CapAmb"):need((mark('STATUS_CAPS',"NONE"),re.fullmatch(rb"[0-9a-fA-F]+",d[k]) is not None and int(d[k],16)==0)[1])
def context():
    need((mark('CONTEXT_IDENTITY',"NONE"),sys.version_info[:3]==(3,12,16) and sys.platform=="linux" and os.uname().machine=="x86_64" and os.getuid()==os.geteuid()==os.getgid()==os.getegid()==UID and set(os.getgroups())<={UID})[1])
    need((mark('CONTEXT_FLAGS',"NONE"),sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode and os.getcwd()=="/review")[1])
    need((mark('CONTEXT_ENV',"NONE"),dict(os.environ)=={"HOME":"/tmp","TMPDIR":"/tmp","PATH":"/usr/local/bin:/usr/bin:/bin","LANG":"C.UTF-8"})[1])
    strict_status(proc("/proc/self/status",16384));need((mark('CONTEXT_NETWORK',"NONE"),{n for _,n in socket.if_nameindex()}=={"lo"})[1])
    need((mark('CONTEXT_ROOT_RO_SOCKETS',"NONE"),not os.path.lexists("/var/run/docker.sock") and not os.path.lexists("/run/podman/podman.sock") and all(os.statvfs(p).f_flag&os.ST_RDONLY for p in ("/","/review")))[1])
def parse_mounts(table,role):
    need((mark('MOUNTINFO_HEADER',"NONE"),type(table)is bytes and 0<len(table)<=65536 and table.endswith(b"\n") and role in ("WRITER","READER"))[1])
    wanted={b"/archive",b"/tree"}|({b"/tree/cat",b"/tree/_struct.so"} if role=="READER" else set())
    rows={};proc_rows=0;seenids=set();tmpfs_devs=[]
    for l in table.splitlines():
        f=l.split(b" ");need((mark('MOUNTINFO_ROW',"OTHER"),b"" not in f and b"-" in f)[1]);i=f.index(b"-");need((mark('MOUNTINFO_ROW_SHAPE',"OTHER"),i>=6 and len(f)==i+4)[1])
        need((mark('MOUNTINFO_ID',"OTHER"),re.fullmatch(rb"[1-9][0-9]*",f[0]) is not None and f[0] not in seenids)[1]);seenids.add(f[0])
        dst=f[4]
        if f[i+1]==b"tmpfs":tmpfs_devs.append((dst,tuple(int(x) for x in f[2].split(b":"))))
        if dst==b"/proc":proc_rows+=1;need((mark('MOUNTINFO_PROC',"OTHER"),f[3]==b"/" and f[i+1]==b"proc")[1])
        if not (dst==b"/archive" or dst.startswith(b"/archive/") or dst==b"/tree" or dst.startswith(b"/tree/")):continue
        need((mark('MOUNTINFO_ROOT_SOURCE',target_for(dst)),dst in wanted and dst not in rows and i==6 and f[3]==({b"/tree/cat":b"/cat",b"/tree/_struct.so":b"/_struct.so"}.get(dst,b"/")) and f[i+1:i+3]==[b"tmpfs",b"tmpfs"])[1])
        need((mark('MOUNTINFO_DEVICE',target_for(dst)),re.fullmatch(rb"[0-9]+:[0-9]+",f[2]) is not None)[1])
        opts=f[5].split(b",");sup=f[i+3].split(b",")
        for a in (opts,sup):need((mark('MOUNTINFO_OPTION_GRAMMAR',target_for(dst)),len(a)==len(set(a)) and all(re.fullmatch(rb"[a-z][a-z0-9_-]*(?:=[a-zA-Z0-9._:-]+)?",v) is not None for v in a))[1])
        o=set(opts);leaf=dst in (b"/tree/cat",b"/tree/_struct.so")
        need((mark('MOUNTINFO_BASE_FLAGS',target_for(dst)),{b"nosuid",b"nodev",b"ro" if role=="READER" else b"rw"}<=o and not {b"suid",b"dev",b"rw" if role=="READER" else b"ro"}&o)[1])
        # mountinfo omits exec when it is permitted; absence of noexec plus
        # actual ST_NOEXEC check is decisive. Reject contradictory tokens.
        need((mark('MOUNTINFO_EXEC_POLICY',target_for(dst)),(b"noexec" not in o) if leaf else (b"noexec" in o and b"exec" not in o))[1])
        need((mark('MOUNTINFO_SUPER_RW',target_for(dst)),b"rw" in sup and b"ro" not in sup)[1])
        rows[dst]=(int(f[0]),int(f[1]),tuple(int(x) for x in f[2].split(b":")),leaf)
    need((mark('MOUNTINFO_EXACT_SET',"NONE"),proc_rows==1 and set(rows)==wanted)[1])
    need((mark('MOUNTINFO_DISTINCT_DEVICES',"NONE"),rows[b"/archive"][2]!=rows[b"/tree"][2])[1])
    for dst,dev in tmpfs_devs:
        if dev in (rows[b"/archive"][2],rows[b"/tree"][2]):need((mark('MOUNTINFO_ALIAS',target_for(dst)),dst in wanted and rows[dst][2]==dev)[1])
    if role=="READER":
        for dst in (b"/tree/cat",b"/tree/_struct.so"):need((mark('MOUNTINFO_LEAF_PARENT',target_for(dst)),rows[dst][1]==rows[b"/tree"][0] and rows[dst][2]==rows[b"/tree"][2])[1])
    return rows
def ns_id():
    s=os.stat("/proc/self/ns/mnt");return [s.st_dev,s.st_ino]
def fd_mode(fd,role,exec_allowed,quota):
    v=(mark('FD_STATVFS',None),os.fstatvfs(fd))[1];need((mark('FD_RO_FLAG',None),bool(v.f_flag&os.ST_RDONLY)==(role=="READER"))[1]);need((mark('FD_EXEC_FLAG',None),bool(v.f_flag&os.ST_NOEXEC)==(not exec_allowed))[1]);need((mark('FD_NOSUID_NODEV',None),bool(v.f_flag&os.ST_NOSUID) and bool(v.f_flag&os.ST_NODEV))[1])
    need((mark('FD_QUOTA',None),(v.f_blocks*v.f_frsize,v.f_files)==quota)[1])
def mount_fd(fd,path,rows,role,quota):
    mid,_,dev,leaf=rows[path];s=os.fstat(fd)
    need((mark('FD_MOUNT_ID',target_for(path)),fdinfo(fd)==mid and (os.major(s.st_dev),os.minor(s.st_dev))==dev)[1]);fd_mode(fd,role,leaf,quota);return s
def root_record(fd,n,rows,role):
    path=("/"+n).encode();s=mount_fd(fd,path,rows,role,ROOTS[n])
    need((mark('ROOT_METADATA',target_for(n)),stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==UID and stat.S_IMODE(s.st_mode)==0o700 and root_key(s)==root_key(os.lstat(path)))[1])
    return dict(device=s.st_dev,inode=s.st_ino,uid=s.st_uid,gid=s.st_gid,mode=stat.S_IMODE(s.st_mode),mount_id=rows[path][0],bytes=ROOTS[n][0],inodes=ROOTS[n][1])
def same_root(actual,expected):return all(actual[k]==expected[k] for k in ROOT_FIELDS-{"mount_id"})
def leaf_meta(s,mode,cap):need(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and 0<s.st_size<=cap and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))==(UID,UID,mode))
def leaf_record(s,b):return dict(device=s.st_dev,inode=s.st_ino,uid=s.st_uid,gid=s.st_gid,mode=stat.S_IMODE(s.st_mode),nlink=s.st_nlink,bytes=len(b),sha256=h(b))
def read_leaf(root,n,name,mode,cap,rows,role,expected_root):
    path=("/"+n+("/"+name if role=="READER" and n=="tree" else "")).encode()
    a=(mark('LEAF_STAT',target_for(name)),os.stat(name,dir_fd=root,follow_symlinks=False))[1];leaf_meta(a,mode,cap)
    f=(mark('LEAF_OPEN',target_for(name)),os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC,dir_fd=root))[1]
    try:
        s=mount_fd(f,path,rows,role,ROOTS[n]);need((mark('LEAF_IDENTITY',target_for(name)),key(a)==key(s) and s.st_dev==expected_root["device"] and s.st_ino!=expected_root["inode"])[1])
        b=(mark('LEAF_BODY_READ',target_for(name)),bounded(f,cap))[1];need((mark('LEAF_BODY_EOF',target_for(name)),len(b)==s.st_size and key(s)==key(os.fstat(f))==key((mark('LEAF_STAT',target_for(name)),os.stat(name,dir_fd=root,follow_symlinks=False))[1]))[1])
        return f,b,leaf_record(s,b)
    except BaseException:os.close(f);raise
def elf64(data,kind):
    need((mark('ELF_LENGTH',target_for(kind)),type(data)is bytes and kind in SOURCES and 64<=len(data)<=SOURCES[kind][2])[1])
    need((mark('ELF_MAGIC',target_for(kind)),data[:7]==b"\x7fELF\x02\x01\x01")[1])
    typ,machine,ver,entry,phoff,_,_,eh,phsize,phnum,*_=struct.unpack_from("<HHIQQQIHHHHHH",data,16)
    need((mark('ELF_HEADER',target_for(kind)),machine==62 and ver==1 and eh==64 and phsize==56 and 1<=phnum<=128 and 64<=phoff<=len(data)-56*phnum)[1])
    need((mark('ELF_TYPE',target_for(kind)),typ in (2,3) if kind=="cat" else typ==3)[1])
    interp=[];exec_load=False
    for i in range(phnum):
        pt,flags,off,va,_,filesz,memsz,align=struct.unpack_from("<IIQQQQQQ",data,phoff+56*i)
        need((mark('ELF_SEGMENT_RANGE',target_for(kind)),off<=len(data) and filesz<=len(data)-off)[1])
        if pt==1:
            need((mark('ELF_LOAD_POLICY',target_for(kind)),filesz<=memsz and not(flags&1 and flags&2))[1])
            if flags&1 and memsz>0:
                exec_load=True
                if kind=="cat" and va<=entry<va+memsz:pass
        if pt==3:interp.append(data[off:off+filesz])
    need((mark('ELF_INTERPRETER',target_for(kind)),exec_load and (interp==[b"/lib64/ld-linux-x86-64.so.2\0"] and entry>0 if kind=="cat" else interp==[]))[1])
    if kind=="cat":
        need((mark('ELF_ENTRY',target_for(kind)),any((lambda z:z[0]==1 and z[1]&1 and z[3]<=entry<z[3]+z[6])(struct.unpack_from("<IIQQQQQQ",data,phoff+56*i)) for i in range(phnum)))[1])
    return True
def stock_source(kind):
    path,_,cap=SOURCES[kind];need((mark('STOCK_PATH',target_for(kind)),os.path.realpath(path)==path)[1])
    a=(mark('STOCK_STAT',target_for(kind)),os.lstat(path))[1];need((mark('STOCK_METADATA',target_for(kind)),stat.S_ISREG(a.st_mode) and a.st_uid==a.st_gid==0 and a.st_nlink==1 and 0<a.st_size<=cap and not a.st_mode&0o7022)[1])
    f=(mark('STOCK_OPEN',target_for(kind)),os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK|os.O_CLOEXEC))[1]
    try:
        need((mark('STOCK_RO_READ',target_for(kind)),key(a)==key(os.fstat(f)) and os.fstatvfs(f).f_flag&os.ST_RDONLY)[1]);b=(mark('STOCK_BODY_READ',target_for(kind)),bounded(f,cap))[1]
        need((mark('STOCK_EOF_IDENTITY',target_for(kind)),len(b)==a.st_size and key(a)==key(os.fstat(f))==key((mark('STOCK_STAT',target_for(kind)),os.lstat(path))[1]))[1]);need((mark('STOCK_ELF',target_for(kind)),elf64(b,kind))[1])
        return b
    finally:os.close(f)
def write_leaf(root,n,name,mode,data,rows,roots):
    path=("/"+n).encode();f=(mark('WRITER_EXCLUSIVE_CREATE',target_for(name)),os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=root))[1]
    try:
        s=mount_fd(f,path,rows,"WRITER",ROOTS[n]);need((mark('WRITER_NEW_IDENTITY',target_for(name)),stat.S_ISREG(s.st_mode) and s.st_nlink==1 and s.st_size==0 and s.st_dev==roots[n]["device"] and s.st_ino!=roots[n]["inode"] and (s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))==(UID,UID,0o600))[1])
        off=0
        while off<len(data):
            w=(mark('WRITER_WRITE',target_for(name)),os.write(f,data[off:]))[1];need((mark('WRITER_BODY',target_for(name)),0<w<=len(data)-off)[1]);off+=w
        (mark('WRITER_CHMOD',target_for(name)),os.fchmod(f,mode))[1];(mark('WRITER_FSYNC',target_for(name)),os.fsync(f))[1]
        s=mount_fd(f,path,rows,"WRITER",ROOTS[n]);leaf_meta(s,mode,len(data));need((mark('WRITER_SEAL',target_for(name)),s.st_size==len(data) and key(s)==key(os.stat(name,dir_fd=root,follow_symlinks=False)))[1])
        return (s.st_dev,s.st_ino)
    finally:os.close(f)
def maps_proof(raw,device,inode):
    need((mark('STRUCT_MAPS_LENGTH',"STRUCT"),type(raw)is bytes and 0<len(raw)<=262144 and raw.endswith(b"\n"))[1]);found=0;exec_found=False
    major,minor=device
    for line in raw.splitlines():
        fields=line.split(None,5);need((mark('STRUCT_MAPS_ROW',"STRUCT"),len(fields)>=5)[1])
        addr,perm,off,dev,ino=fields[:5];path=fields[5] if len(fields)==6 else b""
        if int(ino)==inode and tuple(int(v,16) for v in dev.split(b":"))==(major,minor):
            need((mark('STRUCT_MAPS_PERMISSION',"STRUCT"),path==b"/tree/_struct.so" and re.fullmatch(rb"[r-][w-][x-]p",perm) is not None and not(b"w" in perm and b"x" in perm))[1])
            bounds=addr.split(b"-");need((mark('STRUCT_MAPS_BOUNDS',"STRUCT"),len(bounds)==2 and int(bounds[0],16)<int(bounds[1],16))[1]);found+=1;exec_found|=b"x" in perm
    need((mark('STRUCT_MAPS_EXECUTABLE',"STRUCT"),found>0 and exec_found)[1]);return True
AT_EMPTY_PATH=0x1000
EXEC_ARGV=(b"/tree/cat",)
EXEC_ENV=(b"HOME=/tmp",b"TMPDIR=/tmp",b"PATH=/usr/local/bin:/usr/bin:/bin",b"LANG=C.UTF-8")
EXEC_STATUS_CODES={"EACCES","EPERM","ENOENT","EINVAL","ENOSYS","EIO","OTHER","PREEXEC"}
def status_line(code):
    need(type(code)is str and code in EXEC_STATUS_CODES)
    return b"E:"+code.encode("ascii")+b"\n"
def status_code(raw):
    need(type(raw)is bytes and len(raw)<=32)
    if raw==b"":return None
    for code in EXEC_STATUS_CODES:
        if raw==status_line(code):return code
    raise Hold("HOLD_NO_RETRY")
def pidfd_ready(poll,fd):
    import select
    events=poll.poll(0)
    if not events:return False
    need(len(events)==1 and events[0][0]==fd and events[0][1]&select.POLLIN and not events[0][1]&(select.POLLERR|select.POLLNVAL))
    return True
def pipe_reads(fds,caps,until,check):
    import selectors
    data={name:bytearray() for name in fds}
    with selectors.DefaultSelector() as sel:
        for name,f in fds.items():
            os.set_blocking(f,False);sel.register(f,selectors.EVENT_READ,name)
        while sel.get_map():
            mark(check,"CAT");left=until-time.monotonic();need(left>0)
            for k,_ in sel.select(min(left,0.1)):
                name=k.data;out=data[name];cap=caps[name]
                try:v=os.read(k.fd,min(4096,cap+1-len(out)))
                except BlockingIOError:continue
                if not v:sel.unregister(k.fd)
                else:out.extend(v);need(len(out)<=cap)
    return {name:bytes(v) for name,v in data.items()}
def exact_fd_identity(fd,record,before,mid):
    import fcntl
    mark("CAT_HELD_FD_METADATA","CAT");need(type(fd)is int and fd>2 and not os.get_inheritable(fd))
    need(fcntl.fcntl(fd,fcntl.F_GETFL)&os.O_ACCMODE==os.O_RDONLY and fcntl.fcntl(fd,fcntl.F_GETFD)&fcntl.FD_CLOEXEC)
    mark("CAT_HELD_NAME_ID","CAT");need(key(before)==key(os.lstat("/tree/cat"))==key(os.fstat(fd)) and fdinfo(fd)==mid)
    fd_mode(fd,"READER",True,ROOTS["tree"])
    mark("CAT_HELD_CONTENT","CAT");need(leaf_record(before,read_exact_again(fd,record["bytes"]))==record and key(before)==key(os.fstat(fd))==key(os.lstat("/tree/cat")))
def execveat_function():
    # glibc 2.36 execveat wrapper invokes the kernel directly; never use
    # fexecve, /proc/self/fd pathname, or substitute executable.
    import ctypes
    need(os.confstr("CS_GNU_LIBC_VERSION")=="glibc 2.36");lib=ctypes.CDLL(None,use_errno=True);fn=lib.execveat
    fn.argtypes=(ctypes.c_int,ctypes.c_char_p,ctypes.POINTER(ctypes.c_char_p),ctypes.POINTER(ctypes.c_char_p),ctypes.c_int);fn.restype=ctypes.c_int
    argv=(ctypes.c_char_p*(len(EXEC_ARGV)+1))(*EXEC_ARGV,None)
    envp=(ctypes.c_char_p*(len(EXEC_ENV)+1))(*EXEC_ENV,None)
    return fn,argv,envp
def copied_cat_child(fd,before,mid,record,fn,argv,envp,pipes):
    # Sole trusted direct-child branch. Status write end is CLOEXEC and
    # deliberately never closed on a returning path before _exit.
    import ctypes,errno
    status_fd=pipes["status"][1]
    try:
        for k,i in (("stdin",1),("stdout",0),("stderr",0),("go",1),("status",0)):os.close(pipes[k][i])
        for name,i,target in (("stdin",0,0),("stdout",1,1),("stderr",1,2)):
            leaf=pipes[name][i];os.dup2(leaf,target,inheritable=True);os.close(leaf)
        go=pipes["go"][0];need(os.read(go,1)==b"G" and os.read(go,1)==b"");os.close(go)
        exact_fd_identity(fd,record,before,mid)
        need(not os.get_inheritable(status_fd))
        # All other root/leaf FDs are CLOEXEC. No host process or path call.
        rc=fn(fd,b"",argv,envp,AT_EMPTY_PATH)
        err=ctypes.get_errno()
        code={errno.EACCES:"EACCES",errno.EPERM:"EPERM",errno.ENOENT:"ENOENT",errno.EINVAL:"EINVAL",errno.ENOSYS:"ENOSYS",errno.EIO:"EIO"}.get(err,"OTHER") if rc==-1 else "OTHER"
        os.write(status_fd,status_line(code))
    except BaseException:
        try:os.write(status_fd,status_line("PREEXEC"))
        except BaseException:pass
    finally:os._exit(126)
def cat_proof(fd,record):
    # One prospective cooperative held-FD execution identity proof. It does
    # NOT claim external /proc/PID/exe observation (actual prior EACCES).
    import select,signal,errno
    mark("CAT_HELD_FD","CAT");before=os.fstat(fd);mid=fdinfo(fd);exact_fd_identity(fd,record,before,mid)
    mark("CAT_EXECVEAT_SYMBOL","CAT");fn,argv,envp=execveat_function()
    mark("CAT_FORK_ADMISSION","CAT")
    # No concurrent reaper/thread; SIGCHLD default and direct owned PID.
    need(os.listdir("/proc/self/task")==[str(os.getpid())] and signal.getsignal(signal.SIGCHLD)==signal.SIG_DFL)
    until=time.monotonic()+4;pipes={};owned=set();pidfd=None
    def close_fd(x):
        need(x in owned);owned.remove(x);os.close(x)
    try:
        mark("CAT_PRIVATE_PIPES","CAT")
        for n in ("stdin","stdout","stderr","go","status"):
            t=os.pipe2(os.O_CLOEXEC);need(type(t)is tuple and len(t)==2);pipes[n]=t
            need(all(type(x)is int and x>=0 and x not in owned for x in t) and t[0]!=t[1]);owned.update(t)
            for x in t:need(x>2 and x!=fd and not os.get_inheritable(x) and stat.S_ISFIFO(os.fstat(x).st_mode))
        # Inherited non-stdio descriptors must be close-on-exec. The transient
        # enumeration fd may already be closed on listdir return.
        for n in os.listdir("/proc/self/fd"):
            need(re.fullmatch(r"0|[1-9][0-9]*",n) is not None)
            x=int(n)
            if x<=2:continue
            try:inh=os.get_inheritable(x)
            except OSError as exc:
                need(exc.errno==errno.EBADF and x not in owned and x!=fd);continue
            need(not inh)
        mark("CAT_FORK","CAT");pid=os.fork()
        if pid==0:copied_cat_child(fd,before,mid,record,fn,argv,envp,pipes);os._exit(126)
        need(type(pid)is int and pid>0)
        for k,i in (("stdin",0),("stdout",1),("stderr",1),("go",0),("status",1)):close_fd(pipes[k][i])
        mark("CAT_PIDFD_OPEN","CAT");pidfd=os.pidfd_open(pid,0);need(not os.get_inheritable(pidfd))
        poll=select.poll();poll.register(pidfd,select.POLLIN);need(not pidfd_ready(poll,pidfd))
        mark("CAT_PRE_GO_IDENTITY","CAT");exact_fd_identity(fd,record,before,mid);need(time.monotonic()<until and not pidfd_ready(poll,pidfd))
        mark("CAT_GO","CAT");need(os.write(pipes["go"][1],b"G")==1);close_fd(pipes["go"][1])
        # A returning exec call reports finite errno; success closes this
        # CLOEXEC status end. Require direct child still live before input:
        # EOF+momentary live is only the fixed-input admission, not proof of
        # exec success by itself: exit closes FDs before PIDFD may signal.
        # Final exact stdout/EOF/owned wait0 is additionally mandatory.
        raw=pipe_reads({"status":pipes["status"][0]},{"status":32},until,"CAT_EXEC_STATUS_EOF")["status"];close_fd(pipes["status"][0])
        mark("CAT_EXEC_STATUS","CAT");failure=status_code(raw)
        if failure is not None:
            n={"EACCES":errno.EACCES,"EPERM":errno.EPERM,"ENOENT":errno.ENOENT,"EINVAL":errno.EINVAL,"ENOSYS":errno.ENOSYS,"EIO":errno.EIO}.get(failure)
            if n is not None:raise OSError(n,"HOLD_EXECVEAT")
            raise Hold("HOLD_EXECVEAT")
        mark("CAT_EXEC_STATUS_LIVE","CAT");need(time.monotonic()<until and not pidfd_ready(poll,pidfd))
        mark("CAT_INPUT","CAT");need(os.write(pipes["stdin"][1],CAT_INPUT)==len(CAT_INPUT));close_fd(pipes["stdin"][1])
        data=pipe_reads({"stdout":pipes["stdout"][0],"stderr":pipes["stderr"][0]},{"stdout":len(CAT_INPUT),"stderr":0},until,"CAT_PIPE_EOF")
        close_fd(pipes["stdout"][0]);close_fd(pipes["stderr"][0])
        mark("CAT_PIDFD_EXIT","CAT")
        while not pidfd_ready(poll,pidfd):
            left=until-time.monotonic();need(left>0);poll.poll(max(1,min(100,int(left*1000))))
        mark("CAT_OWNED_WAIT","CAT");waited,status=os.waitpid(pid,os.WNOHANG)
        need(waited==pid and os.WIFEXITED(status) and os.WEXITSTATUS(status)==0 and time.monotonic()<=until and data["stdout"]==CAT_INPUT and data["stderr"]==b"")
        mark("CAT_POST_IDENTITY","CAT");exact_fd_identity(fd,record,before,mid)
        return {"held_fd_readonly_identity":True,"held_fd_execveat":True,"cooperative_exec_status_eof_live":True,"owned_direct_child":True,"external_proc_exe_witness":False,"pidfd_exited":True,"fixed_pipe_eof":True,"exit_zero":True}
    finally:
        if pidfd is not None:os.close(pidfd)
        for x in tuple(owned):os.close(x)
        # No kill, force cleanup, fallback, or retry on uncertain result.
def read_exact_again(fd,n):
    os.lseek(fd,0,os.SEEK_SET);b=bounded(fd,n);need(len(b)==n);return b
def struct_proof(fd,record):
    import ctypes
    path="/tree/_struct.so";s=os.fstat(fd)
    need((mark('STRUCT_SOURCE_RECHECK',"STRUCT"),key(s)==key(os.lstat(path)) and leaf_record(s,read_exact_again(fd,record["bytes"]))==record)[1])
    obj=(mark('STRUCT_DLOPEN',"STRUCT"),ctypes.CDLL(path,mode=os.RTLD_LOCAL|os.RTLD_NOW))[1]
    need((mark('STRUCT_MAPS',"STRUCT"),bool(obj._handle) and maps_proof((mark('STRUCT_MAPS_READ',"STRUCT"),proc("/proc/self/maps",262144))[1],(os.major(s.st_dev),os.minor(s.st_dev)),s.st_ino))[1])
    need((mark('STRUCT_POST_IDENTITY',"STRUCT"),key(s)==key(os.fstat(fd))==key(os.lstat(path)))[1])
    return {"exact_readonly_leaf_mapping":True,"executable_segment":True,"no_writable_executable_segment":True}
def run(role,scope,gate):
    need((mark('ROLE_GATE',"NONE"),ACTUAL_SCOPE is not None and ACTUAL_SCOPE==scope and role==gate["role"])[1]);context();os.umask(0o077)
    first_ns=ns_id();rows=parse_mounts((mark('MOUNTINFO_READ',"NONE"),proc("/proc/self/mountinfo",65536))[1],role);roots={};fds={};leaves={};written={};files={"archive":{},"tree":{}}
    try:
        for n in ROOTS:
            fds[n]=(mark('ROOT_OPEN',target_for(n)),os.open("/"+n,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC))[1];roots[n]=root_record(fds[n],n,rows,role)
            need((mark('ROOT_GATE_BIND',target_for(n)),same_root(roots[n],gate["roots"][n]))[1])
        original={k:stock_source(k) for k in SOURCES}
        if role=="WRITER":
            need((mark('WRITER_EMPTY',"NONE"),all(os.listdir(fd)==[] for fd in fds.values()))[1])
            written[("archive","marker")]=write_leaf(fds["archive"],"archive","marker",0o400,MARKER,rows,roots)
            for k,(_,mode,_) in SOURCES.items():written[("tree",k)]=write_leaf(fds["tree"],"tree",k,mode,original[k],rows,roots)
            for fd in fds.values():(mark('WRITER_ROOT_FSYNC',"NONE"),os.fsync(fd))[1]
        need((mark('ENTRY_SET',"NONE"),os.listdir(fds["archive"])==["marker"] and set(os.listdir(fds["tree"]))==set(SOURCES))[1])
        for n,k,mode,cap,expected in [("archive","marker",0o400,len(MARKER),MARKER)]+[("tree",k,mode,cap,original[k]) for k,(_,mode,cap) in SOURCES.items()]:
            f,b,rec=read_leaf(fds[n],n,k,mode,cap,rows,role,roots[n]);leaves[(n,k)]=f;need((mark('LEAF_SOURCE_MATCH',target_for(k)),b==expected)[1])
            if role=="WRITER":need((mark('WRITER_WRITTEN_IDENTITY',target_for(k)),(rec["device"],rec["inode"])==written[(n,k)])[1])
            else:need((mark('LEAF_HOST_RECORD',target_for(k)),rec==gate["files"][n][k])[1])
            files[n][k]=rec
        need((mark('DISTINCT_LEAVES',"TREE"),files["tree"]["cat"]["inode"]!=files["tree"]["_struct.so"]["inode"])[1])
        native={"cat":False,"_struct.so":False}
        if role=="READER":
            native={"cat":cat_proof(leaves[("tree","cat")],files["tree"]["cat"]),"_struct.so":struct_proof(leaves[("tree","_struct.so")],files["tree"]["_struct.so"])}
        last=parse_mounts((mark('MOUNTINFO_READ',"NONE"),proc("/proc/self/mountinfo",65536))[1],role);need((mark('POST_NAMESPACE_MOUNT_STABLE',"NONE"),rows==last and ns_id()==first_ns)[1])
        for n in ROOTS:need((mark('POST_ROOT_STABLE',target_for(n)),root_record(fds[n],n,last,role)==roots[n])[1])
        need((mark('POST_ENTRY_SET',"NONE"),os.listdir(fds["archive"])==["marker"] and set(os.listdir(fds["tree"]))==set(SOURCES))[1])
        for (n,k),f in leaves.items():
            s=os.fstat(f);need((mark('POST_LEAF_STABLE',target_for(k)),key(s)==key(os.stat(k,dir_fd=fds[n],follow_symlinks=False)) and leaf_record(s,read_exact_again(f,files[n][k]["bytes"]))==files[n][k] and key(s)==key(os.fstat(f))==key(os.stat(k,dir_fd=fds[n],follow_symlinks=False)))[1])
            path=("/"+n+("/"+k if role=="READER" and n=="tree" else "")).encode();mount_fd(f,path,last,role,ROOTS[n])
        return {"authority":False,"status":"FICTIONAL_NATIVE_QUOTA_ROLE_PASS","scope_sha256":scope,"role":role,"view":{"namespace":first_ns,"roots":roots,"files":files,"mount_ids":{k.decode("ascii"):v[0] for k,v in rows.items()},"native":native,"source_hashes":{k:h(v) for k,v in original.items()}}}
    finally:
        for fd in leaves.values():os.close(fd)
        for fd in fds.values():os.close(fd)
def main(argv):
    global REPORT_CONTEXT
    need((mark('ADMISSION',"NONE"),ACTUAL_SCOPE is not None and type(argv)is list and len(argv)==3)[1])
    role,scope,want=argv;need((mark('ADMISSION_SCOPE',"NONE"),scope==ACTUAL_SCOPE and hex64(scope) and role in ("WRITER","READER"))[1]);REPORT_CONTEXT=(role,scope);context()
    result=run(role,scope,read_gate(want,role,scope));sys.stdout.buffer.write(canonical(result));sys.stdout.buffer.flush()
if __name__=="__main__":
    try:main(sys.argv[1:])
    except Exception as exc:sys.stdout.buffer.write(hold_receipt(exc));sys.stdout.buffer.flush();raise SystemExit(2)
