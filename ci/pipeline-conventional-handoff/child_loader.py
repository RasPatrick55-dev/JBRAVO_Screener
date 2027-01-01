"""Pinned /review loader for isolated child, inert without future exact owner."""
import base64,hashlib,json,os,re,stat,sys,types
ACTUAL_OWNER_SCOPE_SHA=None
ACTUAL_MODULE_PINS=None
MODULES=("handoff_contract","native_mount_policy","native_child_bound")
ROOT="/review"
def need(v):
    if not v:raise RuntimeError("HOLD_NO_RETRY")
def h(x):return type(x)is str and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def canonical(x):return json.dumps(x,separators=(",",":"),sort_keys=True,ensure_ascii=True,allow_nan=False).encode("ascii")
def decode_gate(raw,want,role,scope):
    need(h(want) and h(scope) and role in ("WRITER","READER") and type(raw)is bytes and 0<len(raw)<=4096 and hashlib.sha256(raw).hexdigest()==want)
    def pairs(p):
        d={}
        for k,v in p:need(k not in d);d[k]=v
        return d
    def bad(v):raise ValueError("HOLD")
    x=json.loads(raw,object_pairs_hook=pairs,parse_constant=bad)
    need(raw==canonical(x)+b"\n" and type(x)is dict and set(x)=={"schema","owner_scope_sha256","nonce","root","roles","source_manifest_sha256"})
    need(x["schema"]=="FIXED_NEUTRAL_CHILD_SCOPE_R001" and x["owner_scope_sha256"]==scope and h(x["nonce"]) and h(x["source_manifest_sha256"]) and x["roles"]==["WRITER","READER"])
    r=x["root"];need(type(r)is dict and set(r)=={"device","inode","uid","gid","mode"})
    need(all(type(r[k])is int and r[k]>0 for k in ("device","inode")) and all(type(r[k])is int for k in ("uid","gid","mode")) and (r["uid"],r["gid"],r["mode"])==(65532,65532,0o700))
    return x
def key(s):return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def read_leaf(root,name,cap,expected_size=None):
    need(name in tuple(n+".py" for n in MODULES)+("ROLE_SCOPE.json",))
    def meta(s):
        need(stat.S_ISREG(s.st_mode) and s.st_uid==s.st_gid==0 and stat.S_IMODE(s.st_mode)==0o444 and s.st_nlink==1 and 0<s.st_size<=cap)
        if expected_size is not None:need(s.st_size==expected_size)
    a=os.stat(name,dir_fd=root,follow_symlinks=False);meta(a)
    fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=root)
    try:
        b=os.fstat(fd);meta(b);need(key(a)==key(b));out=bytearray()
        while True:
            c=os.read(fd,min(4096,cap-len(out)+1))
            if not c:break
            out.extend(c);need(len(out)<=cap)
        need(len(out)==a.st_size and key(a)==key(os.fstat(fd))==key(os.stat(name,dir_fd=root,follow_symlinks=False)))
        return bytes(out)
    finally:os.close(fd)
def main(argv):
    need(ACTUAL_OWNER_SCOPE_SHA is not None and type(ACTUAL_MODULE_PINS)is dict and set(ACTUAL_MODULE_PINS)==set(MODULES))
    need(type(argv)is list and len(argv)==3);role,scope,want=argv;need(scope==ACTUAL_OWNER_SCOPE_SHA)
    need(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode and sys.version_info[:3]==(3,12,16) and os.getuid()==os.geteuid()==65532)
    root=os.open(ROOT,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        a=os.fstat(root);need(stat.S_ISDIR(a.st_mode) and a.st_uid==a.st_gid==0 and stat.S_IMODE(a.st_mode)==0o755 and os.fstatvfs(root).f_flag&os.ST_RDONLY)
        need(key(a)==key(os.lstat(ROOT)))
        g=decode_gate(read_leaf(root,"ROLE_SCOPE.json",4096),want,role,scope)
        modules={}
        for name in MODULES:
            rec=ACTUAL_MODULE_PINS[name];need(type(rec)is tuple and len(rec)==2 and type(rec[0])is int and h(rec[1]))
            raw=read_leaf(root,name+".py",65536,rec[0]);need(hashlib.sha256(raw).hexdigest()==rec[1]);modules[name]=raw
        need(key(a)==key(os.fstat(root))==key(os.lstat(ROOT)))
    finally:os.close(root)
    # Immutable exact source bytes, all validated before any exec. The only
    # loaded names are fixed and cannot replace an existing stdlib module.
    for name in MODULES:
        need(name not in sys.modules)
        mod=types.ModuleType(name);mod.__file__="/review/"+name+".py";sys.modules[name]=mod
        exec(compile(modules[name],mod.__file__,"exec"),mod.__dict__)
    sys.modules["native_child_bound"].EXPECTED_SUBTREE=("/jbravo-handoff-"+g["nonce"]).encode("ascii")
    result=sys.modules["native_child_bound"].bound_role(role,scope,g["root"])
    sys.stdout.buffer.write(canonical(result)+b"\n");sys.stdout.buffer.flush()
if __name__=="__main__":
    try:main(sys.argv[1:])
    except Exception:
        # No raw path, ID, exception, gate or fixture bytes in public diagnostics.
        sys.stdout.buffer.write(b'{"authority":false,"status":"HOLD_NO_RETRY"}\n');raise SystemExit(2)
