"""Exact official upstream containers/common v0.57.4 profile; no operation on import.
Projection follows pkg/seccomp/seccomp_linux.go setupSeccomp, cap Bounding empty,
native amd64. No claim of Ubuntu downstream byte equivalence."""
import hashlib,json,os,stat
PROFILE_SHA="cc374cf23846ce1f62f4dc807a8e2b8673c783c6f56cb475467621035d281e6c"
PROFILE_SIZE=16401
EXPECTED_POLICY_SHA="0a305e976b9acee07c9c3e9035da9cde358ab28583f7900f4871b0f97223747a"
PROFILE_COMMIT="215e898615b7de5f789be60784b8303f2ab6de3d"
ARCHES=["SCMP_ARCH_X86_64","SCMP_ARCH_X86","SCMP_ARCH_X32"]
ERRNO={"EPERM":1,"EINVAL":22,"ENOSYS":38}
def need(v):
    if not v:raise RuntimeError("SECCOMP_UPSTREAM_HOLD")
def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def project(raw):
    need(type(raw)is bytes and len(raw)==PROFILE_SIZE and hashlib.sha256(raw).hexdigest()==PROFILE_SHA)
    p=json.loads(raw)
    need(set(p)=={"defaultAction","defaultErrnoRet","defaultErrno","archMap","syscalls"})
    need(p["defaultAction"]=="SCMP_ACT_ERRNO" and p["defaultErrnoRet"]==ERRNO[p["defaultErrno"]]==38)
    a=[x for x in p["archMap"] if x["architecture"]==ARCHES[0]]
    need(a==[{"architecture":ARCHES[0],"subArchitectures":ARCHES[1:]}] and len(p["syscalls"])==35)
    out=[]
    for r in p["syscalls"]:
        need(set(r)=={"names","action","args","comment","includes","excludes"}|(set(r)&{"errno","errnoRet"}))
        inc,exc=r["includes"],r["excludes"]
        need(set(inc)<= {"arches","caps"} and set(exc)<= {"arches","caps"})
        # Go source filters by native architecture and bounding capability set.
        # Empty bounding caps: every capability include fails and no cap exclude matches.
        if "amd64" in exc.get("arches",[]):continue
        if inc.get("arches") and "amd64" not in inc["arches"]:continue
        if inc.get("caps"):continue
        need(r["action"] in ("SCMP_ACT_ALLOW","SCMP_ACT_ERRNO") and type(r["names"])is list and bool(r["names"]))
        z={"names":r["names"],"action":r["action"]}
        if "errno" in r:
            need(r["errnoRet"]==ERRNO[r["errno"]]);z["errnoRet"]=r["errnoRet"]
        else:need("errnoRet" not in r)
        if r["args"]:
            args=[]
            for a in r["args"]:
                need(set(a)=={"index","value","valueTwo","op"})
                need(all(type(a[k])is int and a[k]>=0 for k in ("index","value","valueTwo")) and 0<=a["index"]<=5)
                need(a["op"] in ("SCMP_CMP_EQ","SCMP_CMP_NE","SCMP_CMP_MASKED_EQ"))
                # OCI v1.1.0 LinuxSeccompArg ValueTwo is omitempty.
                j={k:v for k,v in a.items() if k!="valueTwo" or v!=0};args.append(j)
            z["args"]=args
        out.append(z)
    need(len(out)==22 and sum(len(x["names"]) for x in out)==437)
    expected={"defaultAction":"SCMP_ACT_ERRNO","defaultErrnoRet":38,"architectures":ARCHES,"syscalls":out}
    need(hashlib.sha256(canonical(expected)).hexdigest()==EXPECTED_POLICY_SHA)
    return expected
def verify_spec(actual,expected):
    # Exact logical OCI value comparison; no arbitrary extra fields, reordered
    # arrays or alternate policy. Canonical bytes distinguish bool from int.
    need(type(actual)is dict and canonical(actual)==canonical(expected))
    return hashlib.sha256(canonical(expected)).hexdigest()
def readback(path,expected_identity=None,diag=None):
    # The profile lives in a private sibling of the Podman engine root.
    # Podman CreateContainer chmods runroot ancestors with |0111 if not root-
    # owned; it must never chmod the sibling itself. The enclosing job root
    # can transition 0700 -> 0711, with no added read/write permission.
    path=str(path)
    parent_path=os.path.dirname(path);outer_path=os.path.dirname(parent_path)
    def mark(x):
        if diag is not None:diag["predicate"]=x
    def directory(p,modes):
        need(os.path.realpath(p)==p)
        z=os.lstat(p)
        need(stat.S_ISDIR(z.st_mode) and z.st_uid==os.geteuid() and stat.S_IMODE(z.st_mode) in modes)
        return (z.st_dev,z.st_ino,z.st_uid,z.st_gid),stat.S_IMODE(z.st_mode)
    def ident(x):return (x.st_dev,x.st_ino,x.st_uid,x.st_gid,x.st_mode,x.st_nlink,x.st_size,x.st_mtime_ns,x.st_ctime_ns)
    mark("EXACT_REALPATH")
    need(os.path.realpath(path)==path)
    mark("PRIVATE_SIBLING_PARENT")
    parent,parent_mode=directory(parent_path,(0o700,))
    mark("OUTER_JOB_ROOT")
    outer,outer_mode=directory(outer_path,(0o700,0o711))
    if diag is not None:diag.update(parent_mode=parent_mode,outer_mode=outer_mode)
    mark("DIRECTORY_IDENTITY")
    if expected_identity is not None:need((parent,outer)==expected_identity[1:])
    mark("FILE_OPEN")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        mark("FILE_METADATA")
        s=os.fstat(fd)
        need(stat.S_ISREG(s.st_mode) and s.st_uid==os.geteuid() and stat.S_IMODE(s.st_mode)==0o400 and s.st_nlink==1 and s.st_size==PROFILE_SIZE)
        mark("FILE_READ")
        with os.fdopen(fd,"rb",closefd=False) as f:raw=f.read(PROFILE_SIZE+1)
        mark("FILE_STABILITY")
        t=os.fstat(fd);n=os.lstat(path)
        identity=(ident(s),parent,outer)
        need(ident(s)==ident(t)==ident(n))
        mark("FILE_IDENTITY")
        need(expected_identity is None or expected_identity==identity)
        mark("DIRECTORY_STABILITY")
        need(directory(parent_path,(0o700,))==(parent,parent_mode) and directory(outer_path,(0o700,0o711))==(outer,outer_mode))
        mark("EXACT_BYTES_SHA")
        need(len(raw)==PROFILE_SIZE and hashlib.sha256(raw).hexdigest()==PROFILE_SHA)
        mark("COMPLETE")
        return identity,{"bytes":PROFILE_SIZE,"sha256":PROFILE_SHA}
    finally:os.close(fd)
def stage(root,raw):
    expected=project(raw)
    path=root/"seccomp-upstream-v0.57.4.json"
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o400)
    try:
        with os.fdopen(fd,"wb",closefd=False) as f:
            f.write(raw);f.flush()
        os.fchmod(fd,0o400)
    finally:os.close(fd)
    identity,pin=readback(path)
    return str(path),identity,pin,expected
