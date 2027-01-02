"""Prospective root-owned fixed stage. No actual stage authority."""
import os,stat,re,time,hashlib
import stock_material_loader as sl
ACTUAL_STAGE_SEAL="589a7e7b073ba1117937e3b119d4fb8de4f20ec821eee91c7aac03121a18530c"
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def dir_identity(s):
    need(stat.S_ISDIR(s.st_mode),"STAGE_DIRECTORY")
    return [s.st_dev,s.st_ino,s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode)]
def fix_fresh_mode(fd,named_before,guard):
    """Only newly exclusive, empty, retained root. Never chmod an old path."""
    before=os.fstat(fd);key=dir_identity(before)
    need(key==dir_identity(named_before) and before.st_uid==before.st_gid==0 and key[4] in (0o700,0o755) and os.listdir(fd)==[],"STAGE_FRESH_ROOT")
    if key[4]!=0o755:
        guard();os.fchmod(fd,0o755);guard()
    after=dir_identity(os.fstat(fd));need(after==key[:4]+[0o755] and os.listdir(fd)==[],"STAGE_ROOT_MODE")
    return after
def validate_stage_receipt(q,role,path,manifest_pin,loader_pin,gate_pin):
    need(type(q)is dict and set(q)=={"role","path","parent_identity","review_identity","source_manifest_sha256","loader_sha256","gate_sha256","authority"} and q["role"]==role and q["path"]==path and q["source_manifest_sha256"]==manifest_pin and q["loader_sha256"]==loader_pin and q["gate_sha256"]==gate_pin and q["authority"] is False,"STAGE_RECEIPT")
    parent,review=q["parent_identity"],q["review_identity"]
    for x in (parent,review):need(type(x)is list and len(x)==5 and all(type(v)is int and v>=0 for v in x) and x[0]>0 and x[1]>0,"STAGE_IDENTITY")
    need(parent[2]>0 and parent[4]==0o711 and review[2:]==[0,0,0o755] and parent[:2]!=review[:2] and parent[0]==review[0],"STAGE_IDENTITY")
    return q

def stage(parent,role,source_files,manifest_raw,manifest_pin,gate_raw,gate_pin,scope_pin,loader_raw,loader_pin,deadline_ns):
    need(ACTUAL_STAGE_SEAL is not None and ACTUAL_STAGE_SEAL==manifest_pin,"STAGE_UNBOUND")
    need(os.getuid()==os.geteuid()==0 and os.getgid()==os.getegid()==0 and type(parent)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}",parent),"STAGE_PARENT")
    need(role in ("WRITER","READER_1","READER_2"),"ROLE")
    manifest=sl.manifest(manifest_raw,manifest_pin)
    g=sl.strict(gate_raw,sl.CAP);need(deadline_ns<=g["phase_end_ns"],"STAGE_DEADLINE");sl.gate(gate_raw,gate_pin,role,manifest_pin,scope_pin,g["run_sha256"],g["claim_sha256"],g["phase_end_ns"])
    need(type(source_files)is dict and set(source_files)==set(sl.FILES) and all(type(b)is bytes and [len(b),sl.sha(b)]==manifest[k] for k,b in source_files.items()),"SOURCE_BYTES")
    need(type(loader_raw)is bytes and 0<len(loader_raw)<=65536 and sl.sha(loader_raw)==loader_pin,"LOADER_PIN")
    last=time.monotonic_ns();need(type(deadline_ns)is int and last<deadline_ns,"DEADLINE")
    def guard():
        nonlocal last
        now=time.monotonic_ns();need(last<=now<deadline_ns,"DEADLINE");last=now
    guard();fd=os.open(parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        s=os.fstat(fd);need(stat.S_ISDIR(s.st_mode) and s.st_uid>0 and stat.S_IMODE(s.st_mode)==0o711 and sl.fid(s)==sl.fid(os.stat(parent,follow_symlinks=False)),"PARENT")
        name="review-"+role.lower();guard();os.mkdir(name,0o755,dir_fd=fd);guard()
        root=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=fd)
        try:
            identity=fix_fresh_mode(root,os.stat(name,dir_fd=fd,follow_symlinks=False),guard)
            need(identity==dir_identity(os.stat(name,dir_fd=fd,follow_symlinks=False)),"STAGE_ROOT_NAME")
            rs=os.fstat(root)
            data={**source_files,"SOURCE_MANIFEST.json":manifest_raw,"ROLE_GATE.json":gate_raw,"stock_material_loader.py":loader_raw}
            for key,body in sorted(data.items()):
                guard();leaf=os.open(key,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o400,dir_fd=root)
                try:
                    view=memoryview(body);offset=0
                    while offset<len(view):
                        guard();n=os.write(leaf,view[offset:offset+65536]);need(type(n)is int and 0<n<=min(65536,len(view)-offset),"WRITE_SHORT");offset+=n
                    guard();os.fchmod(leaf,0o444);guard();os.fsync(leaf);guard()
                finally:os.close(leaf)
            for key,body in data.items():
                if key=="stock_material_loader.py":
                    # Self bytes pinned externally, use same exact readback
                    # primitive with a separately allowed fixed self leaf.
                    got=capture_loader(root,len(body),guard)
                else:got=sl.capture(root,key,len(body),guard)
                need(got==body,"STAGE_READBACK")
            need(set(os.listdir(root))==set(data) and (rs.st_dev,rs.st_ino)==(os.fstat(root).st_dev,os.fstat(root).st_ino)==(os.stat(name,dir_fd=fd,follow_symlinks=False).st_dev,os.stat(name,dir_fd=fd,follow_symlinks=False).st_ino),"STAGE_ROOT_DRIFT")
            guard();os.fsync(root);guard()
        finally:os.close(root)
        need(dir_identity(s)==dir_identity(os.fstat(fd))==dir_identity(os.stat(parent,follow_symlinks=False)),"PARENT_DRIFT")
        guard();os.fsync(fd);guard()
        return validate_stage_receipt({"role":role,"path":parent+"/"+name,"parent_identity":dir_identity(s),"review_identity":identity,"source_manifest_sha256":manifest_pin,"loader_sha256":loader_pin,"gate_sha256":gate_pin,"authority":False},role,parent+"/"+name,manifest_pin,loader_pin,gate_pin)
    finally:os.close(fd)
def capture_loader(root,size,guard):
    name="stock_material_loader.py";guard();s=os.stat(name,dir_fd=root,follow_symlinks=False)
    need(stat.S_ISREG(s.st_mode) and s.st_uid==s.st_gid==0 and stat.S_IMODE(s.st_mode)==0o444 and s.st_nlink==1 and s.st_size==size,"LOADER_STAGE")
    fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=root)
    try:
        need(sl.fid(os.fstat(fd))==sl.fid(s),"LOADER_STAGE")
        out=bytearray()
        while len(out)<size:
            guard();b=os.read(fd,min(65536,size-len(out)));need(bool(b),"LOADER_SHORT");out.extend(b)
        need(os.read(fd,1)==b"" and sl.fid(os.fstat(fd))==sl.fid(s)==sl.fid(os.stat(name,dir_fd=root,follow_symlinks=False)),"LOADER_DRIFT");guard();return bytes(out)
    finally:os.close(fd)
def recheck(receipt,source_files,manifest_raw,gate_raw,loader_raw,guard):
    """Immediately before each launch: root helper re-opens exact staged paths,
    verifies retained parent/review identities and all known source bytes.
    Runner-owned parent can rename under a malicious administrator; trust
    boundary not a claim of atomic pathname custody."""
    need(ACTUAL_STAGE_SEAL is not None and ACTUAL_STAGE_SEAL==receipt.get("source_manifest_sha256"),"STAGE_UNBOUND")
    role=receipt["role"];path=receipt["path"];parent,name=path.rsplit("/",1)
    need(re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}",parent) and name=="review-"+role.lower(),"STAGE_PATH")
    validate_stage_receipt(receipt,role,path,sl.sha(manifest_raw),sl.sha(loader_raw),sl.sha(gate_raw))
    manifest=sl.manifest(manifest_raw,receipt["source_manifest_sha256"])
    need(type(source_files)is dict and set(source_files)==set(sl.FILES) and all(type(b)is bytes and [len(b),sl.sha(b)]==manifest[k] for k,b in source_files.items()),"SOURCE_BYTES")
    data={**source_files,"SOURCE_MANIFEST.json":manifest_raw,"ROLE_GATE.json":gate_raw,"stock_material_loader.py":loader_raw}
    guard();fd=os.open(parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        need(dir_identity(os.fstat(fd))==receipt["parent_identity"]==dir_identity(os.stat(parent,follow_symlinks=False)),"PARENT_DRIFT")
        root=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=fd)
        try:
            need(dir_identity(os.fstat(root))==receipt["review_identity"]==dir_identity(os.stat(name,dir_fd=fd,follow_symlinks=False)) and set(os.listdir(root))==set(data),"REVIEW_DRIFT")
            for key,body in data.items():
                got=capture_loader(root,len(body),guard) if key=="stock_material_loader.py" else sl.capture(root,key,len(body),guard)
                need(got==body,"SOURCE_DRIFT")
            need(dir_identity(os.fstat(root))==receipt["review_identity"]==dir_identity(os.stat(name,dir_fd=fd,follow_symlinks=False)) and set(os.listdir(root))==set(data),"REVIEW_DRIFT")
        finally:os.close(root)
        need(dir_identity(os.fstat(fd))==receipt["parent_identity"]==dir_identity(os.stat(parent,follow_symlinks=False)),"PARENT_DRIFT");guard()
    finally:os.close(fd)
    guard();return receipt

def actual_dispatch(*args,**kwargs):raise Hold("ACTUAL_STAGE_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
