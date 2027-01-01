"""Exact root-owned review stage for public fictional fixture only."""
import os,stat,sys,json,hashlib,re,base64,time
ACTUAL_SCOPE=None
NAMES=("handoff_contract.py","native_mount_policy.py","native_child_bound.py","child_loader.py","ROLE_SCOPE.json")
def need(v):
    if not v:raise ValueError("HOLD")
def h(b):return hashlib.sha256(b).hexdigest()
def canon(x):return (json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode("ascii")
def guard(x):
    need(time.monotonic_ns()+2_000_000_000<=x["end"] and time.time_ns()+2_000_000_000<=x["wall"])
def main():
    need(ACTUAL_SCOPE is not None and len(sys.argv)==3 and sys.argv[1]==ACTUAL_SCOPE and os.geteuid()==os.getuid()==0)
    b=base64.b64decode(sys.argv[2],validate=True);need(0<len(b)<=64000);x=json.loads(b)
    need(b==canon(x) and set(x)=={"parent","files","end","wall"} and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}",x["parent"]))
    need(type(x["files"])is dict and set(x["files"])==set(NAMES))
    files={k:base64.b64decode(v,validate=True) for k,v in x["files"].items()};need(all(0<len(v)<=32768 for v in files.values()) and sum(map(len,files.values()))<=40000)
    guard(x);parent=os.open(x["parent"],os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        a=os.fstat(parent);need(stat.S_ISDIR(a.st_mode) and a.st_uid>0 and stat.S_IMODE(a.st_mode) in (0o700,0o711) and (a.st_dev,a.st_ino)==(os.lstat(x["parent"]).st_dev,os.lstat(x["parent"]).st_ino))
        guard(x);os.mkdir("review",0o755,dir_fd=parent);guard(x)
        r=os.open("review",os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=parent)
        try:
            z=os.fstat(r);need(z.st_uid==z.st_gid==0 and stat.S_IMODE(z.st_mode)==0o755 and os.listdir(r)==[])
            for k in NAMES:
                guard(x);f=os.open(k,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o400,dir_fd=r)
                try:
                    v=files[k];need(os.write(f,v)==len(v));os.fchmod(f,0o444);os.fsync(f);guard(x)
                finally:os.close(f)
            for k in NAMES:
                f=os.open(k,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=r)
                try:
                    a1=os.fstat(f);need(stat.S_ISREG(a1.st_mode) and a1.st_uid==a1.st_gid==0 and stat.S_IMODE(a1.st_mode)==0o444 and a1.st_nlink==1 and a1.st_size==len(files[k]))
                    need(os.read(f,a1.st_size+1)==files[k] and os.read(f,1)==b"");b1=os.fstat(f);c1=os.stat(k,dir_fd=r,follow_symlinks=False)
                    key=lambda s:(s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode,s.st_size,s.st_nlink,s.st_mtime_ns,s.st_ctime_ns)
                    need(key(a1)==key(b1)==key(c1));guard(x)
                finally:os.close(f)
            need(set(os.listdir(r))==set(NAMES) and (z.st_dev,z.st_ino)==(os.fstat(r).st_dev,os.fstat(r).st_ino)==(os.stat("review",dir_fd=parent,follow_symlinks=False).st_dev,os.stat("review",dir_fd=parent,follow_symlinks=False).st_ino))
            os.fsync(r);guard(x)
        finally:os.close(r)
        need((a.st_dev,a.st_ino)==(os.fstat(parent).st_dev,os.fstat(parent).st_ino));guard(x)
        sys.stdout.buffer.write(canon({"files":{k:h(files[k]) for k in NAMES},"authority":False}))
    finally:os.close(parent)
if __name__=="__main__":
    try:main()
    except Exception:sys.stdout.buffer.write(b'{"status":"HOLD_STAGE_NO_RETRY","authority":false}\n');raise SystemExit(2)
