"""Exact private shared tree/result parent, held-FD access only. No live entrypoint."""
import os,stat,re,hashlib
import noexec_dirfd_role as role
import private_result_lane as result
import held_archive_reader as ar
import owned_fetch_port as port
ACTUAL_WORK_LANE_SEAL="b25cee600484414fc566fe444680c49cfabacb7e7655e71fd7adc24e9a96b51a"
PRIOR=("acquire.intent","acquire.transport","observer-1.json","observer-2.json")
WRITER_RECEIPT="writer-tree.json"
CAP=16*1024*1024
def need(x,k):
    if not x:raise ValueError(k)
def h(x):return type(x)is str and re.fullmatch("[0-9a-f]{64}",x) is not None
def pin_shape(p,device,cap):
    need(type(p)is dict and set(p)=={"device","inode","size","sha256"} and type(p["device"])is int and p["device"]==device and type(p["inode"])is int and p["inode"]>0 and type(p["size"])is int and 0<p["size"]<=cap and h(p["sha256"]),"PIN")
def quota_admission(plan,frsize,bavail,favail):
    dirs,files,_=role.plan_inventory(plan)
    need(all(type(x)is int and x>0 for x in (frsize,bavail,favail)) and frsize==4096,"QUOTA")
    # Conservative tmpfs allocation: each nonempty file rounded to whole pages,
    # one page per directory plus 16MiB receipt and 1MiB metadata reserve.
    need_bytes=sum(((v[0]+frsize-1)//frsize)*frsize for v in files.values())+len(dirs)*frsize+CAP+1024*1024
    need(need_bytes<=bavail*frsize and len(dirs)+len(files)+1<=favail,"QUOTA_RESERVE")
    return need_bytes
def snapshot_lists(v):
    # Exact JSON to immutable tuple conversion for custody path/identity arrays.
    need(type(v)is list and len(v)==6,"SNAPSHOT")
    p,n,mid,ds,fs,sr=v
    need(type(p)is list and type(ds)is list and type(fs)is list and type(sr)is list,"SNAPSHOT")
    def pairs(rows):
        need(all(type(x)is list and len(x)==2 and type(x[0])is list and type(x[1])is list for x in rows),"SNAPSHOT_ROWS")
        return tuple((tuple(x[0]),tuple(x[1])) for x in rows)
    need(all(type(x)is list for x in sr),"SEALED_ROWS")
    return tuple(p),n,mid,pairs(ds),pairs(fs),tuple(tuple(x) for x in sr)
def thaw_plan(x):
    need(type(x)is dict and set(x)=={"files","dirs","omitted","original","bytes","fixture_only","authority"} and x["fixture_only"] is False and x["authority"] is False,"PLAN")
    need(type(x["files"])is list and type(x["dirs"])is list and type(x["omitted"])is list,"PLAN")
    need(all(type(a)is list and len(a)==4 and type(a[0])is list for a in x["files"]) and all(type(a)is list for a in x["dirs"]),"PLAN_ROWS")
    p={**x,"files":tuple((tuple(a[0]),*a[1:]) for a in x["files"]),"dirs":tuple(tuple(a) for a in x["dirs"]),"omitted":tuple(x["omitted"])}
    role.plan_inventory(p);return p
class WorkLane:
    def __init__(self,key,archive_key,nonce,prior,guard,readonly):
        need(ACTUAL_WORK_LANE_SEAL is not None,"ACTUAL_WORK_LANE_UNBOUND")
        need(os.getuid()==os.geteuid()==os.getgid()==os.getegid()==65532 and type(key)is tuple and len(key)==2 and all(type(v)is int and v>0 for v in key) and type(archive_key)is tuple and len(archive_key)==2 and archive_key[0]!=key[0] and type(nonce)is str and re.fullmatch("[a-f0-9]{64}",nonce) and type(readonly)is bool,"WORK_CONTEXT")
        names=set(PRIOR)|({WRITER_RECEIPT} if readonly else set())
        need(type(prior)is dict and set(prior)==names,"PRIOR_NAMES")
        for n,p in prior.items():pin_shape(p,key[0],CAP+128 if n==WRITER_RECEIPT else result.CAP+128)
        self.key=key;self.rootname="jbravo-qa-"+nonce[:32];self.prior=prior;self.guard=guard;self.readonly=readonly;self.md=None;self.flags=None;self.fd=None
        guard();self.fd=os.open("/work",os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
        try:self.mid=ar.mount_id(self.fd);self.check("SEALED" if readonly else "EMPTY")
        except BaseException:self.close();raise
    def check(self,phase):
        self.guard();s=os.fstat(self.fd);n=os.stat("/work",follow_symlinks=False)
        need(ar.root_shape(s,self.key) and ar.same_stat(s)==ar.same_stat(n) and ar.mount_id(self.fd)==self.mid,"WORK_ROOT")
        dev=f"{os.major(s.st_dev)}:{os.minor(s.st_dev)}".encode();md=role.mount_row(ar.read_proc("/proc/self/mountinfo",65536),self.mid,dev,self.readonly)
        flags=role.vfs_policy(os.fstatvfs(self.fd),self.readonly,(os.ST_RDONLY,os.ST_NOSUID,os.ST_NODEV,os.ST_NOEXEC))
        if self.md is None:self.md=md;self.flags=flags
        else:need(self.md==md and self.flags==flags,"WORK_DRIFT")
        expected=set(self.prior)
        if phase in ("TREE","SEALED","EMITTED"):expected.add(self.rootname)
        if phase=="EMITTED":expected.add(WRITER_RECEIPT)
        need(phase in ("EMPTY","TREE","SEALED","EMITTED") and set(os.listdir(self.fd))==expected,"WORK_INVENTORY")
        self.guard()
    def read(self,name):
        need(name in self.prior,"WORK_READ_NAME")
        p=self.prior[name];key=(p["device"],p["inode"]);self.guard()
        before=os.stat(name,dir_fd=self.fd,follow_symlinks=False);need(ar.file_shape(before,key,p["size"]),"WORK_READ_NAME")
        fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=self.fd)
        try:
            s=os.fstat(fd);need(ar.same_stat(s)==ar.same_stat(before) and ar.mount_id(fd)==self.mid and os.fstatvfs(fd).f_flag==self.flags,"WORK_READ_FD")
            b=bytearray();left=p["size"]
            while left:
                self.guard();q=os.read(fd,min(left,65536));self.guard();need(0<len(q)<=left,"WORK_READ_SHORT");b.extend(q);left-=len(q)
            need(os.read(fd,1)==b"" and ar.same_stat(os.fstat(fd))==ar.same_stat(s)==ar.same_stat(os.stat(name,dir_fd=self.fd,follow_symlinks=False)) and ar.mount_id(fd)==self.mid and os.fstatvfs(fd).f_flag==self.flags,"WORK_READ_DRIFT")
            raw=bytes(b);need(hashlib.sha256(raw).hexdigest()==p["sha256"],"WORK_READ_SHA");return raw
        finally:os.close(fd)
    def verify_prior(self):
        for name in self.prior:self.guard();self.read(name)
    def emit(self,value):
        need(self.readonly is False,"WORK_RO");self.check("TREE")
        header,body=result.frame(value);need(len(body)<=CAP,"WORK_RECEIPT_CAP");self.guard()
        fd=os.open(WRITER_RECEIPT,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=self.fd)
        try:
            st=os.fstat(fd);key=(st.st_dev,st.st_ino);need(ar.file_shape(st,key,0) and key[0]==self.key[0] and ar.mount_id(fd)==self.mid,"WORK_CREATE")
            port.write_all(fd,header,self.guard);port.write_all(fd,body,self.guard);self.guard();os.fsync(fd);self.guard()
            st=os.fstat(fd);need(ar.file_shape(st,key,len(header)+len(body)) and ar.same_stat(st)==ar.same_stat(os.stat(WRITER_RECEIPT,dir_fd=self.fd,follow_symlinks=False)) and ar.mount_id(fd)==self.mid and os.fstatvfs(fd).f_flag==self.flags,"WORK_RECEIPT")
            pin={"device":key[0],"inode":key[1],"size":len(header)+len(body),"sha256":hashlib.sha256(header+body).hexdigest()}
        finally:os.close(fd)
        self.guard();os.fsync(self.fd);self.guard();self.check("EMITTED");self.verify_prior();return pin
    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None
def actual_dispatch(*a,**k):raise ValueError("ACTUAL_WORK_LANE_UNBOUND")
