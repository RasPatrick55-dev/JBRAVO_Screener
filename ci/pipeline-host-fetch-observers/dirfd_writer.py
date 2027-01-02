"""Source-only Linux dirfd materialization seam. Actual Linux gate is unbound.
Only neutral in-memory fixture adapter may exercise the controller today.
"""
import os, stat, re, hashlib, sys
from dataclasses import dataclass
ACTUAL_LINUX_QUALIFICATION="b25cee600484414fc566fe444680c49cfabacb7e7655e71fd7adc24e9a96b51a"
class Hold(ValueError):pass
def need(x,code):
    if not x:raise Hold(code)
def sha(x):return hashlib.sha256(x).hexdigest()
@dataclass(frozen=True)
class File:
    path:tuple
    body:bytes
    digest:str
    mode:int
@dataclass(frozen=True)
class Plan:
    dirs:tuple
    files:tuple
    count:int
    total:int
def make_plan(records,archives,receipts,exact_exec,m):
    # The source-pinned R002 module is supplied by independent future binder.
    m.layout_review(records,archives,receipts)
    need(type(exact_exec) is dict and len(exact_exec)<=32,"EXEC_SCOPE")
    need(all(type(k) is str and type(v) is str and re.fullmatch("[0-9a-f]{64}",v) for k,v in exact_exec.items()),"EXEC_SCOPE")
    ds=set();files=[];native={}
    for rec,raw in zip(records,archives):
        tree,got=m.package_review(raw,rec);base=m.parts(rec["location"])
        for leaf,(body,archive_exec) in tree.items():
            path=base+m.parts(leaf);name="/".join(path);digest=sha(body)
            for j in range(1,len(path)):ds.add(path[:j])
            if leaf in got["native"]:native[name]=digest
            if name in exact_exec:
                # Archive mode is never authority. Only exact independently
                # approved native entry can gain owner execute permission.
                need(native.get(name)==exact_exec[name]==digest,"EXEC_NATIVE_PIN")
            files.append(File(path,body,digest,0o500 if name in exact_exec else 0o400))
    need(set(exact_exec)<=set(native),"EXEC_MISSING")
    need(len(ds)<=40000 and len(files)<=40000,"PLAN_CAP")
    files=tuple(sorted(files,key=lambda f:f.path))
    dirs=tuple(sorted(ds,key=lambda d:(len(d),d)))
    return Plan(dirs,files,len(files),sum(len(f.body) for f in files))
def validate_plan(plan):
    need(type(plan) is Plan and type(plan.files) is tuple and type(plan.dirs) is tuple and type(plan.count) is int and type(plan.total) is int and 0<len(plan.files)==plan.count<=40000 and len(plan.dirs)<=40000,"PLAN")
    need(0<=plan.total<=256*1024*1024,"PLAN_CAP")
    def checked_path(p):
        need(type(p) is tuple and 1<=len(p)<=64,"PATH_TYPE")
        for c in p:component(c)
        need(sum(len(c) for c in p)+len(p)-1<=1024,"PATH_CAP")
    for d in plan.dirs:checked_path(d)
    ds=set(plan.dirs)
    need(len(ds)==len(plan.dirs) and plan.dirs==tuple(sorted(ds,key=lambda d:(len(d),d))),"DIR_ORDER")
    fs=set();case={};total=0
    for d in plan.dirs:
        need(all(d[:j] in ds for j in range(1,len(d))),"DIR_BIND")
        key=tuple(c.lower() for c in d);need(key not in case,"CASE_COLLISION");case[key]=d
    for f in plan.files:
        need(type(f) is File and type(f.body) is bytes and type(f.digest) is str and re.fullmatch("[0-9a-f]{64}",f.digest) and sha(f.body)==f.digest and type(f.mode) is int and f.mode in (0o400,0o500),"FILE_PIN")
        checked_path(f.path)
        need(f.path not in fs and f.path not in ds and all(f.path[:j] in ds for j in range(1,len(f.path))),"PATH_BIND")
        key=tuple(c.lower() for c in f.path);need(key not in case,"CASE_COLLISION");case[key]=f.path
        total+=len(f.body);need(total<=256*1024*1024,"PLAN_CAP");fs.add(f.path)
    need(total==plan.total,"PLAN_CAP")
    return fs
def component(s):
    need(type(s) is str and re.fullmatch(r"[A-Za-z0-9_@.+~-][A-Za-z0-9_@.+~ -]{0,199}",s) and s not in (".","..") and not s.endswith((".", " ")),"COMPONENT")
def run_controller(plan,adapter):
    # Fixture seam only. Actual adapter constructor unconditionally refuses while unbound.
    fs=validate_plan(plan)
    for p in plan.dirs+tuple(f.path for f in plan.files):
        for c in p:component(c)
    try:
        adapter.begin()
        for d in plan.dirs:adapter.create_dir(d)
        for f in plan.files:adapter.create_file(f)
        children={():set()}
        for d in plan.dirs:children.setdefault(d,set());children.setdefault(d[:-1],set()).add(d[-1])
        for f in plan.files:children[f.path[:-1]].add(f.path[-1])
        # Close writable leaf handles before independent reopen and enumeration.
        for f in plan.files:adapter.readback_file(f)
        for d in reversed(plan.dirs):adapter.seal_dir(d)
        adapter.seal_dir(())
        for d in ((),)+plan.dirs:adapter.verify_dir(d,children[d])
        for f in plan.files:adapter.readback_file(f)
        adapter.finish()
        return {"files":plan.count,"bytes":plan.total,"directories":len(plan.dirs)+1,"readback":True,"fixture_only":True,"actual_qualification":False,"immutable_mount":False}
    finally:adapter.close()
def parse_fdinfo(raw):
    need(type(raw) is bytes and 0<len(raw)<=1024 and raw.isascii() and raw.endswith(b"\n"),"FDINFO")
    ids=[]
    for line in raw.splitlines():
        if line.startswith(b"mnt_id:"):
            q=re.fullmatch(rb"mnt_id:[\t ]+([1-9][0-9]{0,9})",line);need(q is not None,"FDINFO_MOUNT");ids.append(int(q[1]))
    need(len(ids)==1,"FDINFO_MOUNT");return ids[0]
def parse_mountinfo(raw,expected_id,expected_device,expected_path="/work"):
    """Pure predicate. Actual kernel procfs provenance and mount namespace ID
    independently qualified externally. Only exact private tmpfs root accepted."""
    need(type(raw) is bytes and 0<len(raw)<=65536 and raw.isascii() and raw.endswith(b"\n"),"MOUNTINFO")
    need(type(expected_id) is int and expected_id>0 and type(expected_device) is tuple and len(expected_device)==2 and all(type(x) is int and x>=0 for x in expected_device) and expected_path=="/work","MOUNT_EXPECTATION")
    found=[];ids=set();paths=[]
    for line in raw.splitlines():
        t=line.split(b" ");need(len(t)>=10 and t.count(b"-")==1 and all(t),"MOUNTINFO_ROW")
        k=t.index(b"-");need(k>=6 and len(t)==k+4,"MOUNTINFO_ROW")
        need(re.fullmatch(rb"[1-9][0-9]{0,9}",t[0]) and re.fullmatch(rb"[1-9][0-9]{0,9}",t[1]),"MOUNTINFO_ID")
        i=int(t[0]);need(i not in ids,"MOUNTINFO_DUPLICATE");ids.add(i)
        paths.append(t[4])
        if i==expected_id:
            need(t[2]==("%d:%d"%expected_device).encode() and t[3]==b"/" and t[4]==expected_path.encode() and t[k+1]==b"tmpfs","MOUNTINFO_IDENTITY")
            opt=set(t[5].split(b","))
            need({b"rw",b"nosuid",b"nodev",b"noexec"}<=opt and not (opt & {b"ro",b"suid",b"dev",b"exec"}) and k==6,"MOUNTINFO_PRIVATE")
            found.append(i)
    need(found==[expected_id] and paths.count(expected_path.encode())==1,"MOUNTINFO_UNIQUE")
    return expected_id
class LinuxDirfdAdapter:
    """Prospective Linux-only OS implementation. Not callable in R003.
    Requires external genuine owner, exact source/OS/loader/ABI/process isolation
    verification before an independently reviewed successor can bind its gate.
    Holds only root/parent fds long-term; each traversal checks known identity.
    """
    def __init__(self,parent_fd,parent_identity,root_name,uid,gid,mount_id=None):
        need(ACTUAL_LINUX_QUALIFICATION is not None,"HOLD_LINUX_GATE_UNBOUND")
        need(sys.platform=="linux" and type(root_name) is str and re.fullmatch("jbravo-qa-[0-9a-f]{32}",root_name),"ROOT_NAME")
        need(type(parent_fd) is int and parent_fd>=0 and type(uid) is int and type(gid) is int and type(parent_identity) is tuple and len(parent_identity)==5 and all(type(x) is int and x>=0 for x in parent_identity),"ROOT_IDENTITY")
        need(os.geteuid()==uid!=0 and os.getegid()==gid,"UNPRIVILEGED")
        need(type(mount_id) is int and mount_id>0,"MOUNT_ID_UNBOUND")
        self.parent_id=parent_identity;self.name=root_name
        self.mount_id=mount_id;self.uid=uid;self.gid=gid;self.root=None;self.ids={};self.fileids={};self.sealed=set();self.seen_ids={(parent_identity[0],parent_identity[1])}
        self.dirflags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC
        # Acquire the owned parent fd last; all validation/allocation above.
        self.parent=os.dup(parent_fd)
    def proc_exact(self,p,cap):
        # Exact kernel procfs route; independent mount-namespace/procfs source
        # identity required by external neutral admission. No raw bytes output.
        fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
        try:
            b=bytearray()
            while True:
                q=os.read(fd,min(4096,cap-len(b)+1))
                if not q:break
                b.extend(q);need(len(b)<=cap,"PROC_CAP")
            return bytes(b)
        finally:os.close(fd)
    def check_mount_fd(self,fd):
        need(parse_fdinfo(self.proc_exact("/proc/self/fdinfo/"+str(fd),1024))==self.mount_id,"MOUNT_ID_DRIFT")
    def check_mount_table(self):
        self.check_mount_fd(self.parent)
        st=os.fstat(self.parent)
        need(parse_mountinfo(self.proc_exact("/proc/self/mountinfo",65536),self.mount_id,(os.major(st.st_dev),os.minor(st.st_dev)))==self.mount_id,"MOUNT_TABLE_DRIFT")
    def ident(self,s):return (s.st_dev,s.st_ino)
    def check_parent(self):
        self.check_mount_fd(self.parent);s=os.fstat(self.parent)
        need(stat.S_ISDIR(s.st_mode) and (s.st_dev,s.st_ino,s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))==self.parent_id and s.st_uid==self.uid and stat.S_IMODE(s.st_mode)==0o700,"PARENT_DRIFT")
        return s
    def check_dir(self,fd,p):
        self.check_mount_fd(fd);s=os.fstat(fd);need(stat.S_ISDIR(s.st_mode) and self.ident(s)==self.ids[p] and s.st_dev==self.parent_id[0] and s.st_uid==self.uid and s.st_gid==self.gid and stat.S_IMODE(s.st_mode)==(0o500 if p in self.sealed else 0o700),"DIR_DRIFT")
        return s
    def named_dir(self,par,name,p):
        before=os.stat(name,dir_fd=par,follow_symlinks=False);need(stat.S_ISDIR(before.st_mode),"DIR_NAMED")
        fd=os.open(name,self.dirflags,dir_fd=par)
        try:
            after=self.check_dir(fd,p);again=os.stat(name,dir_fd=par,follow_symlinks=False)
            need(self.ident(before)==self.ident(after)==self.ident(again) and stat.S_ISDIR(again.st_mode),"DIR_NAME_DRIFT")
            return fd
        except BaseException:os.close(fd);raise
    def root_check(self):
        self.check_parent();s=self.check_dir(self.root,());n=os.stat(self.name,dir_fd=self.parent,follow_symlinks=False)
        need(stat.S_ISDIR(n.st_mode) and self.ident(n)==self.ident(s),"ROOT_NAME_DRIFT")
    def open_dir(self,p):
        self.root_check();fd=os.dup(self.root)
        try:
            for j,name in enumerate(p,1):
                component(name);n=self.named_dir(fd,name,p[:j]);os.close(fd);fd=n
            return fd
        except BaseException:os.close(fd);raise
    def begin(self):
        self.check_mount_table();self.check_parent()
        # No pre-existing root accepted; one exclusive mkdir.
        os.mkdir(self.name,0o700,dir_fd=self.parent)
        self.root=os.open(self.name,self.dirflags,dir_fd=self.parent)
        st=os.fstat(self.root);i=self.ident(st);need(i not in self.seen_ids,"ROOT_ALIAS");self.ids[()]=i;self.seen_ids.add(i)
        self.root_check();need(not os.listdir(self.root),"ROOT_NOT_EMPTY");os.fsync(self.parent)
    def create_dir(self,p):
        need(p and p not in self.ids and len(self.ids)<160001,"DIR_DUPLICATE")
        par=self.open_dir(p[:-1])
        try:
            component(p[-1]);os.mkdir(p[-1],0o700,dir_fd=par)
            fd=os.open(p[-1],self.dirflags,dir_fd=par)
            try:
                st=os.fstat(fd);i=self.ident(st);need(i not in self.seen_ids,"DIR_ALIAS");self.ids[p]=i;self.seen_ids.add(i);self.check_dir(fd,p)
                n=os.stat(p[-1],dir_fd=par,follow_symlinks=False)
                need(stat.S_ISDIR(n.st_mode) and self.ident(n)==self.ident(st) and not os.listdir(fd),"DIR_NEW")
                os.fsync(fd)
            finally:os.close(fd)
            os.fsync(par)
        finally:os.close(par)
    def file_check(self,fd,p,expected_mode,expected_len):
        self.check_mount_fd(fd);s=os.fstat(fd)
        need(stat.S_ISREG(s.st_mode) and self.ident(s)==self.fileids[p] and s.st_dev==self.parent_id[0] and s.st_uid==self.uid and s.st_gid==self.gid and s.st_nlink==1 and stat.S_IMODE(s.st_mode)==expected_mode and s.st_size==expected_len,"FILE_DRIFT")
        return s
    def named_file(self,par,name,p,s):
        n=os.stat(name,dir_fd=par,follow_symlinks=False)
        need(stat.S_ISREG(n.st_mode) and self.ident(n)==self.ident(s) and n.st_nlink==1 and n.st_size==s.st_size and stat.S_IMODE(n.st_mode)==stat.S_IMODE(s.st_mode),"FILE_NAME_DRIFT")
    def create_file(self,f):
        need(type(f) is File and (type(f.body) is bytes or (type(f.body) is memoryview and f.body.readonly and type(f.body.obj) is bytes)) and 0<=len(f.body)<=32*1024*1024 and type(f.digest) is str and re.fullmatch("[0-9a-f]{64}",f.digest) and sha(f.body)==f.digest and type(f.mode) is int and f.mode in (0o400,0o500),"FILE_VIEW_PIN")
        need(type(f.path) is tuple and len(f.path)>0,"PATH_TYPE")
        for c in f.path:component(c)
        p=f.path;need(p not in self.fileids and len(self.fileids)<80000,"FILE_DUPLICATE");par=self.open_dir(p[:-1])
        try:
            component(p[-1])
            fd=os.open(p[-1],os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=par)
            try:
                s=os.fstat(fd);i=self.ident(s);need(i not in self.seen_ids,"FILE_ALIAS");self.fileids[p]=i;self.seen_ids.add(i);self.file_check(fd,p,0o600,0);self.named_file(par,p[-1],p,s)
                pos=0
                while pos<len(f.body):
                    n=os.write(fd,memoryview(f.body)[pos:pos+65536]);need(0<n<=min(65536,len(f.body)-pos),"WRITE");pos+=n
                os.fsync(fd);os.fchmod(fd,f.mode);os.fsync(fd)
                s=self.file_check(fd,p,f.mode,len(f.body));self.named_file(par,p[-1],p,s)
            finally:os.close(fd)
            os.fsync(par)
        finally:os.close(par)
    def readback_file(self,f):
        return self.readback_spec(f.path,len(f.body),f.digest,f.mode)
    def readback_spec(self,p,size,digest,mode):
        need(type(p) is tuple and len(p)>0 and type(size) is int and 0<=size<=32*1024*1024 and type(digest) is str and re.fullmatch("[0-9a-f]{64}",digest) and type(mode) is int and mode in (0o400,0o500),"READBACK_SPEC")
        for c in p:component(c)
        par=self.open_dir(p[:-1])
        try:
            # Check named type before open; O_NONBLOCK prevents FIFO blocking on
            # concurrent replacement, actual sole-writer premise required.
            n=os.stat(p[-1],dir_fd=par,follow_symlinks=False)
            need(stat.S_ISREG(n.st_mode) and self.ident(n)==self.fileids[p],"FILE_NAME_DRIFT")
            fd=os.open(p[-1],os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=par)
            try:
                s=self.file_check(fd,p,mode,size);self.named_file(par,p[-1],p,s)
                h=hashlib.sha256();nread=0
                while nread<size:
                    b=os.read(fd,min(65536,size-nread));need(b,"READ_SHORT");h.update(b);nread+=len(b)
                need(os.read(fd,1)==b"" and h.hexdigest()==digest,"READ_HASH")
                t=self.file_check(fd,p,mode,size);self.named_file(par,p[-1],p,t)
                need((s.st_ctime_ns,s.st_mtime_ns)==(t.st_ctime_ns,t.st_mtime_ns),"READ_DRIFT")
            finally:os.close(fd)
        finally:os.close(par)
    def seal_dir(self,p):
        fd=self.open_dir(p)
        try:os.fsync(fd);os.fchmod(fd,0o500);self.sealed.add(p);self.check_dir(fd,p);os.fsync(fd)
        finally:os.close(fd)
    def verify_dir(self,p,names):
        fd=self.open_dir(p)
        try:
            before=self.check_dir(fd,p);actual=os.listdir(fd);need(len(actual)==len(names) and set(actual)==names,"DIR_EXTRA_OR_MISSING")
            after=self.check_dir(fd,p);need((before.st_ctime_ns,before.st_mtime_ns)==(after.st_ctime_ns,after.st_mtime_ns),"DIR_READ_DRIFT")
        finally:os.close(fd)
    def custody_snapshot(self):
        self.root_check();self.check_mount_table()
        return (self.parent_id,self.name,self.mount_id,tuple(sorted(self.ids.items())),tuple(sorted(self.fileids.items())),tuple(sorted(self.sealed)))
    def finish(self):self.root_check();self.check_mount_table();os.fsync(self.parent)
    def close(self):
        if self.root is not None:os.close(self.root);self.root=None
        if self.parent is not None:os.close(self.parent);self.parent=None
ACTUAL_READER_SEAL="b25cee600484414fc566fe444680c49cfabacb7e7655e71fd7adc24e9a96b51a"
class LinuxReadbackAdapter(LinuxDirfdAdapter):
    """Prospective independent read-only process seam. Hard-unbound; no actual
    process, mount, identity, descriptor or writer closure qualification here.
    Must receive exact external custody snapshot and trusted parent FD in a
    separately owned read-only observer process. No mutating method allowed."""
    def __init__(self,parent_fd,custody,uid,gid):
        need(ACTUAL_READER_SEAL is not None,"HOLD_ACTUAL_READER_UNBOUND")
        need(sys.platform=="linux" and type(parent_fd) is int and parent_fd>=0 and type(uid) is int and type(gid) is int and os.geteuid()==uid!=0 and os.getegid()==gid,"READER_CONTEXT")
        need(type(custody) is tuple and len(custody)==6,"READER_CUSTODY")
        parent,name,mount,dirs,files,sealed=custody
        need(type(parent) is tuple and len(parent)==5 and all(type(v) is int and v>=0 for v in parent) and type(name) is str and re.fullmatch("jbravo-qa-[0-9a-f]{32}",name) and type(mount) is int and mount>0,"READER_ROOT")
        need(type(dirs) is tuple and type(files) is tuple and type(sealed) is tuple,"READER_CUSTODY")
        self.parent_id=parent;self.name=name;self.mount_id=mount
        self.uid=uid;self.gid=gid;self.root=None;self.ids=dict(dirs);self.fileids=dict(files);self.sealed=set(sealed)
        self.seen_ids=set(self.ids.values())|set(self.fileids.values())|{(parent[0],parent[1])}
        need(len(self.ids)==len(dirs)<=160001 and len(self.fileids)==len(files)<=80000 and len(self.sealed)==len(sealed) and self.sealed<=set(self.ids) and len(self.seen_ids)==len(self.ids)+len(self.fileids)+1,"READER_ALIAS")
        self.dirflags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC
        self.parent=os.dup(parent_fd)
    def begin(self):
        self.check_mount_table();self.check_parent()
        self.root=self.named_dir(self.parent,self.name,());self.root_check()
    def finish(self):self.root_check();self.check_mount_table()
    def create_dir(self,*a):raise Hold("READER_READ_ONLY")
    def create_file(self,*a):raise Hold("READER_READ_ONLY")
    def seal_dir(self,*a):raise Hold("READER_READ_ONLY")
    def custody_snapshot(self):raise Hold("READER_NOT_WRITER")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY_NO_AUTHORITY")
