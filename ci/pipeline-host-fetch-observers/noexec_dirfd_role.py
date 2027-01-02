"""Source-only exact noexec directory writer/readback role. No live entrypoint."""
import os,stat,re,sys,hashlib
import dirfd_writer as w
import materialization as m
ACTUAL_ROLE_SEAL="64bd9767c633359ea17259a528077022341d61ede6e63c35e73ca9dffe8dae91"
ROOT="/work"
BYTES=640*1024*1024
INODES=262144
UID=GID=65532
def need(ok,c):
    if not ok:raise ValueError(c)
def h(v):return type(v)is str and re.fullmatch("[0-9a-f]{64}",v) is not None
def mount_row(raw,mid,device,readonly):
    # Current role-local mount IDs need not equal writer/reader historical IDs.
    need(type(raw)is bytes and 0<len(raw)<=65536 and raw.isascii() and raw.endswith(b"\n") and type(mid)is int and mid>0 and type(device)is bytes and re.fullmatch(rb"[0-9]+:[0-9]+",device) and type(readonly)is bool,"MOUNTINFO")
    seen=set();found=[];proc=0
    for line in raw.splitlines():
        t=line.split(b" ");need(all(t) and t.count(b"-")==1 and len(t)>=10,"MOUNTINFO")
        k=t.index(b"-");need(k>=6 and len(t)==k+4 and re.fullmatch(rb"[1-9][0-9]*",t[0]) and t[0] not in seen,"MOUNTINFO")
        seen.add(t[0]);need(re.fullmatch(rb"(?:0|[1-9][0-9]*):(?:0|[1-9][0-9]*)",t[2]),"MOUNT_DEVICE")
        if t[4]==b"/proc":
            proc+=1;need(t[3]==b"/" and t[k+1]==b"proc","PROC_SHAPE")
        need(not t[4].startswith(b"/work/"),"MOUNT_NESTED")
        need(t[2]!=device or t[4]==b"/work","MOUNT_DEVICE_ALIAS")
        if t[0]!=str(mid).encode() and t[4]!=b"/work":continue
        need(t[0]==str(mid).encode() and t[4]==b"/work" and k==6 and t[2]==device and t[3]==b"/" and t[7:9]==[b"tmpfs",b"tmpfs"],"MOUNT_SHAPE")
        opts=t[5].split(b",");sup=t[9].split(b",")
        for tokens in (opts,sup):
            need(len(tokens)==len(set(tokens))==len({v.split(b"=",1)[0] for v in tokens}) and all(re.fullmatch(rb"[a-z][a-z0-9_-]*(?:=[a-zA-Z0-9._:-]+)?",v) for v in tokens),"MOUNT_OPTIONS")
            need(not any(a in tokens and b in tokens for a,b in ((b"rw",b"ro"),(b"exec",b"noexec"),(b"dev",b"nodev"),(b"suid",b"nosuid"))),"MOUNT_OPPOSITE")
        desired=b"ro" if readonly else b"rw";other=b"rw" if readonly else b"ro"
        need({desired,b"nosuid",b"nodev",b"noexec"}<=set(opts) and not ({other,b"exec",b"dev",b"suid"}&set(opts)),"MOUNT_POLICY")
        need(b"rw" in sup and b"ro" not in sup,"SUPERBLOCK")
        found.append(line)
    need(len(found)==1 and proc==1,"MOUNT_COUNT")
    return hashlib.sha256(found[0]).hexdigest()
def vfs_policy(v,readonly,flags):
    ro,no_suid,no_dev,no_exec=flags
    need(all(type(x)is int and x>0 for x in flags) and len(set(flags))==4,"FLAG_MASK")
    need(type(v.f_flag)is int and v.f_flag&(no_suid|no_dev|no_exec)==no_suid|no_dev|no_exec and bool(v.f_flag&ro) is readonly,"VFS_FLAGS")
    need(type(v.f_frsize)is int and v.f_frsize>0 and v.f_frsize*v.f_blocks==BYTES and v.f_files==INODES,"VFS_QUOTA")
    return v.f_flag
def plan_inventory(plan):
    need(type(plan)is dict and plan["authority"] is False and type(plan["fixture_only"])is bool,"PLAN")
    fs=plan["files"];ds=plan["dirs"];omitted=plan["omitted"]
    need(type(fs)is tuple and type(ds)is tuple and type(omitted)is tuple and 0<len(fs)<=80000 and len(ds)<=160000 and len(fs)+len(omitted)==plan["original"],"PLAN_COUNTS")
    if not plan["fixture_only"]:
        need(len(fs)==8084 and len(omitted)==2 and plan["original"]==8086,"HISTORICAL_COUNT")
        need(set(omitted)=={m.INSPECTION_RESOLVE_PIN[0]+"/"+x for x in m.INSPECTION_RESOLVE_PAIR},"OMITTED_SCOPE")
    dirs={(),*ds};need(len(dirs)==len(ds)+1 and tuple(sorted(ds,key=lambda p:(len(p),p)))==ds,"DIRS")
    files={};children={p:set() for p in dirs};total=0;spell={}
    for p in ds:
        need(type(p)is tuple and p and p[:-1] in dirs,"DIR_PARENT")
        need(m.parts("/".join(p))==p and ".bin" not in (v.lower() for v in p),"DIR_PATH")
        children[p[:-1]].add(p[-1]);spell["/".join(p).lower()]="/".join(p)
    need(len(spell)==len(ds),"DIR_CASE")
    for p,n,hs,mode in fs:
        need(type(p)is tuple and p and p[:-1] in dirs and p not in dirs and p not in files,"FILE_PARENT")
        need(m.parts("/".join(p))==p and ".bin" not in (v.lower() for v in p),"FILE_PATH")
        key="/".join(p).lower();need(key not in spell,"FILE_CASE");spell[key]="/".join(p)
        need(type(n)is int and 0<=n<=32*1024*1024 and h(hs) and type(mode)is int and mode==0o400,"FILE_SPEC")
        files[p]=(n,hs,mode);children[p[:-1]].add(p[-1]);total+=n
    need(total==plan["bytes"] and total<=512*1024*1024,"PLAN_BYTES")
    for p in omitted:
        x=m.parts(p);need(p.lower() not in spell and "node_modules" in x,"OMITTED_PRESENT")
    need(len(set(omitted))==len(omitted),"OMITTED_DUPLICATE")
    return dirs,files,children
def local_custody(snapshot,plan,local_mid,*,sealed):
    dirs,files,_=plan_inventory(plan)
    need(type(snapshot)is tuple and len(snapshot)==6 and type(local_mid)is int and local_mid>0 and type(sealed)is bool,"CUSTODY")
    parent,name,historical_mid,dr,fr,sr=snapshot
    need(type(parent)is tuple and len(parent)==5 and all(type(x)is int and x>=0 for x in parent) and parent[2:]==(UID,GID,0o700) and type(name)is str and re.fullmatch("jbravo-qa-[0-9a-f]{32}",name) and type(historical_mid)is int and historical_mid>0,"ROOT_IDENTITY")
    def ids(rows,paths):
        need(type(rows)is tuple,"IDS")
        q={}
        for row in rows:
            need(type(row)is tuple and len(row)==2,"IDS")
            p,i=row;need(p not in q and type(i)is tuple and len(i)==2 and type(i[0])is int and i[0]==parent[0] and type(i[1])is int and i[1]>0,"ID")
            q[p]=i
        need(set(q)==set(paths) and len(set(q.values()))==len(q),"IDENTITY_SET")
        return q
    d=ids(dr,dirs);f=ids(fr,files)
    need(not set(d.values())&set(f.values()) and (parent[0],parent[1]) not in set(d.values())|set(f.values()),"ALIAS")
    need(type(sr)is tuple and len(set(sr))==len(sr) and set(sr)==(dirs if sealed else set()),"SEALED")
    return parent,name,local_mid,dr,fr,sr
class MountGuard:
    def mount_setup(self,guard,readonly):
        need(callable(guard) and type(readonly)is bool,"GUARD");self.guard=guard;self.readonly=readonly;self.mount_digest=None;self.vfs_flags=None
    def check_mount_fd(self,fd):
        self.guard()
        super().check_mount_fd(fd)
        v=vfs_policy(os.fstatvfs(fd),self.readonly,(os.ST_RDONLY,os.ST_NOSUID,os.ST_NODEV,os.ST_NOEXEC))
        if self.vfs_flags is None:self.vfs_flags=v
        else:need(v==self.vfs_flags,"VFS_DRIFT")
    def check_parent(self):
        held=super().check_parent();named=os.stat(ROOT,follow_symlinks=False)
        need(stat.S_ISDIR(named.st_mode) and (named.st_dev,named.st_ino,named.st_uid,named.st_gid,stat.S_IMODE(named.st_mode))==self.parent_id,"PARENT_PATH")
        return held
    def check_mount_table(self):
        self.guard();self.check_mount_fd(self.parent)
        held=os.fstat(self.parent);named=os.stat(ROOT,follow_symlinks=False)
        need(stat.S_ISDIR(named.st_mode) and (held.st_dev,held.st_ino,held.st_uid,held.st_gid,stat.S_IMODE(held.st_mode))==self.parent_id==(named.st_dev,named.st_ino,named.st_uid,named.st_gid,stat.S_IMODE(named.st_mode)),"PARENT_PATH")
        device=f"{os.major(held.st_dev)}:{os.minor(held.st_dev)}".encode()
        v=mount_row(self.proc_exact("/proc/self/mountinfo",65536),self.mount_id,device,self.readonly)
        if self.mount_digest is None:self.mount_digest=v
        else:need(v==self.mount_digest,"MOUNT_DRIFT")
        self.guard()
class NoexecWriter(MountGuard,w.LinuxDirfdAdapter):
    def __init__(self,parent_fd,parent_identity,name,mid,plan,guard):
        need(ACTUAL_ROLE_SEAL is not None,"ACTUAL_NOEXEC_ROLE_UNBOUND")
        self.dirs_expected,self.files_expected,_=plan_inventory(plan);self.mount_setup(guard,False)
        guard();super().__init__(parent_fd,parent_identity,name,UID,GID,mid)
    def create_dir(self,p):
        self.guard();need(p in self.dirs_expected and p,"DIR_SCOPE");super().create_dir(p);self.guard()
    def create_file(self,f):
        self.guard();need(type(f)is w.File and f.path in self.files_expected and (len(f.body),f.digest,f.mode)==self.files_expected[f.path] and f.mode==0o400,"FILE_SCOPE")
        super().create_file(f);self.guard()
    def seal_dir(self,p):
        self.guard();need(p in self.dirs_expected and set(self.fileids)==set(self.files_expected) and set(self.ids)==self.dirs_expected,"SEAL_SCOPE");super().seal_dir(p);self.guard()
class NoexecReader(MountGuard,w.LinuxReadbackAdapter):
    def __init__(self,parent_fd,snapshot,local_mid,plan,guard,*,sealed):
        need(ACTUAL_ROLE_SEAL is not None,"ACTUAL_NOEXEC_ROLE_UNBOUND")
        self.plan=plan;self.sealed_expected=sealed;self.mount_setup(guard,True)
        custody=local_custody(snapshot,plan,local_mid,sealed=sealed);guard()
        super().__init__(parent_fd,custody,UID,GID)
    def verify_exact(self):
        dirs,files,children=plan_inventory(self.plan);self.guard()
        try:
            self.begin()
            for p in sorted(dirs):self.guard();self.verify_dir(p,children[p])
            for p,(size,hs,mode) in sorted(files.items()):self.guard();self.readback_spec(p,size,hs,mode)
            for p in sorted(dirs):self.guard();self.verify_dir(p,children[p])
            self.guard();self.finish()
            return {"files":len(files),"directories":len(dirs),"bytes":self.plan["bytes"],"omitted":len(self.plan["omitted"]),"mount_id":self.mount_id,"mount_sha256":self.mount_digest,"actual_process_independence":False,"authority":False}
        finally:self.close()
def actual_dispatch(*a,**k):raise ValueError("ACTUAL_NOEXEC_ROLE_UNBOUND")
