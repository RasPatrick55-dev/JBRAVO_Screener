"""Fixed host native custody seam, actual privileged filesystem gate absent."""
import hashlib,os,stat
from mount_controller import paths
from handoff_contract import PAYLOAD,PAY_SHA,need
from native_mount_policy import parse
from native_child import proc,namespace,bounded,key,file_record,leaf_meta,root_record,leaf_mount,LEAF
ACTUAL_HOST_SEAL=None
DIR=os.O_RDONLY|getattr(os,"O_DIRECTORY",0)|getattr(os,"O_NOFOLLOW",0)|getattr(os,"O_CLOEXEC",0)
def preflight(scope,expected_namespace):
    need(ACTUAL_HOST_SEAL is not None and scope==ACTUAL_HOST_SEAL and type(expected_namespace)is tuple and len(expected_namespace)==2 and all(type(v)is int and v>0 for v in expected_namespace))
    need(os.getuid()==os.geteuid()==0 and os.getgid()==os.getegid()==0)
    table=proc("/proc/self/mountinfo",65536)
    need(namespace(table)==expected_namespace)
    # Recursive private propagation independently checked by trusted controller;
    # no active propagation relationship in this namespace is further required.
    for row in table.splitlines():
        f=row.split(b" ");pos=f.index(b"-");need(pos>=6 and pos==6)
    return table
def stat_root_owned(s):
    need(stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==0 and s.st_mode&0o022==0)
    return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,stat.S_IMODE(s.st_mode))
def create_empty_parent(scope,nonce,expected_namespace,guard):
    preflight(scope,expected_namespace);parent,mount=paths(nonce)
    base=os.open("/run",DIR)
    try:
        b=stat_root_owned(os.fstat(base));need(b==stat_root_owned(os.lstat("/run")))
        name=parent.rsplit("/",1)[1]
        guard("HOST_PARENT_MKDIR");os.mkdir(name,0o700,dir_fd=base);guard("HOST_PARENT_MKDIR_POST") # one exclusive parent
        p=os.open(name,DIR,dir_fd=base)
        try:
            q=stat_root_owned(os.fstat(p));need(q[4]==0o700 and q==stat_root_owned(os.stat(name,dir_fd=base,follow_symlinks=False)) and os.listdir(p)==[])
            guard("HOST_MOUNTPOINT_MKDIR");os.mkdir("handoff",0o700,dir_fd=p);guard("HOST_MOUNTPOINT_MKDIR_POST")
            u=os.open("handoff",DIR,dir_fd=p)
            try:
                t=stat_root_owned(os.fstat(u));need(t[4]==0o700 and t==stat_root_owned(os.stat("handoff",dir_fd=p,follow_symlinks=False)) and os.listdir(u)==[])
                need(os.listdir(p)==["handoff"] and b==stat_root_owned(os.fstat(base)))
                return {"run_identity":b,"parent_identity":q,"underlying_identity":t}
            finally:os.close(u)
        finally:os.close(p)
    finally:os.close(base)
def open_parent(nonce,expected):
    parent,mount=paths(nonce);base=os.open("/run",DIR)
    try:
        need(stat_root_owned(os.fstat(base))==expected["run_identity"]==stat_root_owned(os.lstat("/run")))
        name=parent.rsplit("/",1)[1];p=os.open(name,DIR,dir_fd=base)
        try:
            need(stat_root_owned(os.fstat(p))==expected["parent_identity"]==stat_root_owned(os.stat(name,dir_fd=base,follow_symlinks=False)) and os.listdir(p)==["handoff"])
            return p
        except BaseException:os.close(p);raise
    finally:os.close(base)
def mounted_snapshot(scope,nonce,expected,role,expected_namespace):
    need(role in ("HOST_EMPTY","HOST_AFTER_WRITE","HOST_AFTER_READER"))
    table=preflight(scope,expected_namespace);parent,mount=paths(nonce);p=open_parent(nonce,expected)
    try:
        root=os.open("handoff",DIR,dir_fd=p)
        try:
            s=os.fstat(root);r=root_record(s);n=namespace(table)
            mid=parse(table,proc("/proc/self/fdinfo/"+str(root),1024),mount.encode("ascii"),(os.major(s.st_dev),os.minor(s.st_dev)),False)
            v=os.fstatvfs(root);need(not v.f_flag&os.ST_RDONLY and 0<v.f_blocks*v.f_frsize<=4*1024*1024 and 0<v.f_files<=64)
            need(r==root_record(os.stat("handoff",dir_fd=p,follow_symlinks=False)))
            f=None
            if role=="HOST_EMPTY":need(os.listdir(root)==[])
            else:
                need(os.listdir(root)==[LEAF])
                named=os.stat(LEAF,dir_fd=root,follow_symlinks=False);leaf_meta(named)
                fd=os.open(LEAF,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=root)
                try:
                    leaf_mount(fd,mid);a=os.fstat(fd);leaf_meta(a);need(key(named)==key(a));data=bounded(fd,len(PAYLOAD));b=os.fstat(fd);leaf_mount(fd,mid)
                    need(key(a)==key(b)==key(os.stat(LEAF,dir_fd=root,follow_symlinks=False)))
                    f=file_record(b,data);need(f["device"]==r["device"] and f["inode"]!=r["inode"])
                finally:os.close(fd)
            last=preflight(scope,expected_namespace);need(namespace(last)==n and parse(last,proc("/proc/self/fdinfo/"+str(root),1024),mount.encode("ascii"),(os.major(s.st_dev),os.minor(s.st_dev)),False)==mid)
            need(root_record(os.fstat(root))==r==root_record(os.stat("handoff",dir_fd=p,follow_symlinks=False)))
            need(os.listdir(root)==([] if f is None else [LEAF]))
            return dict(scope_sha256=scope,status="FICTIONAL_NATIVE_ROLE_PASS",authority=False,view=dict(role=role,namespace=list(n),mount_id=mid,root=r,file=f,noexec=True,nosuid=True,nodev=True,private=True,readonly=False,exact_entries=True))
        finally:os.close(root)
    finally:os.close(p)
def underlying_after_umount(scope,nonce,expected,expected_namespace):
    preflight(scope,expected_namespace);p=open_parent(nonce,expected)
    try:
        u=os.open("handoff",DIR,dir_fd=p)
        try:
            need(stat_root_owned(os.fstat(u))==expected["underlying_identity"]==stat_root_owned(os.stat("handoff",dir_fd=p,follow_symlinks=False)) and os.listdir(u)==[])
            return True
        finally:os.close(u)
    finally:os.close(p)
if __name__=="__main__":raise SystemExit("HOLD_NATIVE_HOST_UNBOUND")
