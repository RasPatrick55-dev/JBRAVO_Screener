"""Fixed prospective Linux archive read-only role. Actual activation forbidden."""
import os,stat,re,hashlib,base64
ACTUAL_READER_SEAL="2555fb22e4d9b591616418aeab70a30b2e5dcb0e3074e4ef08052470af872997"
ROOT="/archive"
BYTES=335544320
INODES=4096
COUNT=223
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def mount_row(raw,mid,device):
    """Mountinfo IDs local to role; no same-device or nested alias."""
    need(type(raw)is bytes and 0<len(raw)<=65536 and raw.endswith(b"\n") and type(mid)is int and mid>0 and type(device)is bytes and re.fullmatch(rb"[0-9]+:[0-9]+",device),"MOUNTINFO")
    matches=[];seen=set();proc=0
    for line in raw.splitlines():
        fields=line.split(b" ")
        need(b"" not in fields and fields.count(b"-")==1,"MOUNTINFO")
        sep=fields.index(b"-")
        need(sep>=6 and len(fields)==sep+4 and re.fullmatch(rb"[1-9][0-9]*",fields[0]) and fields[0] not in seen,"MOUNTINFO")
        seen.add(fields[0])
        need(re.fullmatch(rb"(?:0|[1-9][0-9]*):(?:0|[1-9][0-9]*)",fields[2]),"MOUNT_DEVICE")
        dst=fields[4]
        if dst==b"/proc":
            proc+=1;need(fields[3]==b"/" and fields[sep+1]==b"proc","PROC_SHAPE")
        if dst.startswith(b"/archive/"):raise Hold("MOUNT_NESTED")
        if fields[2]==device and dst!=b"/archive":raise Hold("MOUNT_DEVICE_ALIAS")
        if fields[0]!=str(mid).encode("ascii") and dst!=b"/archive":continue
        need(fields[0]==str(mid).encode("ascii") and dst==b"/archive","MOUNT_ALIAS")
        need(sep==6 and fields[2]==device and fields[3]==b"/" and fields[7:9]==[b"tmpfs",b"tmpfs"],"MOUNT_SHAPE")
        opts=fields[5].split(b",");sup=fields[9].split(b",")
        for tokens in (opts,sup):
            need(len(tokens)==len(set(tokens))==len({v.split(b"=",1)[0] for v in tokens}) and all(re.fullmatch(rb"[a-z][a-z0-9_-]*(?:=[a-zA-Z0-9._:-]+)?",v) for v in tokens),"MOUNT_OPTIONS")
            need(not any(x in tokens and y in tokens for x,y in ((b"rw",b"ro"),(b"exec",b"noexec"),(b"dev",b"nodev"),(b"suid",b"nosuid"))),"MOUNT_OPPOSITE")
        options=set(opts)
        need({b"ro",b"nosuid",b"nodev",b"noexec"}<=options and not ({b"rw",b"exec",b"dev",b"suid"}&options),"MOUNT_POLICY")
        need(b"rw" in sup and b"ro" not in sup,"SUPERBLOCK_POLICY")
        matches.append(line)
    need(len(matches)==1 and proc==1,"MOUNT_COUNT")
    return hashlib.sha256(matches[0]).hexdigest()

def vfs_policy(v,mask):
    need(type(mask)is int and mask>0 and type(v.f_flag)is int and (v.f_flag&mask)==mask,"VFS_FLAGS")
    need(type(v.f_frsize)is int and v.f_frsize>0 and v.f_frsize*v.f_blocks==BYTES and v.f_files==INODES,"VFS_QUOTA")
    return v.f_flag

def file_shape(s,key,size):
    return (stat.S_ISREG(s.st_mode) and (s.st_dev,s.st_ino)==key and s.st_size==size and
            s.st_uid==s.st_gid==65532 and stat.S_IMODE(s.st_mode)==0o600 and s.st_nlink==1)
def same_stat(s):return (s.st_dev,s.st_ino,s.st_mode,s.st_nlink,s.st_uid,s.st_gid,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def root_shape(s,key):
    return stat.S_ISDIR(s.st_mode) and (s.st_dev,s.st_ino)==key and s.st_uid==s.st_gid==65532 and stat.S_IMODE(s.st_mode)==0o700

def read_proc(path,cap):
    # Kernel procfs provenance must be independently verified at role startup.
    with open(path,"rb") as f:
        b=f.read(cap+1);need(len(b)<=cap,"PROC_CAP");return b
def mount_id(fd):
    raw=read_proc(f"/proc/self/fdinfo/{fd}",4096)
    values=re.findall(rb"(?m)^mnt_id:[ \t]*([1-9][0-9]*)$",raw)
    need(len(values)==1,"MOUNT_ID");return int(values[0])

class HeldArchiveReader:
    """No writer/mount operations. Future exact protected role only."""
    def __init__(self,root_key,file_keys,transport):
        need(ACTUAL_READER_SEAL is not None,"ACTUAL_READER_UNBOUND")
        need(os.name=="posix" and os.getuid()==os.geteuid()==os.getgid()==os.getegid()==65532,"READER_ID")
        need(type(root_key)is tuple and len(root_key)==2 and all(type(x)is int and x>0 for x in root_key) and type(file_keys)is tuple and len(file_keys)==COUNT and len(set(file_keys))==COUNT,"CUSTODY_INPUT")
        need(all(type(k)is tuple and len(k)==2 and all(type(v)is int and v>0 for v in k) and k[0]==root_key[0] for k in file_keys),"FILE_KEYS")
        need(type(transport)is dict and transport["fixture_only"] is False and transport["authority"] is False and type(transport["rows"])is tuple and len(transport["rows"])==COUNT,"TRANSPORT")
        self.root_key=root_key;self.keys=file_keys;self.rows=transport["rows"];self.fd=None
        try:
            self.fd=os.open(ROOT,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
            self.mid=mount_id(self.fd);self.mount_digest=None;self.vfs_flags=None;self.check_root()
        except BaseException:
            self.close();raise
    def check_root(self):
        need(self.fd is not None,"CLOSED")
        named=os.stat(ROOT,follow_symlinks=False);held=os.fstat(self.fd)
        need(root_shape(named,self.root_key) and root_shape(held,self.root_key) and same_stat(named)==same_stat(held),"ROOT_ID")
        need(mount_id(self.fd)==self.mid,"ROOT_MOUNT")
        device=f"{os.major(held.st_dev)}:{os.minor(held.st_dev)}".encode("ascii")
        md=mount_row(read_proc("/proc/self/mountinfo",65536),self.mid,device)
        if self.mount_digest is None:self.mount_digest=md
        else:need(self.mount_digest==md,"MOUNT_DRIFT")
        flags=self.check_vfs(self.fd)
        if self.vfs_flags is None:self.vfs_flags=flags
        else:need(self.vfs_flags==flags,"VFS_DRIFT")
        names=os.listdir(self.fd)
        need(len(names)==COUNT and set(names)=={f"archive-{i:03d}.tgz" for i in range(COUNT)},"INVENTORY")
    def check_vfs(self,fd):
        mask=os.ST_RDONLY|os.ST_NOSUID|os.ST_NODEV|os.ST_NOEXEC
        flags=vfs_policy(os.fstatvfs(fd),mask)
        need(self.vfs_flags is None or self.vfs_flags==flags,"VFS_DRIFT");return flags
    def __call__(self,ordinal):
        need(type(ordinal)is int and 0<=ordinal<COUNT,"ORDINAL")
        self.check_root();row=self.rows[ordinal];key=self.keys[ordinal]
        need(row[0]==ordinal and type(row[5])is int and 18<=row[5]<=16*1024*1024,"ROW")
        name=f"archive-{ordinal:03d}.tgz";s1=os.stat(name,dir_fd=self.fd,follow_symlinks=False)
        need(file_shape(s1,key,row[5]),"NAMED_FILE")
        fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=self.fd)
        try:
            s2=os.fstat(fd)
            need(file_shape(s2,key,row[5]) and same_stat(s1)==same_stat(s2) and mount_id(fd)==self.mid,"HELD_FILE");self.check_vfs(fd)
            body=bytearray();left=row[5]
            while left:
                b=os.read(fd,min(left,65536));need(type(b)is bytes and 0<len(b)<=left,"FILE_SHORT");body.extend(b);left-=len(b)
            need(os.read(fd,1)==b"","FILE_TRAILING")
            need(same_stat(os.fstat(fd))==same_stat(s2) and same_stat(os.stat(name,dir_fd=self.fd,follow_symlinks=False))==same_stat(s2) and mount_id(fd)==self.mid,"FILE_DRIFT");self.check_vfs(fd)
            raw=bytes(body)
            need(hashlib.sha256(raw).hexdigest()==row[6] and "sha512-"+base64.b64encode(hashlib.sha512(raw).digest()).decode("ascii")==row[4],"BODY_PIN")
        finally:os.close(fd)
        self.check_root();return raw
    def close(self):
        if self.fd is not None:
            fd=self.fd;self.fd=None;os.close(fd)

def actual_reader(*args,**kw):raise Hold("ACTUAL_READER_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
