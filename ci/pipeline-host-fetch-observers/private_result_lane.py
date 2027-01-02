"""Private noexec result lane, distinct from archive. Fixed role files only."""
import os,stat,hashlib,json,re,math,time
import held_archive_reader as ar
import owned_fetch_port as port
import admission_glue as a
ACTUAL_RESULT_SEAL="ffda96eccb3a44fa0d5f932d766a67f60c35a37c29351bd926075a36c299ed1a"
ROOT="/result"
CAP=48*1024*1024
ROOT_BYTES=640*1024*1024
ROOT_INODES=262144
UID=65532
FILES={"ACQUIRE":("acquire.intent","acquire.transport"),"OBSERVER_1":("observer-1.json",),"OBSERVER_2":("observer-2.json",)}
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)

class PhaseGuard:
    """Same monotonic origin/absolute deadline; injected clock only for pure tests."""
    def __init__(self,deadline_ns,clock=None):
        self.clock=time.monotonic_ns if clock is None else clock
        self.deadline=deadline_ns;self.last=self.clock()
        need(type(self.last)is int and type(deadline_ns)is int and 0<=self.last<deadline_ns,"PHASE_CLOCK")
    def __call__(self):
        now=self.clock();need(type(now)is int and self.last<=now<self.deadline,"PHASE_CLOCK")
        self.last=now;return now

def frame(value):
    body=a.canonical(value);need(0<len(body)<=CAP,"RESULT_CAP")
    return f"JBRAVO-PRIVATE-R001 {len(body)} {hashlib.sha256(body).hexdigest()}\n".encode("ascii"),body

def verify_frame(header,body):
    need(type(header)is bytes and len(header)<=128 and type(body)is bytes and 0<len(body)<=CAP,"RESULT_CAP")
    m=re.fullmatch(rb"JBRAVO-PRIVATE-R001 ([1-9][0-9]{0,8}) ([a-f0-9]{64})\n",header)
    need(m is not None and int(m[1])==len(body) and m[2].decode()==hashlib.sha256(body).hexdigest(),"RESULT_FRAME")
    return hashlib.sha256(body).hexdigest()

def strict_private_json(body):
    need(type(body)is bytes and 0<len(body)<=CAP,"RESULT_CAP")
    def pairs(seq):
        out={}
        for k,v in seq:need(k not in out,"RESULT_DUP");out[k]=v
        return out
    def integer(x):
        need(len(x)<=21,"RESULT_NUMBER");return int(x)
    def finite(x):
        need(len(x)<=100,"RESULT_NUMBER");v=float(x);need(math.isfinite(v),"RESULT_NUMBER");return v
    def reject(_):raise Hold("RESULT_NUMBER")
    try:o=json.loads(body.decode("utf-8","strict"),object_pairs_hook=pairs,parse_int=integer,parse_float=finite,parse_constant=reject)
    except Hold:raise
    except (ValueError,UnicodeError,RecursionError,OverflowError):raise Hold("RESULT_JSON") from None
    need(type(o)is dict,"RESULT_OBJECT")
    stack=[(o,0)];count=0
    while stack:
        x,depth=stack.pop();count+=1;need(count<=2000000 and depth<=32,"RESULT_COMPLEXITY")
        if type(x)is dict:stack.extend((k,depth+1) for k in x);stack.extend((v,depth+1) for v in x.values())
        elif type(x)is list:stack.extend((v,depth+1) for v in x)
        elif type(x)is str:need(not any(0xd800<=ord(c)<=0xdfff for c in x),"RESULT_SURROGATE")
    need(a.canonical(o)==body,"RESULT_CANONICAL")
    return o

# Same strict parser as accepted archive RW mount, only fixed destination
# changed; must not share backing device with /archive.
def result_mount_row(raw,mid,device,destination=b"/result"):
    need(type(destination)is bytes and (destination==b"/result" or re.fullmatch(rb"/run/jbravo-native-[a-f0-9]{64}/tree",destination)),"MOUNT_DESTINATION")
    need(type(raw)is bytes and 0<len(raw)<=65536 and raw.endswith(b"\n") and type(mid)is int and mid>0 and type(device)is bytes and re.fullmatch(rb"[0-9]+:[0-9]+",device),"MOUNTINFO")
    matches=[];seen=set();proc=0
    for line in raw.splitlines():
        fields=line.split(b" ");need(b"" not in fields and fields.count(b"-")==1,"MOUNTINFO")
        sep=fields.index(b"-")
        need(sep>=6 and len(fields)==sep+4 and re.fullmatch(rb"[1-9][0-9]*",fields[0]) and fields[0] not in seen,"MOUNTINFO")
        seen.add(fields[0]);need(re.fullmatch(rb"(?:0|[1-9][0-9]*):(?:0|[1-9][0-9]*)",fields[2]),"MOUNT_DEVICE")
        dst=fields[4]
        if dst==b"/proc":proc+=1;need(fields[3]==b"/" and fields[sep+1]==b"proc","PROC_SHAPE")
        if dst.startswith(destination+b"/"):raise Hold("MOUNT_NESTED")
        if fields[2]==device and dst!=destination:raise Hold("MOUNT_DEVICE_ALIAS")
        if fields[0]!=str(mid).encode("ascii") and dst!=destination:continue
        need(fields[0]==str(mid).encode("ascii") and dst==destination and sep==6 and fields[2]==device and fields[3]==b"/" and fields[7:9]==[b"tmpfs",b"tmpfs"],"MOUNT_SHAPE")
        opts=fields[5].split(b",");sup=fields[9].split(b",")
        for tokens in (opts,sup):
            need(len(tokens)==len(set(tokens))==len({v.split(b"=",1)[0] for v in tokens}) and all(re.fullmatch(rb"[a-z][a-z0-9_-]*(?:=[a-zA-Z0-9._:-]+)?",v) for v in tokens),"MOUNT_OPTIONS")
            need(not any(x in tokens and y in tokens for x,y in ((b"rw",b"ro"),(b"exec",b"noexec"),(b"dev",b"nodev"),(b"suid",b"nosuid"))),"MOUNT_OPPOSITE")
        need({b"rw",b"nosuid",b"nodev",b"noexec"}<=set(opts) and b"rw" in sup and b"ro" not in sup,"MOUNT_POLICY")
        matches.append(line)
    need(len(matches)==1 and proc==1,"MOUNT_COUNT")
    return hashlib.sha256(matches[0]).hexdigest()

def read_raw_pin(dirfd,name,key,size,sha,mid,flags,guard):
    need(type(name)is str and name in sum(FILES.values(),()) and type(size)is int and 0<size<=CAP+128 and type(sha)is str and re.fullmatch("[0-9a-f]{64}",sha),"RESULT_READ_PIN")
    guard();before=os.stat(name,dir_fd=dirfd,follow_symlinks=False);need(ar.file_shape(before,key,size),"RESULT_READ_NAME");guard()
    fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=dirfd)
    try:
        s=os.fstat(fd);need(ar.same_stat(before)==ar.same_stat(s) and ar.mount_id(fd)==mid and os.fstatvfs(fd).f_flag==flags,"RESULT_READ_FD")
        out=bytearray();left=size
        while left:
            guard();b=os.read(fd,min(65536,left));guard();need(type(b)is bytes and 0<len(b)<=left,"RESULT_SHORT");out.extend(b);left-=len(b)
        guard();need(os.read(fd,1)==b"" and ar.same_stat(os.fstat(fd))==ar.same_stat(s) and ar.same_stat(os.stat(name,dir_fd=dirfd,follow_symlinks=False))==ar.same_stat(s) and ar.mount_id(fd)==mid and os.fstatvfs(fd).f_flag==flags,"RESULT_READ_DRIFT")
        raw=bytes(out);need(hashlib.sha256(raw).hexdigest()==sha,"RESULT_READ_HASH");guard()
    finally:os.close(fd)
    guard();return raw

def split_frame(raw):
    need(type(raw)is bytes and 0<len(raw)<=CAP+128,"RESULT_CAP")
    index=raw.find(b"\n");need(0<index<128,"RESULT_FRAME")
    header=raw[:index+1];body=raw[index+1:];verify_frame(header,body);return body

class ResultLane:
    """Actual controller must verify all prior file identities/hashes before and
    after each role. No overwrite, no cleanup, no arbitrary filename."""
    def __init__(self,role,root_key,archive_key,prior,phase_end_ns,nonce=None):
        need(ACTUAL_RESULT_SEAL is not None,"ACTUAL_RESULT_UNBOUND")
        need(role in FILES and type(root_key)is tuple and type(archive_key)is tuple and len(root_key)==len(archive_key)==2 and all(type(x)is int and x>0 for x in root_key+archive_key) and root_key[0]!=archive_key[0],"RESULT_ROOT")
        need(os.getuid()==os.geteuid()==os.getgid()==os.getegid()==UID,"RESULT_UID")
        sequence={"ACQUIRE":(),"OBSERVER_1":FILES["ACQUIRE"],"OBSERVER_2":FILES["ACQUIRE"]+FILES["OBSERVER_1"]}[role]
        need(type(prior)is dict and set(prior)==set(sequence),"PRIOR_FILES")
        if role=="ACQUIRE":
            need(type(nonce)is str and re.fullmatch("[a-f0-9]{64}",nonce),"HOST_NONCE")
            self.root="/run/jbravo-native-"+nonce+"/tree"
        else:
            need(nonce is None,"OBSERVER_NONCE");self.root=ROOT
        self.guard=PhaseGuard(phase_end_ns);self.guard()
        self.role=role;self.root_key=root_key;self.prior=prior;self.created={};self.fd=os.open(self.root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
        self.mid=ar.mount_id(self.fd);self.md=None;self.flags=None
        try:self.check_root();self.check_prior()
        except BaseException:os.close(self.fd);raise
    def check_root(self):
        self.guard();s=os.fstat(self.fd);need(ar.root_shape(s,self.root_key) and ar.same_stat(s)==ar.same_stat(os.stat(self.root,follow_symlinks=False)) and ar.mount_id(self.fd)==self.mid,"RESULT_ROOT")
        dev=f"{os.major(s.st_dev)}:{os.minor(s.st_dev)}".encode("ascii")
        md=result_mount_row(ar.read_proc("/proc/self/mountinfo",65536),self.mid,dev,self.root.encode("ascii"))
        v=os.fstatvfs(self.fd);mask=os.ST_NOSUID|os.ST_NODEV|os.ST_NOEXEC
        need(v.f_flag&mask==mask and not v.f_flag&os.ST_RDONLY and v.f_frsize>0 and v.f_frsize*v.f_blocks==ROOT_BYTES and v.f_files==ROOT_INODES,"RESULT_QUOTA")
        if self.md is None:self.md=md;self.flags=v.f_flag
        else:need(self.md==md and self.flags==v.f_flag,"RESULT_DRIFT")
        names=os.listdir(self.fd);need(len(names)==len(self.prior)+len(self.created) and set(names)==set(self.prior)|set(self.created),"RESULT_INVENTORY");self.guard()
    def check_prior(self):
        for name,pin in self.prior.items():
            need(type(pin)is dict and set(pin)=={"device","inode","size","sha256"},"PRIOR_PIN")
            key=(pin["device"],pin["inode"]);need(key[0]==self.root_key[0],"PRIOR_DEVICE")
            raw=read_raw_pin(self.fd,name,key,pin["size"],pin["sha256"],self.mid,self.flags,self.guard);del raw
    def open_new(self,name):
        self.check_root();need(name in FILES[self.role] and name not in self.prior and name not in self.created,"RESULT_NAME")
        self.guard();fd=os.open(name,os.O_RDWR|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=self.fd)
        try:
            s=os.fstat(fd);key=(s.st_dev,s.st_ino);self.created[name]=key
            need(ar.file_shape(s,key,0) and key[0]==self.root_key[0] and ar.mount_id(fd)==self.mid and ar.same_stat(s)==ar.same_stat(os.stat(name,dir_fd=self.fd,follow_symlinks=False)) and os.fstatvfs(fd).f_flag==self.flags,"RESULT_CREATE")
            self.guard();return fd,key
        except BaseException:
            os.close(fd);raise
    def emit(self,name,value):
        need(name!="acquire.intent","RESULT_FRAME_NAME")
        self.guard();header,body=frame(value);self.guard();fd,key=self.open_new(name)
        try:
            self.guard();port.write_all(fd,header,self.guard);port.write_all(fd,body,self.guard);self.guard();os.fsync(fd);self.guard()
            s=os.fstat(fd);need(ar.file_shape(s,key,len(header)+len(body)) and ar.same_stat(s)==ar.same_stat(os.stat(name,dir_fd=self.fd,follow_symlinks=False)) and ar.mount_id(fd)==self.mid,"RESULT_FILE")
            # Full independent host re-read after child closure is mandatory.
            body_sha=verify_frame(header,body);whole=hashlib.sha256(header+body).hexdigest();self.guard()
            out={"name":name,"body_bytes":len(body),"body_sha256":body_sha,
                    "size":len(header)+len(body),"sha256":whole,
                    "device":key[0],"inode":key[1],"authority":False}
        finally:os.close(fd)
        self.guard();return out
    def close(self):
        self.guard();self.check_root();self.check_prior();self.guard();os.fsync(self.fd);self.guard()
        fd=self.fd;self.fd=None;os.close(fd);self.guard()

def actual_dispatch(*args,**kwargs):raise Hold("ACTUAL_RESULT_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
