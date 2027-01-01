"""Prospective trusted CP312 direct-worker port. No live admission in this version."""
import os,stat,signal,time,select,hashlib,base64,errno,re,threading
import archive_fetcher as f
import held_archive_reader as custody
import package_admission as pkg
ACTUAL_PORT_SEAL="e4caac8d73c13ec838b50c1428d9a103cb2c718e70953fc9a14e7b702b190be4"
ACTUAL_TERMINATION_SEAL=None
ROOT="/archive"
PIPE_CAP=8192
JOURNAL_CAP=65536
COUNT=223
UID=65532
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def rw_mount_row(raw,mid,device,destination=b"/archive"):
    need(type(destination)is bytes and (destination==b"/archive" or re.fullmatch(rb"/run/jbravo-native-[a-f0-9]{64}/archive",destination)),"MOUNT_DESTINATION")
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
        if dst.startswith(destination+b"/"):raise Hold("MOUNT_NESTED")
        if fields[2]==device and dst!=destination:raise Hold("MOUNT_DEVICE_ALIAS")
        if fields[0]!=str(mid).encode("ascii") and dst!=destination:continue
        need(fields[0]==str(mid).encode("ascii") and dst==destination,"MOUNT_ALIAS")
        need(sep==6 and fields[2]==device and fields[3]==b"/" and fields[7:9]==[b"tmpfs",b"tmpfs"],"MOUNT_SHAPE")
        opts=fields[5].split(b",");sup=fields[9].split(b",")
        for tokens in (opts,sup):
            need(len(tokens)==len(set(tokens))==len({v.split(b"=",1)[0] for v in tokens}) and all(re.fullmatch(rb"[a-z][a-z0-9_-]*(?:=[a-zA-Z0-9._:-]+)?",v) for v in tokens),"MOUNT_OPTIONS")
            need(not any(x in tokens and y in tokens for x,y in ((b"rw",b"ro"),(b"exec",b"noexec"),(b"dev",b"nodev"),(b"suid",b"nosuid"))),"MOUNT_OPPOSITE")
        options=set(opts)
        need({b"rw",b"nosuid",b"nodev",b"noexec"}<=options and not ({b"ro",b"exec",b"dev",b"suid"}&options),"MOUNT_POLICY")
        need(b"rw" in sup and b"ro" not in sup,"SUPERBLOCK_POLICY")
        matches.append(line)
    need(len(matches)==1 and proc==1,"MOUNT_COUNT")
    return hashlib.sha256(matches[0]).hexdigest()

def write_all(fd,body,guard=None):
    need(type(body)is bytes,"WRITE_BYTES")
    view=memoryview(body);offset=0
    while offset<len(view):
        if guard is not None:guard()
        n=os.write(fd,view[offset:offset+65536]);need(type(n)is int and 0<n<=min(65536,len(view)-offset),"WRITE_SHORT");offset+=n
        if guard is not None:guard()
def exact_readback(fd,size,guard):
    need(type(size)is int and 0<size<=f.PER_CAP,"READBACK_CAP")
    guard();os.lseek(fd,0,os.SEEK_SET);a=hashlib.sha256();b=hashlib.sha512();remaining=size
    while remaining:
        guard();raw=os.read(fd,min(65536,remaining));guard();need(type(raw)is bytes and 0<len(raw)<=remaining,"READBACK_SHORT")
        a.update(raw);b.update(raw);remaining-=len(raw)
    guard();need(os.read(fd,1)==b"","READBACK_TRAILING");guard()
    return a.hexdigest(),"sha512-"+base64.b64encode(b.digest()).decode("ascii")
def clean_worker_fds(keep):
    # Only kernel procfs, independently qualified before actual launch.
    names=os.listdir("/proc/self/fd")
    need(len(names)<=1024 and all(n.isascii() and n.isdecimal() for n in names),"FD_INVENTORY")
    for n in names:
        fd=int(n)
        if fd not in keep:
            try:os.close(fd)
            except OSError as e:need(e.errno==errno.EBADF,"FD_CLOSE")
def proto_from_wire(body):
    need(type(body)is bytes and 1<=len(body)<=PIPE_CAP and body.endswith(b"\n") and body.count(b"\n")==1,"PIPE_FRAMING")
    out=pkg.strict_json(body[:-1],PIPE_CAP)
    need(f.canonical(out)+b"\n"==body,"PIPE_CANONICAL")
    return out
def worker_to_pipe(scope,ordinal,ca,ca_sha,fd,key,reserved,deadline_ns,outfd,watchdog_group):
    """Fixed worker; no imports/package code beyond already reviewed source."""
    try:
        need(ACTUAL_PORT_SEAL is not None and f.ACTUAL_SEAL is not None,"ACTUAL_WORKER_UNBOUND")
        need(type(watchdog_group)is int and watchdog_group>0 and os.getpgrp()==watchdog_group,"WORKER_GROUP")
        clean_worker_fds({fd,outfd})
        result=f.future_fetch_to_fd(scope,f.EXACT_SCOPE_SHA,ordinal,ca,ca_sha,fd,key,reserved,deadline_ns/10**9)
        body=f.canonical(result)+b"\n";need(len(body)<=PIPE_CAP,"PIPE_CAP")
        write_all(outfd,body)
        os.close(fd);os.close(outfd);os._exit(0)
    except BaseException:
        # No exception string, no secret/error body or raw archive to stdout.
        os._exit(2)

def termination_shape(consent,claim_sha,deadline_ns,now_ns):
    need(type(consent)is dict and set(consent)=={"schema","claim_sha256","owner_receipt_sha256","source_sha256","deadline_ns","known_owned_pidfd_only","no_retry","no_cleanup","authority"},"TERMINATION_CONSENT")
    need(consent["schema"]=="OWNED_DIRECT_WORKER_CONTAINMENT_R001" and consent["claim_sha256"]==claim_sha and all(pkg.h(consent[k]) for k in ("claim_sha256","owner_receipt_sha256","source_sha256")) and type(consent["deadline_ns"])is int and consent["deadline_ns"]==deadline_ns and type(now_ns)is int and 0<deadline_ns-now_ns<=60*10**9 and consent["known_owned_pidfd_only"] is True and consent["no_retry"] is True and consent["no_cleanup"] is True and consent["authority"] is False,"TERMINATION_CONSENT")
    return pkg.sha(f.canonical(consent))

class OwnedPort:
    """Parent role is single-threaded, no arbitrary command, no child package
    execution. Outer owner/controller watchdog and OCI are separate gates."""
    def __init__(self,scope,ca_pem,ca_sha,root_key,journal_fd,journal_key,run_sha,claim_sha,phase_end_ns,nonce,watchdog_group):
        need(ACTUAL_PORT_SEAL is not None and f.ACTUAL_SEAL is not None,"ACTUAL_PORT_UNBOUND")
        need(os.name=="posix" and os.getuid()==os.geteuid()==os.getgid()==os.getegid()==UID and threading.active_count()==1,"ROLE_ID")
        need(type(root_key)is tuple and len(root_key)==2 and all(type(x)is int and x>0 for x in root_key),"ROOT_KEY")
        need(type(nonce)is str and re.fullmatch("[a-f0-9]{64}",nonce),"HOST_NONCE")
        need(type(watchdog_group)is int and watchdog_group>0 and os.getpgrp()==watchdog_group,"HOST_GROUP");self.watchdog_group=watchdog_group
        self.root="/run/jbravo-native-"+nonce+"/archive"
        self.scope=scope;self.targets=f.scope_check(scope,f.EXACT_SCOPE_SHA)
        need(type(ca_pem)is bytes and 0<len(ca_pem)<=1024*1024 and pkg.sha(ca_pem)==ca_sha,"CA_PIN")
        need(all(pkg.h(x) for x in (ca_sha,run_sha,claim_sha)) and type(phase_end_ns)is int and time.monotonic_ns()<phase_end_ns,"PORT_PIN")
        need(type(journal_fd)is int and journal_fd>=3 and type(journal_key)is tuple and len(journal_key)==2,"JOURNAL")
        js=os.fstat(journal_fd);need(custody.file_shape(js,journal_key,0),"JOURNAL_ID")
        need(os.lseek(journal_fd,0,os.SEEK_END)==0,"JOURNAL_EMPTY")
        self.ca=ca_pem;self.ca_sha=ca_sha;self.root_key=root_key;self.journal=journal_fd;self.journal_key=journal_key
        self.run_sha=run_sha;self.claim_sha=claim_sha;self.phase_end=phase_end_ns
        self.fd=os.open(self.root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
        self.mid=custody.mount_id(self.fd);self.mount_digest=None;self.vfs_flags=None;self.active={};self.intents={};self.created={};self.finished={};self.journal_bytes=0;self.journal_hash=hashlib.sha256();self.last=self.now_ns()
        try:self.check_root()
        except BaseException:os.close(self.fd);raise
    def now_ns(self):return time.monotonic_ns()
    def guard(self,end):
        need(os.getpgrp()==self.watchdog_group,"HOST_GROUP")
        now=self.now_ns();need(self.last<=now<min(end,self.phase_end),"CLOCK_OR_DEADLINE");self.last=now
        return now
    def check_root(self):
        held=os.fstat(self.fd);named=os.stat(self.root,follow_symlinks=False)
        need(custody.root_shape(held,self.root_key) and custody.same_stat(named)==custody.same_stat(held) and custody.mount_id(self.fd)==self.mid,"ARCHIVE_ROOT")
        dev=f"{os.major(held.st_dev)}:{os.minor(held.st_dev)}".encode("ascii")
        md=rw_mount_row(custody.read_proc("/proc/self/mountinfo",65536),self.mid,dev,self.root.encode("ascii"))
        if self.mount_digest is None:self.mount_digest=md
        else:need(self.mount_digest==md,"MOUNT_DRIFT")
        v=os.fstatvfs(self.fd);mask=os.ST_NOSUID|os.ST_NODEV|os.ST_NOEXEC
        need(v.f_flag&mask==mask and not v.f_flag&os.ST_RDONLY and v.f_frsize>0 and v.f_frsize*v.f_blocks==custody.BYTES and v.f_files==custody.INODES,"ARCHIVE_QUOTA")
        if self.vfs_flags is None:self.vfs_flags=v.f_flag
        else:need(self.vfs_flags==v.f_flag,"VFS_DRIFT")
        names=os.listdir(self.fd);need(len(names)==len(self.created) and set(names)=={f"archive-{i:03d}.tgz" for i in self.created},"ARCHIVE_INVENTORY")
    def record_intent(self,ordinal,reserved,end):
        self.guard(end);need(type(ordinal)is int and ordinal==len(self.intents) and 0<=ordinal<COUNT and type(reserved)is int and 0<reserved<=f.PER_CAP,"INTENT")
        body=f.canonical({"ordinal":ordinal,"reserved":reserved,"deadline_ns":end,"claim_sha256":self.claim_sha})+b"\n"
        need(self.journal_bytes+len(body)<=JOURNAL_CAP and custody.file_shape(os.fstat(self.journal),self.journal_key,self.journal_bytes),"INTENT_JOURNAL")
        # Intent stays consumed even if write/fsync/launch is ambiguous.
        self.intents[ordinal]=(reserved,end);write_all(self.journal,body,lambda:self.guard(end));self.guard(end);os.fsync(self.journal);self.guard(end);self.journal_bytes+=len(body);self.journal_hash.update(body)
        need(custody.file_shape(os.fstat(self.journal),self.journal_key,self.journal_bytes),"INTENT_READBACK")
        return True
    def spawn(self,target,reserved,end):
        now=self.guard(end)
        ordinal=target["ordinal"];need(target==self.targets[ordinal] and self.intents.get(ordinal)==(reserved,end) and ordinal not in self.created and len(self.active)<4,"SPAWN_SCOPE")
        need(end-now>=10**9 and (not self.active or now<min(x["end"] for x in self.active.values())),"SPAWN_WINDOW")
        self.check_root()
        name=f"archive-{ordinal:03d}.tgz"
        now=self.guard(end);need(end-now>=10**9 and (not self.active or now<min(x["end"] for x in self.active.values())),"PRE_CREATE_WINDOW")
        fd=os.open(name,os.O_RDWR|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o600,dir_fd=self.fd)
        # No cleanup if a file was created but launch is not observed.
        rf=wf=None
        try:
            s=os.fstat(fd);key=(s.st_dev,s.st_ino)
            self.created[ordinal]=key
            need(custody.file_shape(s,key,0) and key[0]==self.root_key[0] and key not in [v for k,v in self.created.items() if k!=ordinal] and custody.mount_id(fd)==self.mid,"CREATE_FILE")
            need(custody.same_stat(os.stat(name,dir_fd=self.fd,follow_symlinks=False))==custody.same_stat(s) and os.fstatvfs(fd).f_flag==self.vfs_flags,"CREATE_NAME")
            rf,wf=os.pipe2(os.O_CLOEXEC|os.O_NONBLOCK)
            os.set_blocking(wf,True)
            now=self.guard(end);need(end-now>=10**9 and (not self.active or now<min(x["end"] for x in self.active.values())),"PRE_FORK_WINDOW")
            pid=os.fork()
        except BaseException:
            for known in (fd,rf,wf):
                if type(known)is int:os.close(known)
            raise
        if pid==0:worker_to_pipe(self.scope,ordinal,self.ca,self.ca_sha,fd,key,reserved,end,wf,self.watchdog_group)
        need(type(pid)is int and pid>0,"FORK_PID")
        handle=ordinal+1
        self.active[handle]={"pid":pid,"pidfd":None,"fd":fd,"rf":rf,"wf":wf,"key":key,"ordinal":ordinal,"reserved":reserved,"end":end,"body":bytearray(),"eof":False,"status":None}
        os.close(wf);self.active[handle]["wf"]=None
        need(os.getpgid(pid)==self.watchdog_group,"WORKER_GROUP");self.active[handle]["pidfd"]=os.pidfd_open(pid,0)
        self.guard(end)
        return handle
    def _poll(self,x):
        if not x["eof"]:
            try:raw=os.read(x["rf"],PIPE_CAP+1-len(x["body"]))
            except BlockingIOError:raw=None
            if raw==b"":x["eof"]=True
            elif raw is not None:x["body"].extend(raw);need(len(x["body"])<=PIPE_CAP,"PIPE_CAP")
        if x["status"] is None:
            pid,status=os.waitpid(x["pid"],os.WNOHANG)
            need(pid in (0,x["pid"]),"WAIT_ID")
            if pid:x["status"]=status
    def wait_any(self,handles,end):
        need(type(handles)is tuple and set(handles)==set(self.active),"WAIT_SCOPE")
        while True:
            now=self.guard(end)
            for handle in handles:
                x=self.active[handle];self._poll(x)
                if x["status"] is not None and x["eof"]:return handle
            fds=[x["rf"] for x in self.active.values() if not x["eof"]]
            pids=[x["pidfd"] for x in self.active.values() if x["status"] is None]
            need(all(type(fd)is int and fd>=0 for fd in fds+pids),"WAIT_FD")
            select.select(fds+pids,[],[],min(0.05,(end-now)/10**9))
    def finish(self,handle,ordinal):
        x=self.active[handle];self.guard(x["end"]);need(x["ordinal"]==ordinal and x["eof"] is True and x["status"] is not None and os.WIFEXITED(x["status"]) and os.WEXITSTATUS(x["status"])==0,"WORKER_TERMINAL")
        proto=proto_from_wire(bytes(x["body"]));size=proto.get("bytes");s=os.fstat(x["fd"])
        name=f"archive-{ordinal:03d}.tgz"
        need(custody.file_shape(s,x["key"],size) and custody.same_stat(os.stat(name,dir_fd=self.fd,follow_symlinks=False))==custody.same_stat(s) and custody.mount_id(x["fd"])==self.mid,"ARCHIVE_PIN")
        sha,sri=exact_readback(x["fd"],size,lambda:self.guard(x["end"]));self.guard(x["end"]);need(os.fstatvfs(x["fd"]).f_flag==self.vfs_flags,"FILE_VFS")
        need(custody.same_stat(os.fstat(x["fd"]))==custody.same_stat(s) and custody.same_stat(os.stat(name,dir_fd=self.fd,follow_symlinks=False))==custody.same_stat(s),"ARCHIVE_DRIFT")
        row=f.receipt(self.targets[ordinal],proto,size,sha,sri,self.run_sha,self.claim_sha,{"exit":0,"reaped":True,"within_deadline":True,"same_file_id":True,"no_other_children":True})
        # no_other_children is prospective trusted fixed worker-code contract;
        # not historical whole-container scope or adversarial runtime proof.
        self.finished[ordinal]={"ordinal":ordinal,"device":x["key"][0],"inode":x["key"][1],"size":size,"sha256":sha,"integrity":sri,"local_mount_id":self.mid,"uid":UID,"gid":UID,"mode":0o600,"nlink":1}
        for fd in (x["fd"],x["rf"],x["pidfd"]):os.close(fd)
        del self.active[handle];self.check_root();return row
    def reconcile_owned(self,deadline_ns,consent):
        """Only known owned pidfds; no deletion, no spawn, no retry. Any
        incomplete direct reaping is HOLD for external role watchdog."""
        # Exact independently reviewed future source must bind this digest;
        # a caller-supplied receipt/boolean cannot authorize signals.
        now=self.now_ns();need(self.last<=now,"CLOCK_OR_DEADLINE");self.last=now
        pin=termination_shape(consent,self.claim_sha,deadline_ns,now)
        need(ACTUAL_TERMINATION_SEAL is not None and ACTUAL_TERMINATION_SEAL==pin,"TERMINATION_AUTHORITY_UNBOUND")
        def reconcile_guard():
            now=self.now_ns();need(self.last<=now<deadline_ns,"RECONCILE_WINDOW");self.last=now;return now
        for x in self.active.values():
            reconcile_guard()
            if x["status"] is None and type(x["pidfd"]) is int:
                try:signal.pidfd_send_signal(x["pidfd"],signal.SIGKILL)
                except ProcessLookupError:pass
        while self.active:
            reconcile_guard()
            for handle,x in tuple(self.active.items()):
                reconcile_guard()
                if x["status"] is None:
                    pid,status=os.waitpid(x["pid"],os.WNOHANG)
                    if pid==x["pid"]:x["status"]=status
                if x["status"] is not None:
                    for fd in (x["fd"],x["rf"],x["wf"],x["pidfd"]):
                        if type(fd)is int:os.close(fd)
                    del self.active[handle]
            if self.active:time.sleep(0.01)
        return {"direct_owned_reaped":not self.active,"pipe_eof_verified":False,"historical_descendants":"UNKNOWN","authority":False}
    def finish_role(self):
        need(not self.active and len(self.finished)==COUNT and len(self.intents)==COUNT,"ROLE_INCOMPLETE")
        self.guard(self.phase_end);self.check_root();self.guard(self.phase_end);os.fsync(self.fd);self.guard(self.phase_end)
        fd=self.fd;self.fd=None;os.close(fd);self.guard(self.phase_end)
        return tuple(self.finished[i] for i in range(COUNT))

def actual_dispatch(*args,**kwargs):raise Hold("ACTUAL_FETCH_PORT_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
