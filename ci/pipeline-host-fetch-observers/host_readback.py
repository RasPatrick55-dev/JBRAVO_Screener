"""Independent trusted-host readback, no mount/write/exec/network; unbound."""
import os,stat,re,time,hashlib
import held_archive_reader as ar
import owned_fetch_port as p
import private_result_lane as rr
import archive_fetcher as fetch
import inspection_workflow as w
import package_admission as pkg
ACTUAL_HOST_READBACK="b25cee600484414fc566fe444680c49cfabacb7e7655e71fd7adc24e9a96b51a"
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def root_paths(nonce):
    need(type(nonce)is str and re.fullmatch("[a-f0-9]{64}",nonce),"NONCE")
    base="/run/jbravo-native-"+nonce;return base,base+"/archive",base+"/tree"
class Roots:
    """Host root backing mounts remain RW/noexec; observer role RO proved
    separately in exact OCI and held reader. No false prelaunch read-only claim."""
    def __init__(self,nonce,archive_key,result_key,deadline_ns):
        need(ACTUAL_HOST_READBACK is not None,"HOST_READBACK_UNBOUND")
        need(os.getuid()==os.geteuid()==0 and os.getgid()==os.getegid()==0,"HOST_UID")
        self.guard=rr.PhaseGuard(deadline_ns)
        self.base,self.archive,self.result=root_paths(nonce)
        need(type(archive_key)is tuple and type(result_key)is tuple and len(archive_key)==len(result_key)==2 and all(type(x)is int and x>0 for x in archive_key+result_key) and archive_key[0]!=result_key[0],"ROOT_KEYS")
        self.keys=(archive_key,result_key);self.fds=[];self.mids=[];self.flags=[];self.digests=[]
        try:
            self.guard();s=os.stat(self.base,follow_symlinks=False);need(stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==0 and stat.S_IMODE(s.st_mode)==0o711,"PARENT")
            self.parent=os.open(self.base,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
            self.parent_key=ar.same_stat(os.fstat(self.parent));need(self.parent_key==ar.same_stat(s),"PARENT")
            self.guard()
            for name in ("archive","tree"):
                fd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=self.parent)
                self.fds.append(fd);self.mids.append(ar.mount_id(fd))
            for i in (0,1):self.check_root(i,first=True)
        except BaseException:
            for fd in self.fds:os.close(fd)
            if hasattr(self,"parent"):os.close(self.parent)
            raise
    def check_root(self,i,first=False):
        self.guard();need(ar.same_stat(os.fstat(self.parent))==self.parent_key==ar.same_stat(os.stat(self.base,follow_symlinks=False)),"PARENT_DRIFT")
        fd=self.fds[i];name=("archive","tree")[i];path=(self.archive,self.result)[i]
        s=os.fstat(fd);need(ar.root_shape(s,self.keys[i]) and ar.same_stat(s)==ar.same_stat(os.stat(name,dir_fd=self.parent,follow_symlinks=False)) and ar.mount_id(fd)==self.mids[i],"ROOT")
        dev=f"{os.major(s.st_dev)}:{os.minor(s.st_dev)}".encode("ascii")
        raw=ar.read_proc("/proc/self/mountinfo",65536)
        d=(p.rw_mount_row if i==0 else rr.result_mount_row)(raw,self.mids[i],dev,path.encode("ascii"))
        v=os.fstatvfs(fd);cap,inos=((ar.BYTES,ar.INODES),(rr.ROOT_BYTES,rr.ROOT_INODES))[i];mask=os.ST_NOSUID|os.ST_NODEV|os.ST_NOEXEC
        need(v.f_flag&mask==mask and not v.f_flag&os.ST_RDONLY and v.f_frsize>0 and v.f_frsize*v.f_blocks==cap and v.f_files==inos,"ROOT_QUOTA")
        if first:self.digests.append(d);self.flags.append(v.f_flag)
        else:need(d==self.digests[i] and v.f_flag==self.flags[i],"MOUNT_DRIFT")
        self.guard()
    def inventory(self,i,names):
        self.check_root(i);actual=os.listdir(self.fds[i]);need(len(actual)==len(names) and set(actual)==set(names),"INVENTORY");self.guard()
    def read_result(self,name,pin):
        self.check_root(1);need(type(pin)is dict and set(pin)=={"device","inode","size","sha256"} and pin["device"]==self.keys[1][0],"RESULT_PIN")
        raw=rr.read_raw_pin(self.fds[1],name,(pin["device"],pin["inode"]),pin["size"],pin["sha256"],self.mids[1],self.flags[1],self.guard)
        self.check_root(1);return raw
    def capture_journal(self,size,sha):
        self.check_root(1);s=os.stat("acquire.intent",dir_fd=self.fds[1],follow_symlinks=False)
        pin={"device":s.st_dev,"inode":s.st_ino,"size":size,"sha256":sha}
        raw=self.read_result("acquire.intent",pin);need(len(raw)<=p.JOURNAL_CAP,"INTENT_CAP")
        return raw,pin
    def read_archives(self,targets,writer_rows):
        need(type(writer_rows)is list and len(writer_rows)==223 and len(targets)==223,"ARCHIVE_COUNT")
        names=tuple(f"archive-{i:03d}.tgz" for i in range(223));self.inventory(0,names)
        out=[];seen=set();total=0
        for i,(target,row,name) in enumerate(zip(targets,writer_rows,names)):
            self.guard();need(type(row)is dict and set(row)=={"ordinal","device","inode","size","sha256","integrity","local_mount_id","uid","gid","mode","nlink"},"WRITER_ROW")
            need(type(row["ordinal"])is int and row["ordinal"]==i and type(row["size"])is int and 18<=row["size"]<=fetch.PER_CAP and pkg.h(row["sha256"]) and row["integrity"]==target["integrity"] and row["uid"]==row["gid"]==65532 and row["mode"]==0o600 and row["nlink"]==1,"WRITER_PIN")
            key=(row["device"],row["inode"]);need(key[0]==self.keys[0][0] and key not in seen,"FILE_ALIAS");seen.add(key)
            before=os.stat(name,dir_fd=self.fds[0],follow_symlinks=False);need(ar.file_shape(before,key,row["size"]),"ARCHIVE_NAME")
            fd=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=self.fds[0])
            try:
                s=os.fstat(fd);need(ar.same_stat(s)==ar.same_stat(before) and ar.mount_id(fd)==self.mids[0] and os.fstatvfs(fd).f_flag==self.flags[0],"ARCHIVE_FD")
                sha,sri=p.exact_readback(fd,row["size"],self.guard)
                need((sha,sri)==(row["sha256"],row["integrity"]) and ar.same_stat(os.fstat(fd))==ar.same_stat(s)==ar.same_stat(os.stat(name,dir_fd=self.fds[0],follow_symlinks=False)) and ar.mount_id(fd)==self.mids[0],"ARCHIVE_READBACK")
            finally:os.close(fd)
            total+=row["size"];need(total<=fetch.TOTAL_CAP,"AGGREGATE")
            out.append({"ordinal":i,"filename":name,"size":row["size"],"sha256":sha,"integrity":sri,"device":key[0],"inode":key[1],"mount_id":self.mids[0],"uid":65532,"gid":65532,"mode":0o600,"nlink":1})
        self.inventory(0,names);return out
    def close(self):
        for fd in self.fds:os.close(fd)
        os.close(self.parent)

def validate_intents(raw,rows,claim_sha):
    need(type(raw)is bytes and 0<len(raw)<=p.JOURNAL_CAP and raw.endswith(b"\n"),"INTENTS")
    lines=raw.splitlines();need(len(lines)==223 and len(rows)==223,"INTENT_COUNT")
    for i,(line,row) in enumerate(zip(lines,rows)):
        x=pkg.strict_json(line,4096)
        need(fetch.canonical(x)==line and set(x)=={"ordinal","reserved","deadline_ns","claim_sha256"} and type(x["ordinal"])is int and x["ordinal"]==i and type(x["reserved"])is int and x["reserved"]==row["source"]["reserved"] and type(x["deadline_ns"])is int and x["deadline_ns"]>0 and x["claim_sha256"]==claim_sha,"INTENT_ROW")
    return pkg.sha(raw)
def acquire_readback(roots,scope,scope_raw,role_pin,run_sha,claim_sha,owned_host_closed):
    need(ACTUAL_HOST_READBACK is not None and owned_host_closed is True,"HOST_CLOSURE_UNBOUND")
    roots.inventory(1,("acquire.intent","acquire.transport"))
    data=rr.strict_private_json(rr.split_frame(roots.read_result("acquire.transport",role_pin)))
    need(set(data)=={"schema","rows","aggregate","owned_readback","intent_bytes","intent_sha256","intent_count","authority","independent_readback"} and data["schema"]=="ACQUIRE_OWNED_READBACK_ONLY_R001" and data["authority"] is False and data["independent_readback"] is False and data["intent_count"]==223,"ACQUIRE_RECEIPT")
    rows=data["rows"];agg=fetch.aggregate(scope,fetch.EXACT_SCOPE_SHA,rows,run_sha,claim_sha);need(agg==data["aggregate"],"AGGREGATE_BIND")
    raw,jpin=roots.capture_journal(data["intent_bytes"],data["intent_sha256"])
    need(validate_intents(raw,rows,claim_sha)==data["intent_sha256"],"INTENT_BIND")
    rb=roots.read_archives(scope["targets"],data["owned_readback"])
    # Current host backing remains RW/noexec; no-other-writer is the separately
    # adopted trusted exclusive role/closure boundary, not malicious host proof.
    readback={"run_sha256":run_sha,"claim_sha256":claim_sha,"scope_sha256":fetch.EXACT_SCOPE_SHA,
              "rows":rb,"host_backing_rw_noexec":True,"no_other_writer":True,"all_workers_closed":True,"authority":False}
    tr,ids=w.transport_bridge(scope,scope_raw,rows,readback,run_sha,claim_sha)
    return tr,ids,{"acquire.intent":jpin,"acquire.transport":role_pin},readback
def observer_readback(roots,role,role_pin,prior,targets,writer_rows,expected_archive_rows):
    need(ACTUAL_HOST_READBACK is not None and type(role)is int and role in (1,2),"OBSERVER_READBACK_UNBOUND")
    name=f"observer-{role}.json";expected=tuple(prior)+(name,)
    roots.inventory(1,expected)
    for k,pin in prior.items():
        b=roots.read_result(k,pin);del b
    raw=roots.read_result(name,role_pin)
    body=rr.split_frame(raw);o=rr.strict_private_json(body)
    need(o.get("schema")=="BATCH_INSPECTION_R002" and o.get("status")=="OBSERVED_NOT_ACCEPTED_HOLD" and o.get("authority") is False,"OBSERVER_RECEIPT")
    # Full same-held archive digest replay AFTER role closure; no source reuse
    # if any object, byte, path or mount identity has changed.
    again=roots.read_archives(targets,writer_rows);need(again==expected_archive_rows,"ARCHIVE_REPLAY_DRIFT")
    pin={**prior,name:role_pin};roots.inventory(1,expected)
    return pin,pkg.sha(body),w.d({"archive_rows":again,"result_pins":pin})

def final_private_compare(roots,pins,term1,term2,source_sha,transport_sha,custody_sha,scope_raw,fetch_raw):
    need(ACTUAL_HOST_READBACK is not None,"FINAL_READBACK_UNBOUND")
    need(type(pins)is dict and set(pins)=={"acquire.intent","acquire.transport","observer-1.json","observer-2.json"},"RESULT_SET")
    roots.inventory(1,tuple(pins))
    for name in ("acquire.intent","acquire.transport"):
        raw=roots.read_result(name,pins[name]);del raw
    a1=roots.read_result("observer-1.json",pins["observer-1.json"])
    a2=roots.read_result("observer-2.json",pins["observer-2.json"])
    import role_adapters
    return role_adapters.compare_private_frames(a1,a2,term1,term2,source_sha,transport_sha,custody_sha,scope_raw,fetch_raw)

def actual_dispatch(*args,**kwargs):raise Hold("ACTUAL_HOST_READBACK_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
