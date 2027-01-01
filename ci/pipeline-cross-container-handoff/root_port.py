"""Root local role port, concrete exact command route. Actual observer unbound."""
import hashlib,os,re,stat,time
from handoff_contract import need,Hold
from root_route import RootRoute,private_read
from oci_roles import role_args
from native_host_bound import preflight
from native_child import proc,bounded,namespace,key
import cgroup_contract as cg
import cgroup_parent as cp
import pid_cgroup_policy as pidcg
ACTUAL_SEAL=None
ACTUAL_OBSERVER_TYPE=None
NS=10**9
def sha(b):return hashlib.sha256(b).hexdigest()
def cgroup_path(path,cid):
    need(type(path)is str and type(cid)is str and re.fullmatch(r"[a-f0-9]{64}",cid))
    need(path.startswith("/sys/fs/cgroup/") and re.fullmatch(r"/sys/fs/cgroup/jbravo-handoff-[a-f0-9]{64}/libpod-"+cid,path))
    parts=path.split("/")[4:];need(all(x not in ("",".","..") for x in parts))
    return parts
def mount_id(fd):
    x=proc("/proc/self/fdinfo/"+str(fd),1024);r=[z[len(b"mnt_id:"):].strip() for z in x.splitlines() if z.startswith(b"mnt_id:")]
    need(len(r)==1 and re.fullmatch(rb"[1-9][0-9]*",r[0]));return int(r[0])
def directory(fd):
    s=os.fstat(fd);need(stat.S_ISDIR(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022);return s
def cgroup_open(path,cid,table):
    parts=cgroup_path(path,cid)
    rows=[x.split(b" ") for x in table.splitlines() if len(x.split(b" "))>5 and x.split(b" ")[4]==b"/sys/fs/cgroup"]
    need(len(rows)==1);r=rows[0];need(r[3]==b"/" and r[r.index(b"-")+1]==b"cgroup2")
    flags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC
    fd=os.open("/sys/fs/cgroup",flags)
    try:
        s=directory(fd);mid=mount_id(fd);need(str(mid).encode()==r[0] and r[2]==("%d:%d"%(os.major(s.st_dev),os.minor(s.st_dev))).encode())
        for part in parts:
            n=os.open(part,flags,dir_fd=fd)
            try:
                actual=directory(n);named=os.stat(part,dir_fd=fd,follow_symlinks=False)
                need(key(actual)==key(named) and mount_id(n)==mid)
            except BaseException:os.close(n);raise
            os.close(fd);fd=n
        out=directory(fd);need(cgroup_leaf(fd,"cgroup.type",1024)==b"domain\n");return os.dup(fd),(out.st_dev,out.st_ino,mid)
    finally:os.close(fd)
def cgroup_leaf(fd,name,cap):
    need(name in ("cgroup.events","cgroup.procs","cgroup.type"))
    before=os.stat(name,dir_fd=fd,follow_symlinks=False);need(stat.S_ISREG(before.st_mode) and before.st_uid==0)
    leaf=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=fd)
    try:
        s=os.fstat(leaf);need(key(s)==key(before) and mount_id(leaf)==mount_id(fd));raw=bounded(leaf,cap)
        need(key(s)==key(os.fstat(leaf))==key(os.stat(name,dir_fd=fd,follow_symlinks=False)))
        return raw
    finally:os.close(leaf)
class RootPort:
    def __init__(self,route,observer,scope,role,expiry_mono,nonce,review_dir,child_gate_sha,parent_hold):
        need(ACTUAL_SEAL is not None and scope==ACTUAL_SEAL and type(route)is RootRoute and ACTUAL_OBSERVER_TYPE is not None and type(observer)is ACTUAL_OBSERVER_TYPE)
        need(role in ("WRITER","READER"));self.route=route;self.observer=observer;self.scope=scope;self.role=role;self.expiry=expiry_mono
        self.expected_args=role_args(route.profile,review_dir,nonce,role,scope,child_gate_sha)[1]
        self.nonce=nonce;self.parent_hold=parent_hold
        self.graph=route.graph;self.expected_policy=route.expected_policy;self.cid=None;self.pre=None;self.cg_path=None;self.cgfd=None;self.wait_rc=None;self.terminal=None;self.last_command=None;self.checkpoint=None;self.parent_observation=None
    def now_ns(self):return time.monotonic_ns()
    def guard(self,kind,deadline,reserve):
        self.checkpoint="ROLE_GUARD_LOCAL";need(type(deadline)is int and type(reserve)is int and self.now_ns()+reserve<=deadline and deadline+30*NS<=self.expiry)
        self.checkpoint="ROLE_GUARD_OBSERVER";self.observer.guard_clock_and_owner(kind,deadline,reserve)
        self.checkpoint="ROLE_GUARD_NAMESPACE";preflight(self.scope,self.route.expected_namespace);self.checkpoint="ROLE_GUARD_RECHECK";self.route.recheck()
        self.checkpoint="ROLE_GUARD_PARENT";cp.check_parent(self.scope,self.nonce,self.route.expected_namespace,self.parent_hold)
        self.checkpoint="ROLE_GUARD_FINAL";need(self.now_ns()+reserve<=deadline);self.checkpoint="ROLE_GUARD_PASS"
    def static_dir(self,cid):return self.route.static_dir(cid)
    def run_dir(self,cid):return self.route.run_dir(cid)
    def bundle(self,cid):return self.route.bundle(cid)
    def verify_policy(self,x):return self.route.verify_policy(x)
    def _id(self,cid):need(type(cid)is str and re.fullmatch(r"[a-f0-9]{64}",cid) and cid==self.cid)
    def _cmd(self,args,end,cap=32768):
        d={};self.last_command=dict(kind=args[0].upper(),detail=d);raw=self.route.cmd(args,end/NS,cap,d)
        return raw,d["command"]
    def create(self,args,end):
        need(self.cid is None and type(args)is list and args==self.expected_args)
        raw,d=self._cmd(args,end)
        cid=raw.decode("ascii").strip();need(re.fullmatch(r"[a-f0-9]{64}",cid));self.cid=cid;return raw,d
    def inspect(self,cid,end):
        self._id(cid);d={};self.last_command=dict(kind="INSPECT",detail=d);x=self.route.inspect(cid,end/NS,d)
        if x.get("State",{}).get("Status")=="exited":self.terminal=x["State"]
        return x
    def init(self,cid,end):self._id(cid);return self._cmd(["init",cid],end)[1]
    def spec(self,x,cid,end):
        self._id(cid);d={};self.last_command=dict(kind="SPEC",detail=d);o=self.route.spec(x,cid,end/NS,d)
        need(type(o.get("linux"))is dict and type(o["linux"].get("cgroupsPath"))is str)
        raw=o["linux"]["cgroupsPath"]
        reported=x.get("State",{}).get("CgroupPath");need(reported is None or reported=="" or (type(reported)is str and reported==raw))
        pid=x.get("State",{}).get("Pid");conmon=x.get("State",{}).get("ConmonPid")
        need(type(pid)is int and pid>0 and type(conmon)is int and conmon>0 and conmon!=pid)
        cf=x.get("ConmonPidFile");expected_paths=(str(self.route.run_dir(cid)/"conmon.pid"),str(self.route.static_dir(cid)/"conmon.pid"))
        need(type(cf)is str and cf in expected_paths)
        conraw=private_read(self.route.wd,self.route.wd_identity,cf,32)
        need(conraw in (str(conmon).encode("ascii"),str(conmon).encode("ascii")+b"\n"))
        self.conmon_pid=conmon;self.conmon_pidfile_path=cf;self.conmon_pidfile_sha=sha(conraw)
        path,start,proc_ident=pidcg.native_mapping(self.scope,self.nonce,cid,pid,raw)
        cgroup_path(path,cid)
        m=self.observer.resolve_cgroup(self.role,cid,raw,path,pid,start,proc_ident,end)
        need(type(m)is dict and set(m)=={"path","oci_sha256","path_sha256","mapping_review_sha256"} and m["path"]==path and m["oci_sha256"]==sha(raw.encode("utf-8")) and m["path_sha256"]==sha(path.encode("ascii")))
        need(re.fullmatch(r"[a-f0-9]{64}",m["mapping_review_sha256"]))
        self.cg_path=path;self.map=m;self.init_pid=pid;self.init_start=start;self.init_proc_ident=proc_ident;self.oci_path=raw
        return o
    def start(self,cid,end):
        self.checkpoint="START_ADMISSION";self._id(cid);need(self.cgfd is None and self.cg_path is not None)
        self.checkpoint="START_NAMESPACE";table=preflight(self.scope,self.route.expected_namespace);self.checkpoint="START_CGROUP_OPEN";self.cgfd,child_ident=cgroup_open(self.cg_path,cid,table)
        self.checkpoint="START_NATIVE_MAPPING";path,start,proc_ident=pidcg.native_mapping(self.scope,self.nonce,cid,self.init_pid,self.oci_path)
        need((path,start,proc_ident)==(self.cg_path,self.init_start,self.init_proc_ident))
        self.checkpoint="START_PARENT_IDENTITY";self.parent_observation={}
        def parent_mark(k):self.checkpoint=k
        parent_ident=cp.check_parent(self.scope,self.nonce,self.route.expected_namespace,self.parent_hold,parent_mark,self.parent_observation)
        self.checkpoint="START_CHILD_PARENT_ID";need(child_ident[0]==parent_ident[0] and child_ident[2]==parent_ident[2] and child_ident[1]!=parent_ident[1])
        self.checkpoint="START_PRE_BASE";base=dict(role=self.role,cid=cid,oci_cgroups_path_sha256=self.map["oci_sha256"],resolved_cgroup_path_sha256=self.map["path_sha256"],host_namespace=namespace(table),identity=parent_ident,same_fd_name=True,cgroup2=True,source_mapping_review_sha256=self.map["mapping_review_sha256"],child_identity=child_ident,init_identity_sha256=sha((str(self.init_pid)+":"+str(start)+":"+str(proc_ident)).encode("ascii")))
        # Independent native observer must match actual prestart identity before launch.
        self.checkpoint="START_OBSERVER_PRE";crun_pin={k:self.route.facts["crun"][k] for k in ("bytes","sha256","version")}
        self.pre=self.observer.capture_pre_cgroup(base,self.init_pid,self.init_start,self.init_proc_ident,self.conmon_pid,self.conmon_pidfile_path,self.conmon_pidfile_sha,self.route.facts["conmon"]["sha256"],crun_pin,end);self.checkpoint="START_OBSERVER_COMPARE";need(type(self.pre)is dict and all(self.pre.get(k)==v for k,v in base.items()) and re.fullmatch(r"[a-f0-9]{64}",self.pre.get("receipt_sha256","")))
        self.checkpoint="START_RESERVE";self.guard("START_RESERVE_AFTER_CGROUP",end,50*NS)
        self.checkpoint="START_NATIVE_COMMAND";return self._cmd(["start",cid],end)[1]
    def wait(self,cid,end):
        self._id(cid);raw,_=self._cmd(["wait",cid],end,32)
        v=raw.decode("ascii").strip();need(re.fullmatch(r"[0-9]{1,3}",v) and int(v)<=255);self.wait_rc=int(v);return raw
    def closure(self,cid,end):
        self._id(cid);need(self.cgfd is not None and self.pre is not None and self.wait_rc==0 and self.terminal is not None)
        need(self.terminal.get("ExitCode")==0 and self.terminal.get("Pid")==0 and self.terminal.get("Status")=="exited")
        table=preflight(self.scope,self.route.expected_namespace)
        need(namespace(table)==self.pre["host_namespace"] and cp.check_parent(self.scope,self.nonce,self.route.expected_namespace,self.parent_hold)==self.pre["identity"])
        events,procs=cp.retained(self.scope,self.nonce,self.route.expected_namespace,self.parent_hold)
        post={k:v for k,v in self.pre.items() if k!="receipt_sha256"}
        post.update(events=events,procs=procs,observed_after_wait_inspect=True)
        actual,owned=self.observer.capture_post_and_owned(post,self.pre,end)
        need(type(actual)is dict and all(actual.get(k)==v for k,v in post.items()))
        return cg.retained_parent_closure(self.pre,actual,owned)
    def logs(self,cid,end):self._id(cid);return self._cmd(["logs",cid],end,8192)[0]
    def reconcile(self,cid,end):
        self._id(cid);self.route.inspect(cid,end/NS,{})
        return {"status":"EXACT_ID_RECONCILIATION_OBSERVED"}
    def close(self):
        if self.cgfd is not None:os.close(self.cgfd);self.cgfd=None
