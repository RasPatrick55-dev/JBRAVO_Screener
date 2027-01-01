"""One independent root observer in controller mount namespace, host PID namespace."""
import os,re,stat,time,json,pathlib,hashlib
from handoff_contract import need,Hold
import observer_protocol as p
from observer_commands import cli,TOOLS
import observer_cli as oc
import cgroup_parent as cp
import pid_cgroup_policy as pm
import pidfd_observation as pf
import native_host_bound as nh
from native_child import proc,namespace
from root_route import private_read,pin
from root_port import cgroup_open
ACTUAL_SEAL=None
ACTUAL_TRUST_SHA=None
ACTUAL_CHILD_PINS=None
ACTUAL_ROOT_TOOL_RECEIPT_SHA=None
OPS={"BIND_ROOT_NAMESPACE","GUARD","VERIFY_ROOT_TOOLS","BIND_ENGINE","CLI","ROOT_PREFLIGHT","CGROUP_PARENT_INTENT","CGROUP_CONTROL_INTENT","CGROUP_PARENT_READY","MOUNT_INTENT","MOUNT_RECEIPT","HOST_VIEW","VERIFY_CHILD_SCOPE","CGROUP_MAPPING","CGROUP_PRE","CGROUP_POST","CGROUP_PARENT_REMOVE_INTENT","UMOUNT_INTENT","UMOUNT_RECEIPT","ROOT_POST"}
def sh(x):return p.sha(p.canon(p.pack(x)))
def ns_path(path):
    s=os.stat(path);return s.st_dev,s.st_ino
class Observer:
    def __init__(self,g,controller_pid,controller_start,controller_pidfd,controller_fd,wall_anchor,mono_anchor,expiry_wall,tool_receipt_sha,trust_sha,outer_baseline_sha):
        need(ACTUAL_SEAL is not None and g["scope_sha256"]==ACTUAL_SEAL and ACTUAL_TRUST_SHA is not None and trust_sha==ACTUAL_TRUST_SHA and tool_receipt_sha==ACTUAL_ROOT_TOOL_RECEIPT_SHA)
        self.g=g;self.scope=g["scope_sha256"];self.nonce=g["nonce"];self.expiry=g["expiry_mono_ns"];self.deadline=g["outer_deadline_ns"]
        self.pid=controller_pid;self.start=controller_start;self.pfd=controller_pidfd;self.controller_fd=controller_fd
        self.wall=wall_anchor;self.mono=mono_anchor;self.expiry_wall=expiry_wall;self.initial_mount=ns_path("/proc/self/ns/mnt");self.pidns=ns_path("/proc/self/ns/pid")
        self.cli_observation=None;self.checkpoint=None;self.guard_checkpoint=None;self.crun_version=None;self.root_baseline=None;need(p.h(outer_baseline_sha));self.outer_baseline_sha=outer_baseline_sha
        self.ns=None;self.wd=None;self.child_sha=None;self.role=None;self.cid=None;self.commands=[];self.role_start=0;self.step=0;self.parent_hold=None;self.expected_mount=None;self.pre=None;self.pids=None;self.host_views=[];self.completed_roles=[];self.role_closure=None;self.intents=set();self.cli_failed=False;self.role_child_identity=None;self.role_child_gone=False
    def guard(self,end,reserve,alive=True):
        self.guard_checkpoint="CLOCK";n=time.monotonic_ns();w=time.time_ns()
        need(type(end)is int and type(reserve)is int and reserve>=0 and n+reserve<=end<=self.deadline and end+30*10**9<=self.expiry and w+reserve+30*10**9<=self.expiry_wall and abs((w-self.wall)-(n-self.mono))<=2*10**9)
        self.guard_checkpoint="CONTROLLER_IDENTITY"
        if alive:need(not pf.poll_exited(self.pfd) and pm.stat_start(proc("/proc/"+str(self.pid)+"/stat",4096),self.pid)==self.start)
        self.guard_checkpoint="NAMESPACE"
        if self.ns is not None:need(ns_path("/proc/self/ns/mnt")==self.ns and ns_path("/proc/self/ns/pid")==self.pidns)
        self.guard_checkpoint="PASS"
    def intent(self,name):
        need(name not in self.intents);self.intents.add(name)
    def bind_namespace(self,scope,nonce,end):
        need(scope==self.scope and nonce==self.nonce and self.ns is None)
        self.guard(end,10**9);base="/proc/"+str(self.pid)
        need(ns_path(base+"/ns/pid")==self.pidns and pf.fdinfo_pid(proc("/proc/self/fdinfo/"+str(self.pfd),1024))==self.pid)
        wanted=ns_path(base+"/ns/mnt");need(wanted!=self.initial_mount)
        fd=os.open(base+"/ns/mnt",os.O_RDONLY|os.O_CLOEXEC)
        try:
            s=os.fstat(fd);need((s.st_dev,s.st_ino)==wanted==ns_path(base+"/ns/mnt"))
            self.guard(end,10**9);os.setns(fd,os.CLONE_NEWNS)
        finally:os.close(fd)
        need(ns_path("/proc/self/ns/mnt")==wanted==ns_path(base+"/ns/mnt") and ns_path("/proc/self/ns/pid")==self.pidns)
        self.ns=wanted;self.guard(end,0);return wanted
    def check_role_child(self,cid,required):
        observed=cp.role_child_layout(self.parent_hold[1],cid,required)
        if observed is None:
            if self.role_child_identity is not None:self.role_child_gone=True
        else:
            need(not self.role_child_gone and (self.role_child_identity is None or self.role_child_identity==observed))
            self.role_child_identity=observed
        return observed
    def typed_cli(self,q,end):
        need(self.wd is not None and not self.cli_failed and len(self.commands)<40 and type(q)is dict and type(q.get("kind"))is str)
        k=q["kind"];self.cli_observation=dict(kind=k if k in ("CREATE","INSPECT","INIT","START","WAIT","LOGS") else "OTHER",phase="AUTHORIZATION",native=None)
        if k.startswith("PACKAGE_"):
            order=[(a,t) for t,_ in TOOLS for a in ("PACKAGE_MANIFEST","PACKAGE_OWNER","PACKAGE_VERSION","PACKAGE_VERIFY")]
            need(len(self.commands)<len(order) and (k,q.get("tool"))==order[len(self.commands)] and set(q)=={"kind","tool"})
        elif k in ("INFO","PULL","IMAGE_INSPECT"):
            need(set(q)=={"kind"} and len(self.commands)=={"INFO":16,"PULL":17,"IMAGE_INSPECT":18}[k])
        elif k in ("MOUNT","UMOUNT"):
            need(set(q)=={"kind"} and k+"_INTENT" in self.intents and not any(x[0]==k for x in self.commands))
            if k=="UMOUNT":need(len(self.host_views)==3 and "CGROUP_PARENT_REMOVE_INTENT" in self.intents)
        elif k=="CREATE":
            need(set(q)=={"kind","role"} and self.child_sha is not None)
            expected="WRITER" if self.role is None else "READER"
            need(q["role"]==expected and (self.role is None or (self.step==8 and len(self.host_views)==2)))
            self.role=q["role"];self.cid=None;self.role_child_identity=None;self.role_child_gone=False;self.step=0;self.pre=None;self.wait_rc=None;self.terminal=None;self.role_closure=None;self.role_start=len(self.commands)
        else:
            need(set(q)=={"kind","cid"} and self.role in ("WRITER","READER") and q["cid"]==self.cid)
            expected=("CREATE","INSPECT","INIT","INSPECT","START","WAIT","INSPECT","LOGS")
            need(0<=self.step<len(expected) and k==expected[self.step])
            if k=="START":need(self.pre is not None)
            if k=="LOGS":need(self.pids is None) # independent closure completed
            q=dict(q,role=self.role)
        self.cli_observation["phase"]="ARGV_PROJECTION"
        args,cap=cli(wd=self.wd,nonce=self.nonce,scope=self.scope,child_sha=self.child_sha,**q)
        self.checkpoint="ROOT_BEFORE_CLI";need(self.root_baseline is not None and cp.root_snapshot(self.scope,self.ns)==self.root_baseline)
        if k in ("CREATE","INSPECT","INIT","START","WAIT","LOGS"):
            self.checkpoint="ROLE_PARENT_BEFORE_CLI";need(self.parent_hold is not None);cp.check_parent(self.scope,self.nonce,self.ns,self.parent_hold)
            self.checkpoint="ROLE_LEAVES_BEFORE_CLI"
            if k=="CREATE":cp.empty(self.parent_hold[1]);cp.no_children(self.parent_hold[1])
            else:self.check_role_child(self.cid,k=="START")
        self.cli_observation["phase"]="NATIVE";self.cli_observation["native"]={}
        try:raw,d,cl=oc.run(self.scope,args,end,cap,self.controller_fd,self.nonce,self.guard,self.cli_observation["native"])
        except Exception:self.cli_failed=True;raise
        self.checkpoint="ROOT_AFTER_CLI";need(cp.root_snapshot(self.scope,self.ns)==self.root_baseline)
        if k in ("CREATE","INSPECT","INIT","START","WAIT","LOGS"):
            self.checkpoint="ROLE_PARENT_AFTER_CLI";cp.check_parent(self.scope,self.nonce,self.ns,self.parent_hold)
            self.checkpoint="ROLE_LEAVES_AFTER_CLI"
            if k=="CREATE":
                x=raw.decode("ascii").strip();need(re.fullmatch(r"[a-f0-9]{64}",x));self.check_role_child(x,False)
            else:self.check_role_child(self.cid,k=="INIT")
        self.cli_observation["phase"]="RETURN_VALIDATION"
        self.commands.append((k,sh(cl),d))
        if k=="PACKAGE_VERSION" and q.get("tool")=="crun":self.crun_version=raw.decode("ascii").strip()
        if k=="CREATE":
            cid=raw.decode("ascii").strip();need(re.fullmatch(r"[a-f0-9]{64}",cid));self.cid=cid;self.step=1
        elif "cid" in q:
            if k=="WAIT":
                v=raw.decode("ascii").strip();need(re.fullmatch(r"[0-9]{1,3}",v) and int(v)<=255);self.wait_rc=int(v)
            if k=="INSPECT" and self.step==6:
                from role_operator import terminal
                x=json.loads(raw);need(type(x)is list and len(x)==1);self.terminal=terminal(x[0],self.cid);need(self.terminal["ExitCode"]==self.wait_rc and self.terminal.get("OOMKilled") is False)
            self.step+=1
            if k=="LOGS":
                from oci_roles import parse_child
                need(self.step==8 and self.role_closure is not None and self.pids is None)
                v=parse_child(raw,self.scope,self.role,self.wait_rc)
                rec=dict(role=self.role,cid_sha256=p.sha(self.cid.encode("ascii")),child_sha256=v["receipt_sha256"],closure_sha256=self.role_closure)
                need(len(self.completed_roles)<2 and rec["role"]==("WRITER","READER")[len(self.completed_roles)] and all(z["cid_sha256"]!=rec["cid_sha256"] for z in self.completed_roles))
                self.completed_roles.append(rec)
        self.cli_observation["phase"]="RETURNED"
        return dict(raw=raw,diagnostic=d)
    def scope_args(self,scope,nonce):need(scope==self.scope and nonce==self.nonce)
    def handle(self,op,a,end):
        self.checkpoint="REQUEST_ADMISSION";need(op in OPS and type(a)is tuple);self.guard(end,0)
        self.checkpoint="OPERATION"
        if op=="BIND_ROOT_NAMESPACE":return self.bind_namespace(*a,end)
        need(self.ns is not None)
        if op=="GUARD":
            stage,reserve=a;need(type(stage)is str and re.fullmatch(r"[A-Z_]{1,64}",stage));self.guard(end,reserve);return True
        if op=="VERIFY_ROOT_TOOLS":
            scope,nonce,baseline=a;self.scope_args(scope,nonce);need(ACTUAL_ROOT_TOOL_RECEIPT_SHA is not None and self.root_baseline is None);self.checkpoint="ROOT_CONTROLLER_BASELINE";need(cp.root_snapshot(scope,self.ns)==baseline and cp.root_baseline_digest(baseline)==self.outer_baseline_sha);self.root_baseline=baseline;self.intent(op);return True
        if op=="BIND_ENGINE":
            wd,scope=a;need(scope==self.scope and self.wd is None and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}",wd))
            s=os.lstat(wd);need(stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==0 and stat.S_IMODE(s.st_mode)==0o700 and os.path.realpath(wd)==wd)
            self.wd=wd;self.wdid=(s.st_dev,s.st_ino,s.st_uid,s.st_gid);return True
        if op=="CLI":need(len(a)==1);return self.typed_cli(a[0],end)
        if op=="ROOT_PREFLIGHT":
            scope,nonce,pins=a;self.scope_args(scope,nonce);need(pins==ACTUAL_CHILD_PINS and type(pins)is dict and len(self.commands)==19);self.intent(op);return sh((scope,nonce,pins,self.ns))
        if op=="CGROUP_PARENT_INTENT":
            scope,nonce,rid,ctr,sub=a;self.scope_args(scope,nonce);self.intent(op)
            root,r=cp.root_open(scope,self.ns)
            try:
                need(r==rid and self.root_baseline==(rid,ctr,sub) and cp.root_baseline_fd(root,r)==self.root_baseline)
                try:os.stat(pm.parent_path(nonce)[1:],dir_fd=root,follow_symlinks=False)
                except FileNotFoundError:pass
                else:raise Hold("HOLD_PARENT_EXISTS")
                self.parent_hold=(root,None,rid,None,ctr,sub);root=None
            finally:
                if root is not None:os.close(root)
            return True
        if op=="CGROUP_CONTROL_INTENT":
            scope,nonce,pi,control=a;self.scope_args(scope,nonce);self.intent(op);need(self.parent_hold is not None and control==cp.control_for(self.parent_hold[4],self.parent_hold[5]))
            root,_,rid,_,ctr,sub=self.parent_hold
            fd=os.open(pm.parent_path(nonce)[1:],os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=root)
            try:
                need(cp.ident(fd)==pi and cp.node(fd,"cgroup.type",1024)==b"domain\n" and cp.tokens(cp.node(fd,"cgroup.subtree_control",1024))==set());cp.empty(fd);cp.no_children(fd)
                self.parent_hold=(root,fd,rid,pi,ctr,sub);fd=None
            finally:
                if fd is not None:os.close(fd)
            return True
        if op=="CGROUP_PARENT_READY":
            scope,nonce,rid,pi,ctr,sub,control=a;self.scope_args(scope,nonce);self.intent(op);need(control==cp.control_for(ctr,sub))
            need(self.parent_hold[2:]==(rid,pi,ctr,sub));cp.retained(scope,nonce,self.ns,self.parent_hold);return True
        if op=="MOUNT_INTENT":
            scope,nonce,expected=a;self.scope_args(scope,nonce);self.intent(op)
            need(nh.underlying_after_umount(scope,nonce,expected,self.ns));self.expected_mount=expected;return True
        if op=="MOUNT_RECEIPT":
            self.checkpoint="MOUNT_RECEIPT_BIND";scope,nonce,d,expected=a;self.scope_args(scope,nonce);need(expected==self.expected_mount and self.commands[-1][0]=="MOUNT" and d==self.commands[-1][2])
            self.checkpoint="MOUNT_RECEIPT_SNAPSHOT";x=nh.mounted_snapshot(scope,nonce,expected,"HOST_EMPTY",self.ns);self.checkpoint="MOUNT_RECEIPT_RETURN";return sh((self.commands[-1][1],x))
        if op=="HOST_VIEW":
            raw,want=a;need(p.sha(raw)==want and len(self.host_views)<3)
            role=("HOST_EMPTY","HOST_AFTER_WRITE","HOST_AFTER_READER")[len(self.host_views)]
            need([z["role"] for z in self.completed_roles]==["WRITER","READER"][:len(self.host_views)])
            if role!="HOST_EMPTY":need(self.step==8 and self.pids is None and self.role_closure==self.completed_roles[-1]["closure_sha256"])
            x=nh.mounted_snapshot(self.scope,self.nonce,self.expected_mount,role,self.ns);need(p.canon(x)==raw);self.host_views.append(want);return True
        if op=="VERIFY_CHILD_SCOPE":
            scope,root,review,raw,want=a;need(scope==self.scope and review==self.wd+"/review" and p.sha(raw)==want and len(self.host_views)==1 and self.child_sha is None)
            from child_loader import decode_gate
            x=decode_gate(raw,want,"WRITER",scope);need(x["root"]==root and x["nonce"]==self.nonce)
            need(private_read(self.wd,self.wdid,review+"/ROLE_SCOPE.json",4096)==raw)
            for n,h in ACTUAL_CHILD_PINS.items():need(p.sha(private_read(self.wd,self.wdid,review+"/"+n,65536))==h)
            self.child_sha=want;return True
        if op=="CGROUP_MAPPING":
            role,cid,raw,path,pid,start,proc_ident=a;need(role==self.role and cid==self.cid and self.step==4)
            actual=pm.native_mapping(self.scope,self.nonce,cid,pid,raw);need(actual==(path,start,proc_ident));self.actual_mapping=(path,start,proc_ident,pid)
            return dict(path=path,oci_sha256=p.sha(raw.encode()),path_sha256=p.sha(path.encode()),mapping_review_sha256=sh((role,cid,raw,path,start,proc_ident)))
        if op=="CGROUP_PRE":
            self.checkpoint="CGROUP_PRE_BIND";base,pid,start,proc_ident,conmon,confile_path,confile_sha,conmon_sha,crun_pin=a
            need(self.step==4 and base["role"]==self.role and base["cid"]==self.cid and self.pids is None and base["identity"]==cp.check_parent(self.scope,self.nonce,self.ns,self.parent_hold))
            self.checkpoint="CGROUP_PRE_TOOL";need(pin("/usr/bin/conmon")["sha256"]==conmon_sha and type(crun_pin)is dict and set(crun_pin)=={"bytes","sha256","version"} and crun_pin["version"]==self.crun_version==pf.CRUN_VERSION and pin("/usr/bin/crun")=={k:crun_pin[k] for k in ("bytes","sha256")} and self.actual_mapping[1:]==(start,proc_ident,pid))
            self.checkpoint="CGROUP_PRE_CONMON_FILE";need(p.sha(private_read(self.wd,self.wdid,confile_path,32))==confile_sha)
            self.checkpoint="CGROUP_PRE_CHILD_IDENTITY";cfd,cident=cgroup_open(self.actual_mapping[0],self.cid,nh.preflight(self.scope,self.ns))
            try:need(cident==base["child_identity"])
            finally:os.close(cfd)
            # Exact init exe source supported only crun at prestart; no alternate.
            self.checkpoint="CGROUP_PRE_INIT_PIDFD"
            def init_mark(k):self.checkpoint="INIT_"+k
            def conmon_mark(k):self.checkpoint="CONMON_"+k
            i=pf.open_exact(self.scope,pid,"/usr/bin/crun",crun_pin,init_mark);c=None
            try:
                self.checkpoint="CGROUP_PRE_INIT_COMPARE";need(i[2]==start and i[3]==proc_ident);self.checkpoint="CGROUP_PRE_CONMON_PIDFD";c=pf.open_exact(self.scope,conmon,"/usr/bin/conmon",None,conmon_mark)
                self.checkpoint="CGROUP_PRE_CONMON_MEMBERSHIP";membership=pm.unified(proc("/proc/"+str(conmon)+"/cgroup",1024))
                need(membership==oc.controller_path(self.nonce))
            except BaseException:
                pf.close(i)
                if c is not None:pf.close(c)
                raise
            self.checkpoint="CGROUP_PRE_RETURN";self.pids=(i,pid,c,conmon);self.pre=dict(base,receipt_sha256=sh((base,i[1:],c[1:],confile_sha,membership)));return self.pre
        if op=="CGROUP_POST":
            post,pre=a;need(self.step==7 and self.pre==pre and self.pids is not None and self.commands[-2][0]=="WAIT" and self.commands[-1][0]=="INSPECT" and self.wait_rc==0 and self.terminal["ExitCode"]==0 and self.terminal["Pid"]==0)
            ev,ps=cp.retained(self.scope,self.nonce,self.ns,self.parent_hold);need(post["events"]==ev and post["procs"]==ps)
            i,ip,c,co=self.pids;need(pf.post_exit(self.scope,i,ip)=="EXACT_PIDFD_EXIT_OBSERVED_NOT_CHILD_REAP" and pf.post_exit(self.scope,c,co)=="EXACT_PIDFD_EXIT_OBSERVED_NOT_CHILD_REAP")
            pf.close(i);pf.close(c);self.pids=None
            # Trusted managed stock root engine/controller/no other actors is
            # explicit reviewed scope premise, not hostile-root containment.
            need(ACTUAL_TRUST_SHA is not None and not self.cli_failed and all(x[2]["returncode"]==0 for x in self.commands[self.role_start:]))
            # At role boundary observer is outside controller cgroup; only the
            # known waiting controller may remain. No unexpected child cgroups.
            need(cp.node(self.controller_fd,"cgroup.procs",65536)==str(self.pid).encode("ascii")+b"\n")
            need(cp.events(cp.node(self.controller_fd,"cgroup.events",1024))=={b"populated":1,b"frozen":0});cp.no_children(self.controller_fd)
            actual=dict(post,receipt_sha256=sh((post,"KNOWN_PIDFD_EXITS",tuple(x[1] for x in self.commands[self.role_start:]))))
            owned=dict(role=self.role,cid=self.cid,wait_exit=0,inspect_exit=0,pid=0,owned_reaped=True,no_unknown_descendants=True,pre_cgroup_sha256=pre["receipt_sha256"],post_cgroup_sha256=actual["receipt_sha256"],terminal_sha256=sh((pre["receipt_sha256"],actual["receipt_sha256"],ACTUAL_TRUST_SHA,"CONTROLLER_ONLY_OUTER_CGROUP")))
            self.role_closure=owned["terminal_sha256"];return actual,owned
        if op=="CGROUP_PARENT_REMOVE_INTENT":
            scope,nonce,pi=a;self.scope_args(scope,nonce);self.intent(op);need(pi==self.parent_hold[3] and len(self.host_views)==3);cp.retained(scope,nonce,self.ns,self.parent_hold);cp.no_children(self.parent_hold[1]);return True
        if op=="UMOUNT_INTENT":
            self.scope_args(*a);self.intent(op);root,fd,rid,pi,ctr,sub=self.parent_hold
            try:os.stat(pm.parent_path(self.nonce)[1:],dir_fd=root,follow_symlinks=False)
            except FileNotFoundError:pass
            else:raise Hold("HOLD_CGROUP_PARENT_PRESENT")
            need(cp.ident(root)==rid and cp.node(root,"cgroup.controllers",1024)==ctr and cp.node(root,"cgroup.subtree_control",1024)==sub)
            cp.close_parent(self.parent_hold);self.parent_hold=None;return True
        if op=="UMOUNT_RECEIPT":
            self.checkpoint="UMOUNT_RECEIPT_BIND";scope,nonce,d,expected=a;self.scope_args(scope,nonce);need(expected==self.expected_mount and self.commands[-1][0]=="UMOUNT" and d==self.commands[-1][2]);self.checkpoint="UMOUNT_RECEIPT_SNAPSHOT";need(nh.underlying_after_umount(scope,nonce,expected,self.ns));self.checkpoint="UMOUNT_RECEIPT_RETURN";return sh((self.commands[-1][1],expected))
        if op=="ROOT_POST":
            scope,nonce,review=a;self.scope_args(scope,nonce);need(review==self.wd+"/review" and self.commands[-1][0]=="UMOUNT" and self.parent_hold is None and len(self.host_views)==3 and self.role=="READER" and self.step==8 and self.pids is None and [z["role"] for z in self.completed_roles]==["WRITER","READER"] and self.completed_roles[0]["cid_sha256"]!=self.completed_roles[1]["cid_sha256"]);self.intent(op);return True
        raise Hold("HOLD_UNRECOGNIZED")
    def serve(self,sock):
        seq=0
        while True:
            self.cli_observation=None;self.checkpoint=None;self.guard_checkpoint=None
            try:x,qsha=p.receive(sock,self.deadline);op,a,end=p.check_request(x,self.scope,self.nonce,seq)
            except Exception:raise Hold("HOLD_OBSERVER_NO_RETRY")
            try:res=self.handle(op,a,end)
            except Exception:
                # Only already authenticated exact request; one private bounded
                # HOLD response, no retry or additional native operation.
                if op in OPS:
                    try:p.send(sock,p.response(qsha,self.scope,self.nonce,seq,op,"HOLD",dict(cli=self.cli_observation if op=="CLI" else None,operation=op,checkpoint=self.checkpoint,guard=self.guard_checkpoint)),end)
                    except Exception:pass
                raise Hold("HOLD_OBSERVER_NO_RETRY")
            p.send(sock,p.response(qsha,self.scope,self.nonce,seq,op,"PASS",res),end);seq+=1
            if op=="ROOT_POST":return
