"""Standalone immutable observer bootstrap, actual source/owner pins unset."""
import base64,hashlib,json,os,re,sys,types,time
ACTUAL_GATE_SHA=None
ACTUAL_BUNDLE_SHA=None
ACTUAL_SOURCE_PINS=None
NAMES=("handoff_contract","native_mount_policy","mount_controller","native_child","native_host_bound","root_preflight","root_command","seccomp_upstream_v015","root_route","oci_roles","role_operator","cgroup_contract","pid_cgroup_policy","pidfd_observation","cgroup_parent","root_port","child_loader","observer_protocol","observer_commands","observer_cli","observer_worker")
def need(v):
    if not v:raise RuntimeError("HOLD_OBSERVER_NO_RETRY")
def sha(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")+b"\n"
def h(v):return type(v)is str and re.fullmatch(r"[a-f0-9]{64}",v) is not None
def inspect_bundle(raw,bundle_sha,gate_sha,pins):
    need(type(raw)is bytes and 0<len(raw)<=384*1024 and sha(raw)==bundle_sha and h(gate_sha) and type(pins)is dict and set(pins)==set(NAMES))
    def pairs(x):
        d={}
        for k,v in x:need(k not in d);d[k]=v
        return d
    def bad(v):raise ValueError("HOLD")
    x=json.loads(raw,object_pairs_hook=pairs,parse_constant=bad);need(raw==canon(x) and type(x)is dict and set(x)=={"schema","gate","binding","modules"} and x["schema"]=="OBSERVER_BUNDLE_R001")
    g=x["gate"];b=x["binding"];need(type(g)is dict and sha(canon(g))==gate_sha and type(b)is dict and set(b)=={"wall_anchor_ns","mono_anchor_ns","expiry_wall_ns","tool_receipt_sha256","trust_sha256"} and sha(canon(b))==g["observer_binding_sha256"])
    need(all(type(b[k])is int and b[k]>0 for k in ("wall_anchor_ns","mono_anchor_ns","expiry_wall_ns")) and all(h(b[k]) for k in ("tool_receipt_sha256","trust_sha256")))
    need(type(x["modules"])is list and len(x["modules"])==len(NAMES));out={}
    for name,r in zip(NAMES,x["modules"]):
        need(type(r)is dict and set(r)=={"name","bytes","sha256","b64"} and r["name"]==name and r["sha256"]==pins[name] and h(pins[name]) and type(r["bytes"])is int and 0<r["bytes"]<=65536 and type(r["b64"])is str)
        v=base64.b64decode(r["b64"],validate=True);need(base64.b64encode(v).decode()==r["b64"] and len(v)==r["bytes"] and sha(v)==pins[name]);out[name]=v
    need(sum(map(len,out.values()))<=256*1024);return g,b,out
def main(argv):
    need(ACTUAL_GATE_SHA is not None and ACTUAL_BUNDLE_SHA is not None and ACTUAL_SOURCE_PINS is not None and type(argv)is list and len(argv)==11 and argv[:2]==[ACTUAL_BUNDLE_SHA,ACTUAL_GATE_SHA])
    need(all(re.fullmatch(r"[1-9][0-9]*",v) for v in argv[2:]) and os.geteuid()==os.getuid()==0 and sys.version_info[:2]==(3,12) and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode)
    need(set(os.environ)=={"PATH","LANG","LC_ALL","HOME"} and os.environ["PATH"]=="/usr/bin:/bin" and os.environ["LANG"]==os.environ["LC_ALL"]=="C" and os.environ["HOME"]=="/nonexistent")
    raw=sys.stdin.buffer.read(384*1024+1);g,b,mods=inspect_bundle(raw,*argv[:2],ACTUAL_SOURCE_PINS)
    for n in NAMES:
        need(n not in sys.modules);m=types.ModuleType(n);m.__file__="<observer-pinned:"+n+">";sys.modules[n]=m;exec(compile(mods[n],m.__file__,"exec"),m.__dict__)
    p=sys.modules["observer_protocol"];pm=sys.modules["pid_cgroup_policy"];pf=sys.modules["pidfd_observation"];cp=sys.modules["cgroup_parent"];oc=sys.modules["observer_cli"];ow=sys.modules["observer_worker"];proc=sys.modules["native_child"].proc
    nums=list(map(int,argv[2:]));control=p.attach(nums[0],tuple(nums[1:3]));role=p.attach(nums[3],tuple(nums[4:6]));cgfd=nums[6];s=os.fstat(cgfd);need((s.st_dev,s.st_ino)==tuple(nums[7:9]));ci=cp.ident(cgfd)
    scope=g["scope_sha256"];nonce=g["nonce"];end=g["outer_deadline_ns"]
    p.send(control,dict(scope=scope,nonce=nonce,status="OBSERVER_READY"),end)
    x,_=p.receive(control,end);need(type(x)is dict and set(x)=={"scope","nonce","status","pid","start","root_baseline_sha256"} and x["scope"]==scope and x["nonce"]==nonce and x["status"]=="BIND_CONTROLLER" and type(x["pid"])is int and x["pid"]>0 and type(x["start"])is int and x["start"]>0 and h(x["root_baseline_sha256"]))
    pid=x["pid"];start=x["start"];need(pm.stat_start(proc("/proc/"+str(pid)+"/stat",4096),pid)==start and pm.unified(proc("/proc/"+str(pid)+"/cgroup",1024))==oc.controller_path(nonce))
    fd=os.pidfd_open(pid,0)
    try:
        need(pf.fdinfo_pid(proc("/proc/self/fdinfo/"+str(fd),1024))==pid and not pf.poll_exited(fd))
        baseline_sha=x["root_baseline_sha256"];obs=ow.Observer(g,pid,start,fd,cgfd,b["wall_anchor_ns"],b["mono_anchor_ns"],b["expiry_wall_ns"],b["tool_receipt_sha256"],b["trust_sha256"],baseline_sha)
        p.send(control,dict(scope=scope,nonce=nonce,status="CONTROLLER_BOUND",root_baseline_sha256=baseline_sha),end)
        obs.serve(role)
        x,_=p.receive(control,end)
        need(type(x)is dict and set(x)=={"scope","nonce","status","terminal_sha256","closure"} and x["scope"]==scope and x["nonce"]==nonce and x["status"]=="VERIFY_CONTROLLER_TERMINAL" and h(x["terminal_sha256"]))
        c=x["closure"];need(type(c)is dict and type(c.get("exit"))is int and c["exit"]==0 and all(c.get(k) is True for k in ("stdin_closed","stdout_eof","stderr_eof","owned_reaped","pidfd_exit")))
        obs.guard(end,0,alive=False);need(pf.poll_exited(fd) and cp.ident(cgfd)==ci and cp.events(cp.node(cgfd,"cgroup.events",1024))=={b"populated":0,b"frozen":0} and cp.node(cgfd,"cgroup.procs",65536)==b"");cp.no_children(cgfd)
        need(obs.role=="READER" and obs.step==8 and obs.pids is None and [z["role"] for z in obs.completed_roles]==["WRITER","READER"] and obs.completed_roles[0]["cid_sha256"]!=obs.completed_roles[1]["cid_sha256"] and len(obs.host_views)==3 and "ROOT_POST" in obs.intents)
        obs.guard(end,0,alive=False)
        result=dict(scope=scope,nonce=nonce,status="OUTER_CONTROLLER_CGROUP_EMPTY",controller_terminal_sha256=x["terminal_sha256"],observer_namespace=list(obs.ns),role_count=len(obs.completed_roles),role_receipts=obs.completed_roles,host_view_sha256=obs.host_views)
        p.send(control,result,end);sys.stdout.buffer.write(canon(result));sys.stdout.buffer.flush()
    finally:os.close(fd);role.close();control.close();os.close(cgfd)
if __name__=="__main__":
    try:main(sys.argv[1:])
    except Exception:sys.stdout.buffer.write(b'{"authority":false,"status":"HOLD_OBSERVER_NO_RETRY"}\n');raise SystemExit(2)
