"""One prospective trusted managed VM fictional handoff. Gate intentionally unbound."""
import base64,hashlib,json,os,pathlib,re,stat,sys,tempfile,time,types,subprocess,selectors
SOURCE_SHA="ff2592d73ff5f60ba143ad72f9c774ae5aed051a5371fcaa758eeee6bf22553f"
BRANCH="refs/heads/codex/pipeline-native-leaf-quota-neutral-r003-once-20270101"
PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a"
SCOPE="FICTIONAL_NATIVE_LEAF_ONLY_MANAGED_SYSTEMD_TWO_FRESH_QUOTA_TMPFS_NOEXEC_TWO_READER_RO_EXEC_FILE_BINDS_NO_CUSTOM_CGROUP_COOPERATIVE_HELD_FD_EXECVEAT_NO_PROC_PERMISSION_CHANGE"
STATE={"status":"HOLD_NO_RETRY","authority":False,"historical_descendant_closure":"UNKNOWN","separate_host_quota":"NOT_OBSERVED","selected_payloads":0,"app":False}
MODULES=("podman_start_diag_v007","sudo_verify_v010","seccomp_upstream_v015","podman_route_npm","podman_operator_npm","handoff_contract","quota_oci","managed_closure","quota_receipts")
CHILD=("quota_child.py",)
def need(v):
    if not v:raise ValueError("HOLD")
def h(b):return hashlib.sha256(b).hexdigest()
def hex64(s):return type(s)is str and re.fullmatch(r"[a-f0-9]{64}",s) is not None
def canon(x):return (json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False)+"\n").encode("ascii")
def load(b):
    def unique(pairs):
        d={}
        for k,v in pairs:need(k not in d);d[k]=v
        return d
    def bad(v):raise ValueError("HOLD")
    return json.loads(b,object_pairs_hook=unique,parse_constant=bad)
def read(path,cap,want=None):
    need(os.path.realpath(path)==str(path));s=os.lstat(path);need(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and 0<s.st_size<=cap)
    f=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        key=lambda q:(q.st_dev,q.st_ino,q.st_mode,q.st_uid,q.st_gid,q.st_size,q.st_nlink,q.st_mtime_ns,q.st_ctime_ns)
        need(key(s)==key(os.fstat(f)));a=bytearray()
        while True:
            c=os.read(f,min(4096,cap+1-len(a)))
            if not c:break
            a.extend(c);need(len(a)<=cap)
        b=bytes(a);need(len(b)==s.st_size and key(s)==key(os.fstat(f))==key(os.lstat(path)))
        if want is not None:need(h(b)==want)
        return b
    finally:os.close(f)
def bind(raw,marker,value):
    old=(marker+"=None").encode();need(raw.count(old)==1)
    return raw.replace(old,(marker+"="+repr(value)).encode())
def wait_observation(raw,rc):
    from quota_receipts import parse_wait
    need(type(raw)is bytes and len(raw)<=4096 and type(rc)is int)
    d={"sha256":h(raw),"bytes":len(raw),"numeric_exit":None,"shape":"CLI_NONZERO_TRANSPORT"}
    if rc==0:
        try:d["numeric_exit"]=parse_wait(raw);d["shape"]="CANONICAL_NUMERIC_EXIT"
        except ValueError:d["shape"]="MALFORMED_WAIT_OUTPUT"
    return d
def cli(argv,end,cap,diag,guard,capture_wait=False):
    """Exact child wait AND both pipe EOF; timeout/cap means no later action."""
    need(type(capture_wait)is bool);guard(end,2);diag.update(result="ATTEMPTED",returncode=None,stdout_bytes=None,stderr_bytes=None,eof=False)
    p=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,cwd="/",env={"PATH":"/usr/bin:/bin","LANG":"C","HOME":"/nonexistent"})
    data=[bytearray(),bytearray()]
    with selectors.DefaultSelector() as s:
        for i,f in enumerate((p.stdout,p.stderr)):
            os.set_blocking(f.fileno(),False);s.register(f,selectors.EVENT_READ,i)
        try:
            while s.get_map():
                guard(end,0);left=end-time.monotonic();need(left>0)
                for k,_ in s.select(min(left,.1)):
                    b=os.read(k.fileobj.fileno(),min(4096,cap+1-len(data[k.data])))
                    if b:data[k.data].extend(b);need(len(data[k.data])<=cap)
                    else:s.unregister(k.fileobj)
            diag["eof"]=True;left=end-time.monotonic();need(left>0)
            rc=p.wait(timeout=left);diag["returncode"]=rc;diag["result"]="RETURNED"
            if capture_wait:diag["wait_observation"]=wait_observation(bytes(data[0]),rc)
            # Observation is genuine wait/EOF, not postguard acceptance.
            guard(end,0);need(rc==0)
            return bytes(data[0])
        finally:
            diag["stdout_bytes"]=len(data[0]);diag["stderr_bytes"]=len(data[1])
            p.stdout.close();p.stderr.close()
            # On ambiguous timeout/cap no forced cleanup/retry, subsequent phase
            # forbidden. Provider hard job bound owns disposable VM lifecycle.
def exact_cmd(route,args,end,cap,diag,guard):
    diag["route_stage"]="PRE_RECHECK";diag["postguard_verified"]=False
    route.recheck({},end);diag["route_stage"]="PRE_GUARD";guard(end,50 if args[0]=="start" else 2)
    diag["route_stage"]="CLI";out=cli(route.prefix+args,end,cap,diag,guard,capture_wait=args[0]=="wait")
    diag["route_stage"]="POST_RECHECK";route.recheck({},end)
    diag["route_stage"]="POST_GUARD";guard(end,0);diag["postguard_verified"]=True;diag["route_stage"]="RETURNED";return out
def inspect(route,cid,end,diag,guard):
    a=load(exact_cmd(route,["container","inspect",cid],end,65536,diag,guard));need(type(a)is list and len(a)==1 and a[0]["Id"]==cid);return a[0]
def role(route,review,g,scope,child_gate,role_name,end,guard):
    from quota_oci import role_args,check_spec,check_before
    from quota_receipts import parse_child,parse_wait,parse_hold
    from podman_operator_npm import terminal_state,create_id_receipt
    import managed_closure as pc
    d={"phase":"ADMISSION","commands":{},"closure":"UNKNOWN","oci_verified":False};STATE[role_name]=d
    need(end-time.monotonic()>=100);name,args,tail=role_args(route.profile,review,g["nonce"],role_name,scope,child_gate)
    role_start=time.monotonic_ns();d["phase"]="CREATE";c=d["commands"];c["create"]={};raw=exact_cmd(route,args,end,32768,c["create"],guard);cid=create_id_receipt(raw,{});d["cid_sha256"]=h(cid.encode("ascii"))
    d["phase"]="INSPECT";c["pre"]={};x=inspect(route,cid,end,c["pre"],guard);check_before(route,x,cid,name,set())
    d["phase"]="INIT";c["init"]={};need(exact_cmd(route,["init",cid],end,32768,c["init"],guard).strip()==cid.encode())
    d["phase"]="OCI";c["after_init"]={};x=inspect(route,cid,end,c["after_init"],guard);d["spec_acquisition"]={};spec=route.spec(x,cid,end,d["spec_acquisition"])
    d["oci"]={};d["oci_policy_sha256"]=check_spec(route,spec,cid,review,g["nonce"],role_name,scope,child_gate,tail,d["oci"]);d["oci_verified"]=True
    d["phase"]="PIDFD_BIND";pc.ACTUAL_SCOPE=scope;b=pc.binding(cid,x)
    try:
        pc.check_live(b);guard(end,50)
        d["phase"]="START";c["start"]={};need(exact_cmd(route,["start",cid],end,32768,c["start"],guard).strip()==cid.encode())
        d["phase"]="WAIT";c["wait"]={};wait_raw=exact_cmd(route,["wait",cid],end,4096,c["wait"],guard)
        d["wait_stdout_sha256"]=h(wait_raw);d["wait_exit"]=parse_wait(wait_raw);need(c["wait"]["postguard_verified"] is True and c["wait"]["wait_observation"]==wait_observation(wait_raw,0))
        d["phase"]="TERMINAL";c["terminal"]={};t=inspect(route,cid,end,c["terminal"],guard)["State"]
        d["terminal_status"]=terminal_state(t)
        observed=t.get("ExitCode");d["inspect_exit"]=observed if type(observed)is int and 0<=observed<=255 else None
        d["pid"]=0 if type(t.get("Pid"))is int and t["Pid"]==0 else None
        d["oom_killed"]=t["OOMKilled"] if type(t.get("OOMKilled"))is bool else None
        need(d["terminal_status"]=="EXITED_PID0" and d["inspect_exit"] is not None and d["wait_exit"]==d["inspect_exit"] and d["pid"]==0 and d["oom_killed"] is not None)
        d["phase"]="PIDFD_CLOSURE";d["closure"]=pc.terminal(b,end,guard)
        d["phase"]="CHILD_RECEIPT";c["logs"]={};raw=exact_cmd(route,["logs",cid],end,4096,c["logs"],guard)
        d["receipt_sha256"]=h(raw);d["receipt_bytes"]=len(raw)
        if d["wait_exit"]!=0 or d["oom_killed"] is not False:
            hold=parse_hold(raw,scope,role_name,d["wait_exit"]) if c["logs"]["stderr_bytes"]==0 else None
            d["child_receipt_status"]="TYPED_HOLD_OBSERVED" if hold is not None else "UNTYPED_HOLD"
            if hold is not None:d["child_hold"]=hold
            d["phase"]="KNOWN_EXITED_CHILD_HOLD";raise ValueError("HOLD_NO_RETRY")
        need(c["logs"]["stderr_bytes"]==0);v=parse_child(raw,scope,role_name,0);d["child_receipt_status"]="PASS_OBSERVED"
        cli_eof=all(c[k]["eof"] is True and c[k]["result"]=="RETURNED" and type(c[k]["returncode"])is int and c[k]["returncode"]==0 for k in ("create","pre","init","after_init","start","wait","terminal","logs"));need(cli_eof)
        proof=dict(role=role_name,cid_sha256=d["cid_sha256"],receipt_sha256=d["receipt_sha256"],start_ns=role_start,end_ns=time.monotonic_ns(),closure=d["closure"],cli_eof=cli_eof,wait_exit=d["wait_exit"],inspect_exit=d["inspect_exit"],pid=d["pid"],oom_killed=d["oom_killed"])
        d["terminal_proof_sha256"]=h(canon(proof));d["phase"]="PASS_MANAGED_FIXTURE_TERMINAL";return v,proof
    finally:pc.close(b)
def main():
    need(hex64(SOURCE_SHA) and len(sys.argv)==2 and hex64(sys.argv[1]));base=pathlib.Path(__file__).resolve().parent
    scope=sys.argv[1];g=load(read(base/"APPROVED_SCOPE.json",16384,scope))
    need(set(g)=={"schema","scope","nonce","source_sha256","owner_event_sha256","review_sha256","reservation_sha256","image_trust_sha256","managed_lifecycle_trust_sha256","approval_unix","expiry_unix","parent","branch","runner_image_version","run_attempt"})
    need(g["schema"]=="FIXED_NATIVE_LEAF_QUOTA_OWNER_GATE_R002" and g["scope"]==SCOPE and g["source_sha256"]==SOURCE_SHA and g["parent"]==PARENT and g["branch"]==BRANCH and type(g["run_attempt"])is int and g["run_attempt"]==1)
    for k in ("nonce","owner_event_sha256","review_sha256","reservation_sha256","image_trust_sha256","managed_lifecycle_trust_sha256"):need(hex64(g[k]))
    need(g["runner_image_version"]=="20261129.29.1" and os.environ.get("ImageVersion")==g["runner_image_version"] and os.environ.get("ImageOS")=="ubuntu24" and os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux" and os.environ.get("GITHUB_REPOSITORY")=="RasPatrick55-dev/JBRAVO_Screener" and os.environ.get("GITHUB_REF")==BRANCH and os.environ.get("GITHUB_EVENT_NAME")=="push" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1" and os.environ.get("APPROVED_PARENT")==PARENT)
    approval,expiry=g["approval_unix"],g["expiry_unix"];w0=time.time();m0=time.monotonic();need(type(approval)is int and type(expiry)is int and expiry-approval==1200 and approval<=w0 and expiry-w0>=710)
    end=min(m0+650,m0+expiry-w0-30)
    def guard(deadline,reserve):
        w=time.time();m=time.monotonic();need(abs((w-w0)-(m-m0))<=2 and w>=w0 and m>=m0 and deadline<=end and m+reserve<=deadline and w+reserve+30<=expiry)
    STATE["phase"]="SOURCE";manifest=load(read(base/"SOURCE_MANIFEST.json",16384,SOURCE_SHA));need(manifest["schema"]=="NATIVE_LEAF_QUOTA_SOURCE_R001")
    files={};expected=set(n+".py" for n in MODULES)|set(CHILD)|{"quota_host.py","stage_quota_review.py","seccomp-upstream-v0.57.4.json","SECCOMP-UPSTREAM-LICENSE.txt"}
    for rec in manifest["files"]:
        n=rec["path"];need(n in expected and n not in files);b=read(base/n,65536,rec["sha256"]);need(len(b)==rec["bytes"]);files[n]=b
    need(set(files)==expected)
    for n in MODULES:
        need(n not in sys.modules);m=types.ModuleType(n);m.__file__=str(base/(n+".py"));sys.modules[n]=m;exec(compile(files[n+".py"],m.__file__,"exec"),m.__dict__)
    from podman_route_npm import Route,pin,command
    from quota_receipts import compare,host_receipt
    STATE["phase"]="ENGINE";guard(end,610)
    wd=pathlib.Path(tempfile.mkdtemp(prefix="jbravo-cp312-"));route=Route(wd,min(end,m0+80),STATE,files["seccomp-upstream-v0.57.4.json"]);route.admission_guard=guard
    need(route.facts["crun"]["version"]=="1.14.1-1")
    py="/usr/bin/python3.12";mp="/usr/bin/mount";py_pin=pin(py);mount_pin=pin(mp)
    tool_deadline=min(end,time.monotonic()+20)
    for path,pkg in ((py,"python3.12-minimal"),(mp,"mount")):
        need(command(["/usr/bin/dpkg-query","-S",path],tool_deadline,4096).strip()==(pkg+": "+path).encode() and command(["/usr/bin/dpkg","-V",pkg],tool_deadline,8192)==b"")
    need(command(["/usr/bin/dpkg-query","-W","-f=${Version}","mount"],tool_deadline,4096)==b"2.39.3-9ubuntu6.6")
    STATE["stock_mount_pin"]=mount_pin;STATE["stock_python_pin"]=py_pin
    def root_helper(name,x,deadline):
        guard(deadline,5);route.recheck({},deadline);need(pin(py)==py_pin and pin(mp)==mount_pin)
        source=bind(files[name],"ACTUAL_SCOPE",scope).decode("utf8");d={};STATE["host_helper_last"]={"name":name,"action":x.get("action",x.get("role","STAGE")),"command":d}
        raw=cli(route.sudo+[py,"-I","-B","-S","-c",source,scope,base64.b64encode(canon(x)).decode("ascii")],deadline,8192,d,guard)
        need(pin(py)==py_pin and pin(mp)==mount_pin);o=load(raw);need(raw==canon(o) and o["authority"] is False);return o
    host_times={}
    def host(action,expected,deadline):
        need(action not in host_times);t=time.monotonic_ns()
        o=root_helper("quota_host.py",dict(nonce=g["nonce"],action=action,expected=expected,wall=int((expiry-30)*1e9),end=int(deadline*1e9),mount_pin=mount_pin),deadline)
        host_times[action]=(t,time.monotonic_ns());host_receipt(o,action);return o
    STATE["phase"]="QUOTA_CREATE";a=host("CREATE",None,min(end,time.monotonic()+40));STATE["separate_host_quota"]="ACTUAL_ROOT_LIMITS_OBSERVED"
    STATE["phase"]="IMAGE";guard(end,420);route.pull(min(end,m0+280),STATE.setdefault("pull",{}));route.verify_image(min(end,m0+290))
    child=bind(files["quota_child.py"],"ACTUAL_SCOPE",scope)
    def stage(role_name,roots,expect):
        gate=canon(dict(schema="FIXED_NATIVE_LEAF_CHILD_SCOPE_R001",owner_scope_sha256=scope,nonce=g["nonce"],role=role_name,roots=roots,files=expect))
        material={"quota_child.py":child,"ROLE_SCOPE.json":gate}
        d=min(end,time.monotonic()+20);result=root_helper("stage_quota_review.py",dict(parent=str(wd),role=role_name,files={k:base64.b64encode(v).decode("ascii") for k,v in material.items()},wall=int((expiry-30)*1e9),end=int(d*1e9)),d)
        need(result=={"files":{k:h(v) for k,v in material.items()},"authority":False})
        return str(wd/("review-"+role_name.lower())),h(gate)
    STATE["phase"]="WRITER_STAGE";review,gh=stage("WRITER",a["roots"],a["files"])
    STATE["phase"]="HOST_BEFORE_WRITE";aw=host("HOST_BEFORE_WRITE",a,min(end,time.monotonic()+15))
    STATE["phase"]="WRITER";w,wp=role(route,review,g,scope,gh,"WRITER",min(end,time.monotonic()+125),guard)
    STATE["phase"]="HOST_AFTER_WRITE";b=host("HOST_AFTER_WRITE",a,min(end,time.monotonic()+15))
    from quota_receipts import same_root_contents
    need(same_root_contents(a["roots"],w["roots"]) and w["files"]==b["files"])
    STATE["phase"]="READER_STAGE";review,gh=stage("READER",a["roots"],b["files"])
    STATE["phase"]="HOST_BEFORE_READER";br=host("HOST_BEFORE_READER",a,min(end,time.monotonic()+15));need(br["files"]==b["files"])
    STATE["phase"]="READER";r,rp=role(route,review,g,scope,gh,"READER",min(end,time.monotonic()+125),guard)
    STATE["phase"]="HOST_AFTER_READER";c=host("HOST_AFTER_READER",a,min(end,time.monotonic()+15))
    STATE["phase"]="FINAL_COMPARISONS";STATE["host_receipt_sha256"]=[h(canon(x)) for x in (a,aw,b,br,c)];STATE["role_view_sha256"]={"WRITER":h(canon(w)),"READER":h(canon(r))}
    checks,relation=compare((a,aw,b,br,c),w,r,wp,rp,host_times);STATE["final_predicates"]=checks;STATE["sequential_namespace_relation"]=relation
    STATE["final_clock_verified"]=False;guard(end,2);STATE["final_clock_verified"]=True;need(bool(checks) and all(v is True for v in checks.values()))
    STATE["phase"]="TERMINAL";STATE["status"]="FICTIONAL_NATIVE_LEAF_QUOTA_PASS"
    # No cleanup command. Exact new bounded mounts are retained only until managed disposable VM destruction.
if __name__=="__main__":
    try:main()
    except Exception:print(canon(STATE).decode("ascii"),end="");raise SystemExit(2)
    print(canon(STATE).decode("ascii"),end="")
