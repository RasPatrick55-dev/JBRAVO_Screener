"""One prospective trusted managed VM fictional handoff. Gate intentionally unbound."""
import base64,hashlib,json,os,pathlib,re,stat,sys,tempfile,time,types,subprocess,selectors
SOURCE_SHA="b49b9ff2e16c9262d13ed15edc3dd2700cb234c4b2042d09115106129750b6da"
BRANCH="refs/heads/codex/pipeline-conventional-handoff-r002-once-20270101"
PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a"
SCOPE="FICTIONAL_36B_ONLY_MANAGED_SYSTEMD_LIFECYCLE_EXISTING_HOST_EXEC_POSSIBLE_BOTH_BINDS_NOEXEC_NO_CUSTOM_CGROUP_NO_HOST_MOUNT"
STATE={"status":"HOLD_NO_RETRY","authority":False,"historical_descendant_closure":"UNKNOWN","separate_host_quota":False,"selected_payloads":0,"app":False}
MODULES=("podman_start_diag_v007","sudo_verify_v010","seccomp_upstream_v015","podman_route_npm","podman_operator_npm","handoff_contract","oci_roles","managed_closure","host_shm")
CHILD=("handoff_contract.py","native_mount_policy.py","native_child_bound.py","child_loader.py")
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
def cli(argv,end,cap,diag,guard):
    """Exact child wait AND both pipe EOF; timeout/cap means no later action."""
    guard(end,2);diag.update(result="ATTEMPTED",returncode=None,stdout_bytes=None,stderr_bytes=None,eof=False)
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
            guard(end,0);need(rc==0)
            return bytes(data[0])
        finally:
            diag["stdout_bytes"]=len(data[0]);diag["stderr_bytes"]=len(data[1])
            p.stdout.close();p.stderr.close()
            # On ambiguous timeout/cap no forced cleanup/retry, subsequent phase
            # forbidden. Provider hard job bound owns disposable VM lifecycle.
def exact_cmd(route,args,end,cap,diag,guard):
    route.recheck({},end);guard(end,50 if args[0]=="start" else 2)
    out=cli(route.prefix+args,end,cap,diag,guard)
    route.recheck({},end);guard(end,0);return out
def inspect(route,cid,end,diag,guard):
    a=load(exact_cmd(route,["container","inspect",cid],end,65536,diag,guard));need(type(a)is list and len(a)==1 and a[0]["Id"]==cid);return a[0]
def final_comparisons(hosts,w,r,wp,rp,host_times):
    """Pure final predicate projection. Historical namespace numbers can be reused."""
    from handoff_contract import bind as root_check,file as file_check,view
    out={}
    def check(n,fn):
        try:out[n]=fn() is True
        except (ValueError,KeyError,TypeError,IndexError,AttributeError):out[n]=False
    def host_ok(x,action,is_empty):
        need(type(x)is dict and set(x)=={"root","file","mount_id","namespace","action","host_exec","authority"} and x["action"]==action and x["authority"] is False)
        root_check(x["root"]);need(type(x["mount_id"])is int and x["mount_id"]>0 and type(x["namespace"])is list and len(x["namespace"])==2 and all(type(i)is int and i>0 for i in x["namespace"]))
        need(x["host_exec"] in ("HOST_NOEXEC_OBSERVED","HOST_EXEC_NOT_PROHIBITED"))
        if is_empty:need(x["file"] is None)
        else:
            file_check(x["file"]);need(x["file"]["device"]==x["root"]["device"] and x["file"]["inode"]!=x["root"]["inode"])
        return True
    def role_ok(v,n):
        view(v,n);return True
    def proof_ok(x,n,v):
        need(type(x)is dict and set(x)=={"role","cid_sha256","receipt_sha256","start_ns","end_ns","closure","cli_eof","wait_exit","inspect_exit","pid","oom_killed"})
        need(x["role"]==n and hex64(x["cid_sha256"]) and hex64(x["receipt_sha256"]) and x["receipt_sha256"]==v["receipt_sha256"])
        need(type(x["start_ns"])is int and type(x["end_ns"])is int and 0<x["start_ns"]<x["end_ns"])
        c=x["closure"];need(type(c)is dict and set(c)=={"init","conmon","both_pidfd_exited","historical_descendant_closure"} and c["both_pidfd_exited"] is True and c["historical_descendant_closure"]=="UNKNOWN")
        need(all(c[k] in ("SAME_SCOPE_CURRENT_EMPTY","SCOPE_ABSENT_HISTORICAL_UNKNOWN") for k in ("init","conmon")))
        need(x["cli_eof"] is True and all(type(x[k])is int and x[k]==0 for k in ("wait_exit","inspect_exit","pid")) and x["oom_killed"] is False)
        return True
    a,aw,b,br,c=hosts
    actions=("CREATE","HOST_BEFORE_WRITE","HOST_AFTER_WRITE","HOST_BEFORE_READER","HOST_AFTER_READER")
    for x,n,empty in zip(hosts,actions,(True,True,False,False,False)):check("HOST_SCHEMA_"+n,lambda x=x,n=n,empty=empty:host_ok(x,n,empty))
    check("WRITER_VIEW",lambda:role_ok(w,"WRITER"));check("READER_VIEW",lambda:role_ok(r,"READER"))
    check("WRITER_TERMINAL",lambda:proof_ok(wp,"WRITER",w));check("READER_TERMINAL",lambda:proof_ok(rp,"READER",r))
    check("SAME_BACKING_ROOT",lambda:all(x["root"]==a["root"] for x in (aw,b,br,c,w,r)))
    check("SAME_EXACT_FILE",lambda:all(x["file"]==b["file"] for x in (br,c,w,r)))
    check("STABLE_HOST_NAMESPACE",lambda:all(x["namespace"]==a["namespace"] for x in (aw,b,br,c)))
    check("STABLE_HOST_MOUNT",lambda:all(x["mount_id"]==a["mount_id"] for x in (aw,b,br,c)))
    check("STABLE_HOST_EXEC_POLICY",lambda:all(x["host_exec"]==a["host_exec"] for x in (aw,b,br,c)))
    check("WRITER_PRIVATE_FROM_HOST",lambda:w["namespace"]!=tuple(a["namespace"]))
    check("READER_PRIVATE_FROM_HOST",lambda:r["namespace"]!=tuple(a["namespace"]))
    check("DISTINCT_ROLE_RECEIPTS",lambda:w["receipt_sha256"]!=r["receipt_sha256"])
    check("DISTINCT_CONTAINER_IDS",lambda:wp["cid_sha256"]!=rp["cid_sha256"])
    def chronology():
        need(type(host_times)is dict and set(host_times)==set(actions))
        seq=[host_times["CREATE"],host_times["HOST_BEFORE_WRITE"],(wp["start_ns"],wp["end_ns"]),host_times["HOST_AFTER_WRITE"],host_times["HOST_BEFORE_READER"],(rp["start_ns"],rp["end_ns"]),host_times["HOST_AFTER_READER"]]
        need(all(type(x)is tuple and len(x)==2 and all(type(t)is int for t in x) and 0<x[0]<x[1] for x in seq))
        return all(x[1]<=y[0] for x,y in zip(seq,seq[1:]))
    check("SEQUENTIAL_ROLE_HOST_CHRONOLOGY",chronology)
    relation="UNKNOWN"
    if out["WRITER_VIEW"] and out["READER_VIEW"]:
        relation="NUMERIC_EQUAL_REUSE_OR_UNPROVEN_HISTORICAL_RELATION" if w["namespace"]==r["namespace"] else "NUMERIC_DIFFERENT_SEQUENTIAL_OBSERVATIONS"
    return out,relation
def role(route,review,g,scope,child_gate,role_name,end,guard):
    from oci_roles import role_args,check_spec,check_before,parse_child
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
        d["phase"]="WAIT";c["wait"]={};need(exact_cmd(route,["wait",cid],end,4096,c["wait"],guard).strip()==b"0")
        d["phase"]="TERMINAL";c["terminal"]={};t=inspect(route,cid,end,c["terminal"],guard)["State"]
        need(terminal_state(t)=="EXITED_PID0" and type(t["ExitCode"])is int and t["ExitCode"]==0 and t["OOMKilled"] is False)
        d["wait_exit"]=0;d["inspect_exit"]=0;d["pid"]=0;d["oom_killed"]=False
        d["phase"]="PIDFD_CLOSURE";d["closure"]=pc.terminal(b,end,guard)
        d["phase"]="CHILD_RECEIPT";c["logs"]={};raw=exact_cmd(route,["logs",cid],end,4096,c["logs"],guard)
        v=parse_child(raw,scope,role_name,0);d["receipt_sha256"]=h(raw)
        cli_eof=all(c[k]["eof"] is True and c[k]["result"]=="RETURNED" and type(c[k]["returncode"])is int and c[k]["returncode"]==0 for k in ("create","pre","init","after_init","start","wait","terminal","logs"));need(cli_eof)
        proof=dict(role=role_name,cid_sha256=d["cid_sha256"],receipt_sha256=d["receipt_sha256"],start_ns=role_start,end_ns=time.monotonic_ns(),closure=d["closure"],cli_eof=cli_eof,wait_exit=d["wait_exit"],inspect_exit=d["inspect_exit"],pid=d["pid"],oom_killed=d["oom_killed"])
        d["terminal_proof_sha256"]=h(canon(proof));d["phase"]="PASS_MANAGED_FIXTURE_TERMINAL";return v,proof
    finally:pc.close(b)
def main():
    need(hex64(SOURCE_SHA) and len(sys.argv)==2 and hex64(sys.argv[1]));base=pathlib.Path(__file__).resolve().parent
    scope=sys.argv[1];g=load(read(base/"APPROVED_SCOPE.json",16384,scope))
    need(set(g)=={"schema","scope","nonce","source_sha256","owner_event_sha256","review_sha256","reservation_sha256","image_trust_sha256","managed_lifecycle_trust_sha256","approval_unix","expiry_unix","parent","branch","runner_image_version","run_attempt"})
    need(g["schema"]=="CONVENTIONAL_FICTIONAL_HANDOFF_OWNER_GATE_R001" and g["scope"]==SCOPE and g["source_sha256"]==SOURCE_SHA and g["parent"]==PARENT and g["branch"]==BRANCH and g["run_attempt"]==1)
    for k in ("nonce","owner_event_sha256","review_sha256","reservation_sha256","image_trust_sha256","managed_lifecycle_trust_sha256"):need(hex64(g[k]))
    need(g["runner_image_version"]=="20261129.29.1" and os.environ.get("ImageVersion")==g["runner_image_version"] and os.environ.get("ImageOS")=="ubuntu24" and os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux" and os.environ.get("GITHUB_REPOSITORY")=="RasPatrick55-dev/JBRAVO_Screener" and os.environ.get("GITHUB_REF")==BRANCH and os.environ.get("GITHUB_EVENT_NAME")=="push" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1" and os.environ.get("APPROVED_PARENT")==PARENT)
    approval,expiry=g["approval_unix"],g["expiry_unix"];w0=time.time();m0=time.monotonic();need(type(approval)is int and type(expiry)is int and expiry-approval==1200 and approval<=w0 and expiry-w0>=660)
    end=min(m0+600,m0+expiry-w0-30)
    def guard(deadline,reserve):
        w=time.time();m=time.monotonic();need(abs((w-w0)-(m-m0))<=2 and w>=w0 and m>=m0 and deadline<=end and m+reserve<=deadline and w+reserve+30<=expiry)
    STATE["phase"]="SOURCE";manifest=load(read(base/"SOURCE_MANIFEST.json",16384,SOURCE_SHA));need(manifest["schema"]=="CONVENTIONAL_HANDOFF_SOURCE_R001")
    files={};expected=set(n+".py" for n in MODULES)|set(CHILD)|{"host_shm.py","stage_review.py","seccomp-upstream-v0.57.4.json","SECCOMP-UPSTREAM-LICENSE.txt"}
    for rec in manifest["files"]:
        n=rec["path"];need(n in expected and n not in files);b=read(base/n,65536,rec["sha256"]);need(len(b)==rec["bytes"]);files[n]=b
    need(set(files)==expected)
    for n in MODULES:
        need(n not in sys.modules);m=types.ModuleType(n);m.__file__=str(base/(n+".py"));sys.modules[n]=m;exec(compile(files[n+".py"],m.__file__,"exec"),m.__dict__)
    from podman_route_npm import Route,pin,command
    from host_shm import base_probe
    STATE["phase"]="HOST_READONLY_PREFLIGHT";host_pre=base_probe(g["nonce"]);STATE["host_exec_preflight"]=host_pre[2]
    STATE["phase"]="ENGINE";guard(end,560)
    wd=pathlib.Path(tempfile.mkdtemp(prefix="jbravo-cp312-"));route=Route(wd,min(end,m0+80),STATE,files["seccomp-upstream-v0.57.4.json"]);route.admission_guard=guard
    need(route.facts["crun"]["version"]=="1.14.1-1")
    # Exact current installed Python package verification before any new helper.
    py="/usr/bin/python3.12";py_pin=pin(py);need(command(["/usr/bin/dpkg-query","-S",py],end,4096).strip()==b"python3.12-minimal: /usr/bin/python3.12" and command(["/usr/bin/dpkg","-V","python3.12-minimal"],end,8192)==b"")
    def root_helper(name,x,deadline):
        guard(deadline,5);route.recheck({},deadline);need(pin(py)==py_pin)
        source=bind(files[name],"ACTUAL_SCOPE",scope).decode("utf8");d={};STATE["host_helper_last"]={"name":name,"action":x.get("action","STAGE"),"command":d}
        raw=cli(route.sudo+[py,"-I","-B","-S","-c",source,scope,base64.b64encode(canon(x)).decode("ascii")],deadline,8192,d,guard)
        need(pin(py)==py_pin);o=load(raw);need(raw==canon(o) and o["authority"] is False);return o
    host_times={}
    def host(action,expected,deadline):
        need(action not in host_times);t=time.monotonic_ns()
        o=root_helper("host_shm.py",dict(nonce=g["nonce"],action=action,expected=expected,wall=int((expiry-30)*1e9),end=int(deadline*1e9)),deadline)
        host_times[action]=(t,time.monotonic_ns());return o
    STATE["phase"]="HOST_EMPTY";a=host("CREATE",None,min(end,time.monotonic()+15));need(a["file"] is None and a["action"]=="CREATE" and a["host_exec"]==host_pre[2] and a["mount_id"]==host_pre[0] and (os.major(a["root"]["device"]),os.minor(a["root"]["device"]))==host_pre[1])
    # No image transport until the host mount gate actually passed.
    STATE["phase"]="IMAGE";guard(end,420);route.pull(min(end,m0+250),STATE.setdefault("pull",{}));route.verify_image(min(end,m0+260))
    STATE["phase"]="REVIEW_STAGE";child={k:files[k] for k in CHILD}
    child["native_child_bound.py"]=bind(child["native_child_bound.py"],"ACTUAL_OWNER_SCOPE_SHA",scope)
    pins={k[:-3]:(len(child[k]),h(child[k])) for k in CHILD if k!="child_loader.py"}
    child["child_loader.py"]=bind(bind(child["child_loader.py"],"ACTUAL_OWNER_SCOPE_SHA",scope),"ACTUAL_MODULE_PINS",pins)
    gate=canon(dict(schema="FIXED_NEUTRAL_CHILD_SCOPE_R001",owner_scope_sha256=scope,nonce=g["nonce"],root=a["root"],roles=["WRITER","READER"],source_manifest_sha256=SOURCE_SHA));child["ROLE_SCOPE.json"]=gate;gh=h(gate)
    d=min(end,time.monotonic()+20);result=root_helper("stage_review.py",dict(parent=str(wd),files={k:base64.b64encode(v).decode("ascii") for k,v in child.items()},wall=int((expiry-30)*1e9),end=int(d*1e9)),d);need(result=={"files":{k:h(v) for k,v in child.items()},"authority":False})
    review=str(wd/"review");STATE["phase"]="HOST_BEFORE_WRITE";aw=host("HOST_BEFORE_WRITE",a,min(end,time.monotonic()+15));need(aw["file"] is None and aw["root"]==a["root"])
    STATE["phase"]="WRITER";w,wp=role(route,review,g,scope,gh,"WRITER",min(end,time.monotonic()+125),guard)
    STATE["phase"]="HOST_AFTER_WRITE";b=host("HOST_AFTER_WRITE",a,min(end,time.monotonic()+15));need(w["root"]==a["root"]==b["root"] and w["file"]==b["file"])
    STATE["phase"]="HOST_BEFORE_READER";br=host("HOST_BEFORE_READER",a,min(end,time.monotonic()+15));need(br["root"]==a["root"] and br["file"]==b["file"])
    STATE["phase"]="READER";r,rp=role(route,review,g,scope,gh,"READER",min(end,time.monotonic()+125),guard)
    STATE["phase"]="HOST_AFTER_READER";c=host("HOST_AFTER_READER",a,min(end,time.monotonic()+15))
    STATE["phase"]="FINAL_COMPARISONS"
    STATE["host_exec"]=a["host_exec"];STATE["host_receipt_sha256"]=[h(canon(x)) for x in (a,aw,b,br,c)]
    STATE["role_view_sha256"]={"WRITER":h(canon(w)),"READER":h(canon(r))}
    checks,relation=final_comparisons((a,aw,b,br,c),w,r,wp,rp,host_times)
    STATE["final_predicates"]=checks;STATE["sequential_namespace_relation"]=relation
    STATE["final_clock_verified"]=False;guard(end,2);STATE["final_clock_verified"]=True
    need(bool(checks) and all(x is True for x in checks.values()))
    STATE["phase"]="TERMINAL";STATE["status"]="FICTIONAL_HANDOFF_MANAGED_TERMINAL_PASS"
if __name__=="__main__":
    try:main()
    except Exception:print(canon(STATE).decode("ascii"),end="");raise SystemExit(2)
    print(canon(STATE).decode("ascii"),end="")
