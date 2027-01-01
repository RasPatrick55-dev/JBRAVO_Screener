"""Public exact version metadata only. Inactive without a separately finalized gate."""
import datetime,hashlib,http.client,json,os,pathlib,re,signal,ssl,stat,subprocess,sys,tempfile,time
BASE=pathlib.Path(__file__).resolve().parent
REPO="RasPatrick55-dev/JBRAVO_Screener"
BRANCH="refs/heads/codex/pipeline-coordinated-index-log-closure26-r001-once-20270101"
IMAGE="20261129.29.1"
SCOPE_SHA="e46838644bc4b07d120547a29f557d0e42d6a69ada69282e6381ca0efb698457"
ORDER=tuple(range(26))
PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a"
FILES={"metadata_gate.py","NEXT_WAVE.json","run_wave.py","index_filter.py","projection.py","shortlist.py"}
CAP=1048576; INDEX_CAP=8388608; TOTAL=134217728; BATCH=420; ATTEMPT=15; COUNT=26; PARALLEL=4; OUTPUT_CAP=92160
STATE={"status":"HOLD_NO_RETRY","authority":False,"advisory_hold":True,"resolver_authority":False,"raw_publication":False,"scope_sha256":SCOPE_SHA,"attempts":0,"records":[]}
def need(ok,why="HOLD"):
    if not ok: raise ValueError(why)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(o):return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def read(path,cap,digest=None):
    need(hasattr(os,"O_NOFOLLOW") and path.resolve()==path,"PLATFORM_OR_PATH")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        s=os.fstat(fd);need(stat.S_ISREG(s.st_mode) and s.st_nlink==1 and 0<s.st_size<=cap,"FILE")
        b=bytearray()
        while len(b)<=cap:
            chunk=os.read(fd,min(65536,cap-len(b)+1))
            if not chunk:break
            b.extend(chunk)
        t=os.fstat(fd);k=lambda z:(z.st_dev,z.st_ino,z.st_size,z.st_mtime_ns,z.st_ctime_ns)
        need(len(b)==s.st_size and k(s)==k(t)==k(os.lstat(path)),"FILE_DRIFT")
        if digest is not None:need(sha(b)==digest,"FILE_PIN")
        return bytes(b)
    finally:os.close(fd)
def syncdir(p):
    fd=os.open(p,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(fd)
    finally:os.close(fd)
def write_new(p,b):
    fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:f.write(b);f.flush();os.fsync(f.fileno())
    syncdir(p.parent)
def strict(b):
    def pairs(p):
        d={}
        for k,v in p:need(k not in d,"DUPLICATE");d[k]=v
        return d
    def fail(c):raise ValueError("NONFINITE")
    return json.loads(b,object_pairs_hook=pairs,parse_constant=fail)
def hashpin(s):return type(s) is str and re.fullmatch(r"[0-9a-f]{64}",s) is not None
def gate_read(pin,worker=False):
    need(hashpin(pin),"GATE_PIN")
    gate=strict(read(BASE/"APPROVED_SCOPE.json",16384,pin))
    keys={"scope","scope_sha256","source_sha256","owner_receipt_sha256","independent_review_sha256","approval_unix","expiry_unix","parent","runner_image_version","run_attempt","public_audience","raw_artifact","typed_artifact"}
    need(type(gate) is dict and set(gate)==keys,"GATE_SCHEMA")
    need(gate["scope"]=="PUBLIC_COORDINATED_INDEX_LOG_CLOSURE26_ONLY" and gate["scope_sha256"]==SCOPE_SHA and gate["parent"]==PARENT and gate["runner_image_version"]==IMAGE,"GATE_SCOPE")
    need(gate["raw_artifact"] is False and gate["typed_artifact"] is False and gate["public_audience"]=="PUBLIC_BOUNDED_LOG_SHORTLIST_ONLY","AUDIENCE")
    need(type(gate["run_attempt"]) is int and gate["run_attempt"]==1 and all(hashpin(gate[k]) for k in ("owner_receipt_sha256","independent_review_sha256","source_sha256")),"GATE_RECEIPTS")
    a,e=gate["approval_unix"],gate["expiry_unix"];now=int(time.time())
    need(type(a) is int and type(e) is int and 0<e-a<=900 and a<=now<e and (worker or e-now>=BATCH),"GATE_TIME")
    m=strict(read(BASE/"SOURCE_MANIFEST.json",16384,gate["source_sha256"]))
    need(m["schema"]=="PUBLIC_COORDINATED_INDEX_LOG_CLOSURE26_SOURCE_R001" and type(m["files"]) is list and len(m["files"])==len(FILES),"MANIFEST")
    seen=set();blobs={}
    for row in m["files"]:
        name=row["path"];need(name in FILES and name not in seen and hashpin(row["sha256"]),"MANIFEST_PATH")
        b=read(BASE/name,500000,row["sha256"]);need(type(row["bytes"]) is int and row["bytes"]==len(b),"MANIFEST_SIZE")
        blobs[name]=b;seen.add(name)
    need(seen==FILES and sha(blobs["NEXT_WAVE.json"])==SCOPE_SHA,"SCOPE")
    # Compile trusted exact validator bytes, not untrusted registry input.
    ns={"__name__":"pinned_validator"}
    exec(compile(blobs["metadata_gate.py"],"metadata_gate.py","exec"),ns)
    idx={"__name__":"verified_index"};proj={"__name__":"verified_projection"};short={"__name__":"verified_shortlist"}
    exec(compile(blobs["index_filter.py"],"index_filter.py","exec"),idx)
    exec(compile(blobs["projection.py"],"projection.py","exec"),proj)
    exec(compile(blobs["shortlist.py"],"shortlist.py","exec"),short)
    scope=ns["parse"](blobs["NEXT_WAVE.json"])
    need(scope["schema"]=="CLOSURE26_PUBLIC_METADATA_WAVE_R001" and scope["advisory_hold"] is True and scope["resolver_authority"] is False,"WAVE_SCOPE")
    targets=scope["requests"];need(type(targets) is list and len(targets)==COUNT and len({x["name"] for x in targets})==COUNT,"WAVE_COUNT")
    from urllib.parse import quote
    types=[]
    for x in targets:
        n=x["name"];need(type(n) is str and ns["NAME"].fullmatch(n),"NAME")
        if x["kind"]=="ABBREVIATED_PACKAGE_INDEX":
            need(x["endpoint"]=="/"+quote(n,safe="") and x["accept"]=="application/vnd.npm.install-v1+json","INDEX_PATH")
            for e in x["incoming"]:idx["compile_range"](e["range"])
        elif x["kind"]=="EXACT_VERSION_METADATA":
            need(x["endpoint"]==ns["endpoint"](n,x["version"]) and x["accept"]=="application/json","EXACT_PATH")
        else:raise ValueError("REQUEST_KIND")
        types.append(x["kind"])
    need(types.count("ABBREVIATED_PACKAGE_INDEX")==24 and types.count("EXACT_VERSION_METADATA")==2,"REQUEST_SPLIT")
    verify_partition(scope,targets)
    return gate,ns,idx,proj,short,targets
CA_DIRECT="/etc/ssl/certs/ca-certificates.crt"
CA_ALIAS="/usr/lib/ssl/cert.pem"
def ca_route(raw,resolved):
    need(type(raw) is str and type(resolved) is str and raw in (CA_DIRECT,CA_ALIAS) and resolved==CA_DIRECT,"CA_ROUTE")
    return "MANAGED_ALIAS" if raw==CA_ALIAS else "MANAGED_DIRECT"
def ca_readback(raw):
    need(type(raw) is str and raw in (CA_DIRECT,CA_ALIAS),"CA_ROUTE")
    source=pathlib.Path(raw);target=pathlib.Path(CA_DIRECT)
    route=ca_route(raw,str(source.resolve(strict=True)))
    for parent in set(source.parents)|set(target.parents):
        st=parent.lstat()
        need(stat.S_ISDIR(st.st_mode) and st.st_uid==0 and not(st.st_mode&0o022),"CA_PARENT_CUSTODY")
    source_st=source.lstat()
    if route=="MANAGED_ALIAS":
        need(stat.S_ISLNK(source_st.st_mode) and source_st.st_uid==0,"CA_ALIAS_OWNER")
        # Require a direct lexical link to the sole managed target, not an
        # arbitrary intermediate alias that merely resolves there.
        link=os.readlink(source)
        need(os.path.normpath(os.path.join(str(source.parent),link))==CA_DIRECT,"CA_ALIAS_TARGET")
    else:
        need(stat.S_ISREG(source_st.st_mode),"CA_DIRECT_FILE")
    st=target.lstat()
    need(stat.S_ISREG(st.st_mode) and st.st_uid==0 and not(st.st_mode&0o022) and 0<st.st_size<=4*CAP,"CA_CUSTODY")
    raw_bytes=read(target,4*CAP)
    key=lambda z:(z.st_dev,z.st_ino,z.st_size,z.st_mtime_ns,z.st_ctime_ns,z.st_uid,z.st_mode)
    need(key(st)==key(target.lstat()) and key(source_st)==key(source.lstat()) and str(source.resolve(strict=True))==CA_DIRECT,"CA_DRIFT")
    return {"ca_sha256":sha(raw_bytes),"ca_route":route}
def context():
    expected={"PATH":"/usr/bin:/bin","LANG":"C.UTF-8"}
    for k,v in expected.items():need(os.environ.get(k)==v,"ENV")
    need(set(os.environ)<=set(expected)|{"GITHUB_REPOSITORY","GITHUB_REF","GITHUB_EVENT_NAME","GITHUB_RUN_ATTEMPT","GITHUB_SHA","GITHUB_ACTIONS","RUNNER_OS","ImageOS","ImageVersion"},"ENV_EXTRA")
    need(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_REF")==BRANCH and os.environ.get("GITHUB_EVENT_NAME")=="push" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1" and os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux" and os.environ.get("ImageOS")=="ubuntu24" and os.environ.get("ImageVersion")==IMAGE and re.fullmatch(r"[0-9a-f]{40}",os.environ.get("GITHUB_SHA","")) is not None,"RUNNER")
    need(sys.flags.isolated==1 and sys.flags.no_site==1 and sys.dont_write_bytecode,"PYTHON_FLAGS")
    exe=pathlib.Path(sys.executable).resolve()
    need(str(exe).startswith("/usr/bin/python3.") and sys.version_info[:2]==(3,12),"PYTHON_VERSION")
    # Standard provider-root trust boundary, not full immutable runtime attestation.
    for p in (pathlib.Path("/usr"),pathlib.Path("/usr/bin"),exe,pathlib.Path("/usr/lib"),pathlib.Path("/etc/ssl/certs")):
        s=p.stat();need(s.st_uid==0 and not(s.st_mode&0o022),"SYSTEM_PATH")
    need(os.geteuid()!=0,"UNPRIVILEGED")
    paths=ssl.get_default_verify_paths()
    ca=ca_readback(paths.cafile)
    c=ssl.create_default_context();need(c.verify_mode==ssl.CERT_REQUIRED and c.check_hostname and not c.keylog_filename and bool(c.get_ca_certs()),"TLS")
    need(ssl.get_default_verify_paths().cafile==paths.cafile and ca_readback(paths.cafile)==ca,"CA_DRIFT")
    actual={"python_version":".".join(map(str,sys.version_info[:3])),"python_sha256":sha(read(exe,16*CAP)),**ca,"ca_count":len(c.get_ca_certs()),"provider_runtime_full_attestation":"UNKNOWN"}
    need(actual["python_version"]=="3.12.3" and actual["python_sha256"]=="e50d468e8b0adfb05733f5b87b3cff34829c4a8c1aea50c865aa8bdfe4bb150f" and actual["ca_route"]=="MANAGED_ALIAS" and actual["ca_sha256"]=="e05a523d99de77c6b1f2c7b7c3af502c8378f29e6e8484358ec55f96b0972ad6" and actual["ca_count"]==120,"PRIOR_RUNTIME_PIN")
    return actual,c
def safe_root(root):
    need(root.is_absolute() and root.parent==pathlib.Path("/tmp") and re.fullmatch(r"jbravo-public-meta-[A-Za-z0-9_]+",root.name) and root.resolve()==root,"ROOT")
    st=root.stat();need(st.st_uid==os.geteuid() and stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode)==0o700,"ROOT_CUSTODY")
def fetch_once(req,reserved,deadline,c):
    need(type(reserved) is int and 0<reserved<=INDEX_CAP,"RESERVATION")
    seconds=min(ATTEMPT,deadline-time.monotonic());need(seconds>0,"DEADLINE")
    conn=http.client.HTTPSConnection("registry.npmjs.org",443,context=c,timeout=seconds)
    try:
        conn.request("GET",req["endpoint"],headers={"Accept":req["accept"],"Accept-Encoding":"identity","Connection":"close","User-Agent":"public-coordinated-metadata-wave/1"})
        r=conn.getresponse();need(r.status==200,"HTTP_STATUS")
        def one(k):
            z=r.headers.get_all(k,[]);need(len(z)<=1,"DUP_HEADER");return z[0] if z else None
        ct=one("Content-Type");enc=one("Content-Encoding");cl=one("Content-Length");te=one("Transfer-Encoding")
        need(type(ct) is str and ct.split(";")[0].strip().lower()==req["accept"] and (enc is None or enc.lower()=="identity"),"MEDIA_ENCODING")
        need(not (cl is not None and te is not None),"AMBIGUOUS_FRAMING")
        if te is not None:need(te.lower()=="chunked" and r.chunked is True,"FRAMING")
        else:need(r.chunked is False and type(cl) is str and re.fullmatch(r"[0-9]{1,10}",cl) and int(cl)<=reserved,"LENGTH")
        body=bytearray()
        while True:
            need(time.monotonic()<deadline,"DEADLINE")
            chunk=r.read(min(65536,reserved-len(body)+1))
            if not chunk:break
            need(len(body)+len(chunk)<=reserved,"BODY_CAP");body.extend(chunk)
        need(bool(body) and time.monotonic()<deadline and (cl is None or len(body)==int(cl)),"BODY_TERMINAL")
        return bytes(body)
    finally:conn.close()
# Exact finite reason codes; never serialize exceptions or arbitrary values.
SAFE_CODES=frozenset("BODY_CAP JSON_INVALID KEY NONFINITE JSON_COMPLEXITY OBJECT_COUNT ARRAY_COUNT STRING OBJECT INDEX_IDENTITY RANGE_COUNT RANGE_TYPE RANGE_SUBSET VERSION_TYPE VERSION_GRAMMAR VERSION_NUMBER PRERELEASE_NUMERIC VERSION_IDENTITY SHORTLIST_CAP NAME VERSION IDENTITY DIST MAP RELATIONSHIP_TYPE MAP_TYPE MAP_KEY MAP_VALUE PEER_META_TYPE PEER_META PEER_META_COUNT PEER_META_NAME PEER_META_ORPHAN DEBUG_BODY_PIN EXACT_TARGET EXACT_DIST_IDENTITY EXACT_PARENT_INTEGRITY EXACT_PARENT_DEPENDENCY_DRIFT EXACT_PEER_REQUIRED EXACT_PEER_RANGE EXACT_NATIVE_PLATFORM EXACT_NATIVE_LIBC ENGINES ENGINE_TYPE PLATFORM PLATFORM_TYPE SHRINKWRAP_TYPE INSTALL_SCRIPT_TYPE BUNDLE_TYPE DEPRECATED_TYPE VERSION_PROJECTION_CAP DUPLICATE_KEY OBJECT_CAP STRING_CAP_OR_SURROGATE JSON_TYPE OBJECT_REQUIRED".split())
WORKER_CODES=frozenset("GATE_PIN GATE_SCHEMA GATE_SCOPE AUDIENCE GATE_RECEIPTS GATE_TIME MANIFEST MANIFEST_PATH MANIFEST_SIZE SCOPE WAVE_SCOPE WAVE_COUNT NAME INDEX_PATH EXACT_PATH REQUEST_KIND REQUEST_SPLIT REMAINDER_PARTITION ENV ENV_EXTRA RUNNER PYTHON_FLAGS PYTHON_VERSION SYSTEM_PATH UNPRIVILEGED CA_ROUTE CA_PARENT_CUSTODY CA_ALIAS_OWNER CA_ALIAS_TARGET CA_DIRECT_FILE CA_CUSTODY CA_DRIFT TLS PRIOR_RUNTIME_PIN ROOT ROOT_CUSTODY ORDINAL CLAIM INTENT DEADLINE RESERVATION EXPIRY HTTP_STATUS DUP_HEADER MEDIA_ENCODING AMBIGUOUS_FRAMING FRAMING LENGTH BODY_CAP BODY_TERMINAL PLATFORM_OR_PATH FILE FILE_DRIFT FILE_PIN DUPLICATE NONFINITE".split())
def verify_partition(p,targets):
    need(p["request_count"]==26 and p["index_count"]==24 and p["exact_count"]==2 and p["new_names"]==23 and p["new_range_existing_names"]==1,"REMAINDER_PARTITION")
    need(len(targets)==26 and all(x["version_selection"]=="UNSET" for x in targets),"REMAINDER_PARTITION")
    need(sum(x["disposition"]=="NEW_UNOBSERVED_NAME" for x in targets)==23 and {x["name"] for x in targets if x["disposition"]=="MISSING_COMPATIBLE_VERSION_FROM_OBSERVED_SHORTLIST"}=={"react-is"},"REMAINDER_PARTITION")
    need(all(1<=len({e["range"] for e in x["incoming"]})<=3 for x in targets if x["kind"]=="ABBREVIATED_PACKAGE_INDEX"),"REMAINDER_PARTITION")
    need([(x["name"],x["version"]) for x in targets if x["kind"]=="EXACT_VERSION_METADATA"]==[("update-browserslist-db","1.4.1"),("@esbuild/linux-x64","0.28.2")],"REMAINDER_PARTITION")
def reason(exc,classes,codes):
    if type(exc) in classes and len(exc.args)==1 and type(exc.args[0]) is str and exc.args[0] in codes:return exc.args[0]
    return "UNEXPECTED"
def rejection(exc,g,idx):
    code=reason(exc,(g["Hold"],idx["Hold"]),SAFE_CODES)
    return None if code=="UNEXPECTED" else code
def diagnostic(i,stage,code,body=None):
    need(type(i) is int and i in ORDER,"ORDINAL")
    allowed={"WORKER": {"UNEXPECTED","EXIT2_NO_TYPED_RECEIPT","EXIT_OTHER","TIMEOUT","CANCELLED_OR_UNOBSERVED"},**{x:WORKER_CODES|{"UNEXPECTED"} for x in ("WORKER_PREFLIGHT","WORKER_TRANSPORT","WORKER_PERSIST")},"PROJECTION":SAFE_CODES|{"UNEXPECTED"},"PARENT":{"UNEXPECTED","LOCAL_PROJECTION_CAP","WORKER_RECEIPT","INTENT_OR_SPAWN_UNKNOWN","DEADLINE_OR_BUDGET"}}
    need(stage in allowed and code in allowed[stage],"DIAGNOSTIC_CODE")
    r={"failure":[stage,code],"s":[]}
    if body is not None:
        need(type(body) is bytes and 0<len(body)<=INDEX_CAP,"BODY_CAP")
        r.update(b=len(body),h=sha(body))
    return (i,r,{})
WORKER_STAGE="WORKER_PREFLIGHT"
def worker(pin,root,i):
    global WORKER_STAGE
    gate,g,idx,proj,short,targets=gate_read(pin,True);_,c=context();safe_root(root)
    need(type(i) is int and i in ORDER,"ORDINAL")
    need(strict(read(root/"claim.json",4096))=={"gate_sha256":pin,"scope_sha256":SCOPE_SHA,"state":"CONSUMED_NO_RETRY"},"CLAIM")
    intent=strict(read(root/f"{i:03d}.intent.json",4096))
    need(set(intent)=={"ordinal","reserved","deadline_ns","gate_sha256"} and type(intent["ordinal"]) is int and intent["ordinal"]==i and intent["gate_sha256"]==pin,"INTENT")
    d=intent["deadline_ns"];reserved=intent["reserved"];req=targets[i]
    need(type(d) is int and time.monotonic_ns()<d and d-time.monotonic_ns()<=ATTEMPT*10**9,"DEADLINE")
    need(type(reserved) is int and 0<reserved<=(INDEX_CAP if req["kind"]=="ABBREVIATED_PACKAGE_INDEX" else CAP),"RESERVATION")
    write_new(root/f"{i:03d}.claimed",canon({"ordinal":i,"state":"CLAIMED_NO_RETRY"}))
    need(time.time()<gate["expiry_unix"],"EXPIRY")
    WORKER_STAGE="WORKER_TRANSPORT"
    b=fetch_once(req,reserved,d/10**9,c)
    WORKER_STAGE="WORKER_PERSIST"
    write_new(root/f"{i:03d}.body",b)
    write_new(root/f"{i:03d}.returned.json",canon({"ordinal":i,"bytes":len(b),"sha256":sha(b),"status":"HTTP_200_TYPED_SOURCE"}))
def projection_record(i,body,req,g,idx,proj,short):
    if req["kind"]=="ABBREVIATED_PACKAGE_INDEX":
        row,details=short["shortlist_index"](body,req,idx,g,proj)
    else:row,details=short["shortlist_exact"](body,req,g,idx,proj)
    return row,details
def budget(start,now):return max(0,min(ATTEMPT,BATCH-(now-start)))
def supervisor(pin):
    start=time.monotonic();gate,g,idx,proj,short,targets=gate_read(pin);runtime,_=context();STATE["runtime"]=runtime
    root=pathlib.Path(tempfile.mkdtemp(prefix="jbravo-public-meta-",dir="/tmp"));safe_root(root)
    write_new(root/"claim.json",canon({"gate_sha256":pin,"scope_sha256":SCOPE_SHA,"state":"CONSUMED_NO_RETRY"}))
    total=0;reserved_total=0;out_parts=[];jobs={};next_pos=0;hold=False;closure=True
    admitted=[];reported=set();safe_rejected=[];completed=[];current=None;known_body=None;parent_code=None
    def record(part):
        i=part[0];need(i in admitted and i not in reported,"DIAGNOSTIC_ORDINAL")
        out_parts.append(part);reported.add(i)
    def record_failure(i,stage,code,body=None):
        record(diagnostic(i,stage,code,body))
    try:
        while jobs or (not hold and next_pos<len(ORDER)):
            while not hold and next_pos<len(ORDER) and len(jobs)<PARALLEL:
                now=time.monotonic();remain=budget(start,now)
                if remain<=0 or time.time()>=gate["expiry_unix"]:hold=True;parent_code="DEADLINE_OR_BUDGET";break
                req=targets[ORDER[next_pos]];desired=INDEX_CAP if req["kind"]=="ABBREVIATED_PACKAGE_INDEX" else CAP
                free=TOTAL-total-reserved_total
                if free<desired:
                    if jobs:break
                    hold=True;parent_code="DEADLINE_OR_BUDGET";break
                i=ORDER[next_pos];next_pos+=1;deadline=now+remain
                current=i;known_body=None;parent_code="INTENT_OR_SPAWN_UNKNOWN"
                admitted.append(i);STATE["attempts"]+=1
                write_new(root/f"{i:03d}.intent.json",canon({"ordinal":i,"reserved":desired,"deadline_ns":int(deadline*10**9),"gate_sha256":pin}))
                reserved_total+=desired
                process=subprocess.Popen([sys.executable,"-I","-B","-S",str(BASE/"run_wave.py"),"--worker",pin,str(root),str(i)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=dict(os.environ))
                jobs[i]=(process,deadline,desired)
                need(os.getpgid(process.pid)==os.getpgrp(),"WORKER_GROUP")
                current=None;parent_code=None
            for i,(process,deadline,reserved) in list(jobs.items()):
                if process.poll() is None:
                    if time.monotonic()>=deadline:
                        hold=True;record_failure(i,"WORKER","TIMEOUT");break
                    continue
                del jobs[i];reserved_total-=reserved
                current=i;known_body=None;parent_code="WORKER_RECEIPT"
                if time.monotonic()>=deadline:
                    hold=True;record_failure(i,"WORKER","TIMEOUT");break
                if process.returncode!=0:
                    code="EXIT_OTHER";stage="WORKER"
                    if process.returncode==2:
                        code="EXIT2_NO_TYPED_RECEIPT"
                        try:
                            er=strict(read(root/f"{i:03d}.error.json",4096))
                            if type(er) is dict and set(er)=={"ordinal","code","stage"} and type(er["ordinal"]) is int and er["ordinal"]==i and type(er["code"]) is str and er["code"] in WORKER_CODES|{"UNEXPECTED"} and er["stage"] in ("WORKER_PREFLIGHT","WORKER_TRANSPORT","WORKER_PERSIST"):code=er["code"];stage=er["stage"]
                        except Exception:pass
                    hold=True;record_failure(i,stage,code);break
                ret=strict(read(root/f"{i:03d}.returned.json",4096));body=read(root/f"{i:03d}.body",reserved)
                need(ret=={"ordinal":i,"bytes":len(body),"sha256":sha(body),"status":"HTTP_200_TYPED_SOURCE"},"WORKER_RECEIPT")
                total+=len(body);known_body=body
                STATE["last_observed"]={"ordinal":i,"bytes":len(body),"sha256":sha(body)}
                parent_code="UNEXPECTED"
                try:row,details=projection_record(i,body,targets[i],g,idx,proj,short)
                except Exception as exc:
                    code=rejection(exc,g,idx)
                    if code is None:
                        hold=True;record_failure(i,"PROJECTION","UNEXPECTED",body);break
                    # Definitive completed worker + verified raw body, typed refusal.
                    # No assertion about rejected contents; no reattempt or relaxed acceptance.
                    part=diagnostic(i,"PROJECTION",code,body)
                    write_new(root/f"{i:03d}.receipt.json",canon({"ordinal":i,"summary":part[1],"details":{}}))
                    record(part);safe_rejected.append(i);current=None;known_body=None;parent_code=None
                    continue
                local=canon({"ordinal":i,"summary":row,"details":details})
                parent_code="LOCAL_PROJECTION_CAP";need(len(local)<=131072,"LOCAL_PROJECTION_CAP")
                parent_code="UNEXPECTED"
                write_new(root/f"{i:03d}.receipt.json",local)
                record((i,row,details));completed.append(i)
                current=None;known_body=None;parent_code=None
            if hold:break
            if jobs:time.sleep(0.01)
    except BaseException:
        hold=True
        if current is not None and current not in reported:
            record_failure(current,"PARENT",parent_code or "UNEXPECTED",known_body)
    finally:
        for i,(process,deadline,reserved) in jobs.items():
            try:
                if process.poll() is None:process.kill()
                process.wait(timeout=1)
            except BaseException:closure=False
        for i in admitted:
            if i not in reported:record_failure(i,"WORKER","CANCELLED_OR_UNOBSERVED")
    STATE.update(accepted_body_bytes=total,observed_count=len(completed),unmatched_count=len(ORDER)-len(completed),closure="WORKERS_REAPED" if closure else "UNKNOWN",safe_projection_refusals=len(safe_rejected),completed_ordinals=sorted(completed),safe_refusal_ordinals=sorted(safe_rejected),attempted_ordinals=admitted,never_attempted_ordinals=list(ORDER[next_pos:]),parent_stop_reason=parent_code if parent_code in {"DEADLINE_OR_BUDGET","INTENT_OR_SPAWN_UNKNOWN","WORKER_RECEIPT","LOCAL_PROJECTION_CAP","UNEXPECTED"} else None,historical_completed=172,historical_debug_refused=True,rooted75_rows_sha256="884a1e7884b6daa3f2ed4e65047139f960895090bd0735cb87f3121860d03561",prior30_rows_sha256="31f0ae4b8db044c924fbecdee4ae8bcfed5a75f9c05db4e73b45abac02626ee0",remainder64_rows_sha256="1bddee4fa7259f2c3b8c371c6dca8dfe32afcf1880c7783b78dd21ef6b919739",four_rows_sha256="03a2d79f549b16df61b9b87c610c67a089abb7bf6bf2b17232314fef0ee7636f")
    need(closure,"CLOSURE_UNKNOWN")
    STATE["status"]="CLOSURE26_OBSERVED_ADVISORY_HOLD" if not hold and len(completed)==len(ORDER) else "CLOSURE26_PARTIAL_HOLD_NO_RETRY"
    lines,summary=short["assemble"](out_parts,idx)
    STATE["log_projection"]=summary
    STATE["typed_artifact"]=False
    if summary["status"]=="ESSENTIAL_LOG_CAP_HOLD":STATE["status"]="ESSENTIAL_LOG_CAP_HOLD"
    terminal=canon(STATE)+b"\n"
    need(sum(map(len,lines))+len(terminal)<=OUTPUT_CAP and len(terminal)<=2048,"TERMINAL_CAP")
    write_new(root/"terminal.json",canon(STATE))
    return lines,terminal
if __name__=="__main__":
    # Source-only review folder has no APPROVED_SCOPE.json; no active gate.
    if len(sys.argv)==5 and sys.argv[1]=="--worker":
        try:
            need(re.fullmatch(r"(?:0|[1-9][0-9]{0,2})",sys.argv[4]) is not None,"ORDINAL")
            worker(sys.argv[2],pathlib.Path(sys.argv[3]),int(sys.argv[4]))
        except BaseException as exc:
            # A failure receipt is optional; absent or malformed always unsafe.
            try:
                i=int(sys.argv[4]);root=pathlib.Path(sys.argv[3]);safe_root(root)
                need(i in ORDER,"ORDINAL")
                write_new(root/f"{i:03d}.error.json",canon({"ordinal":i,"code":reason(exc,(ValueError,),WORKER_CODES),"stage":WORKER_STAGE}))
            except BaseException:pass
            raise SystemExit(2)
    else:
        try:
            need(len(sys.argv)==2,"ARGS")
            lines,terminal=supervisor(sys.argv[1])
        except BaseException:
            STATE["status"]="HOLD_NO_RETRY";lines=[];terminal=canon(STATE)+b"\n"
        if sum(map(len,lines))+len(terminal)>OUTPUT_CAP or len(terminal)>2048:
            lines=[];STATE["status"]="HOLD_NO_RETRY";terminal=canon({"status":"HOLD_NO_RETRY","reason":"PUBLIC_LOG_CAP","authority":False})+b"\n"
        for line in lines:print(line.decode("ascii").rstrip("\n"))
        print(terminal.decode("ascii").rstrip("\n"))
        raise SystemExit(0 if STATE["status"]=="CLOSURE26_OBSERVED_ADVISORY_HOLD" else 2)
