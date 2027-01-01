"""Public exact version metadata only. Inactive without a separately finalized gate."""
import datetime,hashlib,http.client,json,os,pathlib,re,signal,ssl,stat,subprocess,sys,tempfile,time
BASE=pathlib.Path(__file__).resolve().parent
REPO="RasPatrick55-dev/JBRAVO_Screener"
BRANCH="refs/heads/codex/pipeline-coordinated-index-log-shortlist-r001-once-20270101"
IMAGE="20261129.29.1"
SCOPE_SHA="cc43345ed2cc3115a541aa706b8801493aa7c9016fa34628667790616e533e12"
PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a"
FILES={"metadata_gate.py","FIRST_WAVE.json","run_wave.py","index_filter.py","projection.py","shortlist.py"}
CAP=1048576; INDEX_CAP=8388608; TOTAL=134217728; BATCH=420; ATTEMPT=15; COUNT=98; PARALLEL=4; OUTPUT_CAP=92160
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
    need(gate["scope"]=="PUBLIC_COORDINATED_INDEX_LOG_SHORTLIST_ONLY" and gate["scope_sha256"]==SCOPE_SHA and gate["parent"]==PARENT and gate["runner_image_version"]==IMAGE,"GATE_SCOPE")
    need(gate["raw_artifact"] is False and gate["typed_artifact"] is False and gate["public_audience"]=="PUBLIC_BOUNDED_LOG_SHORTLIST_ONLY","AUDIENCE")
    need(type(gate["run_attempt"]) is int and gate["run_attempt"]==1 and all(hashpin(gate[k]) for k in ("owner_receipt_sha256","independent_review_sha256","source_sha256")),"GATE_RECEIPTS")
    a,e=gate["approval_unix"],gate["expiry_unix"];now=int(time.time())
    need(type(a) is int and type(e) is int and 0<e-a<=900 and a<=now<e and (worker or e-now>=BATCH),"GATE_TIME")
    m=strict(read(BASE/"SOURCE_MANIFEST.json",16384,gate["source_sha256"]))
    need(m["schema"]=="PUBLIC_COORDINATED_INDEX_LOG_SOURCE_R001" and type(m["files"]) is list and len(m["files"])==len(FILES),"MANIFEST")
    seen=set();blobs={}
    for row in m["files"]:
        name=row["path"];need(name in FILES and name not in seen and hashpin(row["sha256"]),"MANIFEST_PATH")
        b=read(BASE/name,500000,row["sha256"]);need(type(row["bytes"]) is int and row["bytes"]==len(b),"MANIFEST_SIZE")
        blobs[name]=b;seen.add(name)
    need(seen==FILES and sha(blobs["FIRST_WAVE.json"])==SCOPE_SHA,"SCOPE")
    # Compile trusted exact validator bytes, not untrusted registry input.
    ns={"__name__":"pinned_validator"}
    exec(compile(blobs["metadata_gate.py"],"metadata_gate.py","exec"),ns)
    idx={"__name__":"verified_index"};proj={"__name__":"verified_projection"};short={"__name__":"verified_shortlist"}
    exec(compile(blobs["index_filter.py"],"index_filter.py","exec"),idx)
    exec(compile(blobs["projection.py"],"projection.py","exec"),proj)
    exec(compile(blobs["shortlist.py"],"shortlist.py","exec"),short)
    scope=ns["parse"](blobs["FIRST_WAVE.json"])
    need(scope["schema"]=="FIRST_WAVE_PUBLIC_METADATA_INDEX_PROPOSAL_R001" and scope["advisory_hold"] is True and scope["resolver_authority"] is False,"WAVE_SCOPE")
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
    need(types.count("ABBREVIATED_PACKAGE_INDEX")==90 and types.count("EXACT_VERSION_METADATA")==8,"REQUEST_SPLIT")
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
def worker(pin,root,i):
    gate,g,idx,proj,short,targets=gate_read(pin,True);_,c=context();safe_root(root)
    need(type(i) is int and 0<=i<COUNT,"ORDINAL")
    need(strict(read(root/"claim.json",4096))=={"gate_sha256":pin,"scope_sha256":SCOPE_SHA,"state":"CONSUMED_NO_RETRY"},"CLAIM")
    intent=strict(read(root/f"{i:03d}.intent.json",4096))
    need(set(intent)=={"ordinal","reserved","deadline_ns","gate_sha256"} and type(intent["ordinal"]) is int and intent["ordinal"]==i and intent["gate_sha256"]==pin,"INTENT")
    d=intent["deadline_ns"];reserved=intent["reserved"];req=targets[i]
    need(type(d) is int and time.monotonic_ns()<d and d-time.monotonic_ns()<=ATTEMPT*10**9,"DEADLINE")
    need(type(reserved) is int and 0<reserved<=(INDEX_CAP if req["kind"]=="ABBREVIATED_PACKAGE_INDEX" else CAP),"RESERVATION")
    write_new(root/f"{i:03d}.claimed",canon({"ordinal":i,"state":"CLAIMED_NO_RETRY"}))
    need(time.time()<gate["expiry_unix"],"EXPIRY")
    b=fetch_once(req,reserved,d/10**9,c)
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
    # Only bounded shortlist log projections are emitted after worker closure.
    # Raw bodies remain in the separate private temporary root.
    total=0;reserved_total=0;out_parts=[];jobs={};next_i=0;hold=False;closure=True
    try:
        while jobs or (not hold and next_i<COUNT):
            while not hold and next_i<COUNT and len(jobs)<PARALLEL:
                now=time.monotonic();remain=budget(start,now)
                if remain<=0 or time.time()>=gate["expiry_unix"]:hold=True;break
                req=targets[next_i];desired=INDEX_CAP if req["kind"]=="ABBREVIATED_PACKAGE_INDEX" else CAP
                free=TOTAL-total-reserved_total
                if free<desired:
                    if jobs:break
                    hold=True;break
                i=next_i;next_i+=1;deadline=now+remain
                write_new(root/f"{i:03d}.intent.json",canon({"ordinal":i,"reserved":desired,"deadline_ns":int(deadline*10**9),"gate_sha256":pin}))
                STATE["attempts"]+=1;reserved_total+=desired
                process=subprocess.Popen([sys.executable,"-I","-B","-S",str(BASE/"run_wave.py"),"--worker",pin,str(root),str(i)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=dict(os.environ))
                jobs[i]=(process,deadline,desired)
                need(os.getpgid(process.pid)==os.getpgrp(),"WORKER_GROUP")
            for i,(process,deadline,reserved) in list(jobs.items()):
                if process.poll() is None:
                    if time.monotonic()>=deadline:hold=True
                    continue
                del jobs[i];reserved_total-=reserved
                if process.returncode!=0 or time.monotonic()>=deadline:hold=True;continue
                ret=strict(read(root/f"{i:03d}.returned.json",4096));body=read(root/f"{i:03d}.body",reserved)
                need(ret=={"ordinal":i,"bytes":len(body),"sha256":sha(body),"status":"HTTP_200_TYPED_SOURCE"},"WORKER_RECEIPT")
                total+=len(body);STATE["last_observed"]={"ordinal":i,"bytes":len(body),"sha256":sha(body)}
                row,details=projection_record(i,body,targets[i],g,idx,proj,short)
                local=canon({"ordinal":i,"summary":row,"details":details})
                need(len(local)<=131072,"LOCAL_PROJECTION_CAP")
                write_new(root/f"{i:03d}.receipt.json",local)
                out_parts.append((i,row,details))
            if hold:break
            if jobs:time.sleep(0.01)
    except BaseException:hold=True
    finally:
        for i,(process,deadline,reserved) in jobs.items():
            try:
                if process.poll() is None:process.kill()
                process.wait(timeout=1)
            except BaseException:closure=False
    STATE["accepted_body_bytes"]=total;STATE["observed_count"]=len(out_parts);STATE["unmatched_count"]=COUNT-len(out_parts);STATE["closure"]="WORKERS_REAPED" if closure else "UNKNOWN"
    need(closure,"CLOSURE_UNKNOWN")
    STATE["status"]="SHORTLIST_WAVE_OBSERVED_ADVISORY_HOLD" if not hold and len(out_parts)==COUNT else "PARTIAL_SHORTLIST_WAVE_HOLD_NO_RETRY"
    lines,summary=short["assemble"](out_parts,idx)
    STATE["log_projection"]=summary
    STATE["typed_artifact"]=False
    if summary["status"]=="ESSENTIAL_LOG_CAP_HOLD":STATE["status"]="ESSENTIAL_LOG_CAP_HOLD"
    # No upload or raw body log. Exact bounded terminal and lines only.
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
        except BaseException:raise SystemExit(2)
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
        raise SystemExit(0 if STATE["status"]=="SHORTLIST_WAVE_OBSERVED_ADVISORY_HOLD" else 2)
