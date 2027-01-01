"""Public exact version metadata only. Inactive without a separately finalized gate."""
import datetime,hashlib,http.client,json,os,pathlib,re,signal,ssl,stat,subprocess,sys,tempfile,time
BASE=pathlib.Path(__file__).resolve().parent
REPO="RasPatrick55-dev/JBRAVO_Screener"
BRANCH="refs/heads/codex/pipeline-public-new-version-frontier-r001-once-20270101"
IMAGE="20261129.29.1"
SCOPE_SHA="e09249723800dbdfc2c9cdac89abba5836a32c7f02ceedc7b2ca1ef15483a1b0"
PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a"
FILES={"metadata_gate.py","TARGETS.json","run_public.py"}
CAP=1048576; TOTAL=11534336; BATCH=180; ATTEMPT=15; COUNT=11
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
    keys={"scope","scope_sha256","source_sha256","owner_receipt_sha256","independent_review_sha256","approval_unix","expiry_unix","parent","runner_image_version","run_attempt","public_audience","raw_artifact"}
    need(type(gate) is dict and set(gate)==keys,"GATE_SCHEMA")
    need(gate["scope"]=="PUBLIC_NEW_VERSION_FRONTIER_ONLY" and gate["scope_sha256"]==SCOPE_SHA and gate["parent"]==PARENT and gate["runner_image_version"]==IMAGE,"GATE_SCOPE")
    need(gate["raw_artifact"] is False and gate["public_audience"]=="PUBLIC_TYPED_ALLOWLIST_AND_HASHES_ONLY","AUDIENCE")
    need(type(gate["run_attempt"]) is int and gate["run_attempt"]==1 and all(hashpin(gate[k]) for k in ("owner_receipt_sha256","independent_review_sha256","source_sha256")),"GATE_RECEIPTS")
    a,e=gate["approval_unix"],gate["expiry_unix"];now=int(time.time())
    need(type(a) is int and type(e) is int and 0<e-a<=900 and a<=now<e and (worker or e-now>=BATCH),"GATE_TIME")
    m=strict(read(BASE/"SOURCE_MANIFEST.json",16384,gate["source_sha256"]))
    need(m["schema"]=="PUBLIC_NEW_VERSION_FRONTIER_SOURCE_R001" and type(m["files"]) is list and len(m["files"])==len(FILES),"MANIFEST")
    seen=set();blobs={}
    for row in m["files"]:
        name=row["path"];need(name in FILES and name not in seen and hashpin(row["sha256"]),"MANIFEST_PATH")
        b=read(BASE/name,500000,row["sha256"]);need(type(row["bytes"]) is int and row["bytes"]==len(b),"MANIFEST_SIZE")
        blobs[name]=b;seen.add(name)
    need(seen==FILES and sha(blobs["TARGETS.json"])==SCOPE_SHA,"SCOPE")
    # Compile trusted exact validator bytes, not untrusted registry input.
    ns={"__name__":"pinned_validator"}
    exec(compile(blobs["metadata_gate.py"],"metadata_gate.py","exec"),ns)
    scope=ns["parse"](blobs["TARGETS.json"])
    need(scope["schema"]=="NEW_VERSION_FRONTIER_R001" and scope["advisory_hold"] is True and scope["resolver_authority"] is False,"FRONTIER_SCOPE")
    targets=scope["targets"]
    need(type(targets) is list and len(targets)==COUNT and len({(x["name"],x["version"]) for x in targets})==COUNT,"FRONTIER_COUNT")
    for x in targets:
        need(set(x)=={"name","version","endpoint","url","expected_integrity","basis"} and x["expected_integrity"]=="UNSET_NEW_METADATA" and x["basis"] in ("EXACT_VITEST_DECLARED_SIBLING","PRIOR_REVIEWED_ADVISORY_FLOOR"),"TARGET_SCHEMA")
        ns["name_version"](x["name"],x["version"])
        need(x["endpoint"]==ns["endpoint"](x["name"],x["version"]) and x["url"]==ns["expected_tarball"](x["name"],x["version"]),"TARGET_ENDPOINT")
    return gate,ns,targets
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
def fetch_once(ident,remaining,deadline,ns,c):
    need(type(remaining) is int and 0<remaining<=TOTAL,"REMAINING")
    ep=ns["endpoint"](ident["name"],ident["version"]);need(ep==ident["endpoint"],"ENDPOINT")
    seconds=min(ATTEMPT,deadline-time.monotonic());need(seconds>0,"DEADLINE")
    conn=http.client.HTTPSConnection("registry.npmjs.org",443,context=c,timeout=seconds)
    try:
        conn.request("GET",ep,headers={"Accept":"application/json","Accept-Encoding":"identity","Connection":"close","User-Agent":"public-exact-metadata-review/1"})
        r=conn.getresponse();need(r.status==200,"HTTP_STATUS")
        cl=ns["validate_framing"](r.headers,r.chunked,remaining)
        b=ns["read_body"](r,remaining,deadline)
        need(cl is None or len(b)==cl,"LENGTH")
        return b
    finally:conn.close()
def worker(pin,root,i):
    gate,ns,coords=gate_read(pin,True);_,c=context();safe_root(root)
    need(type(i) is int and 0<=i<COUNT,"ORDINAL")
    need(strict(read(root/"claim.json",4096))=={"gate_sha256":pin,"scope_sha256":SCOPE_SHA,"state":"CONSUMED_NO_RETRY"},"CLAIM")
    # Parent's fsynced explicit intent is the admission for this sole GET.
    intent=strict(read(root/f"{i:03d}.intent.json",4096))
    need(set(intent)=={"ordinal","remaining","deadline_ns","gate_sha256"} and type(intent["ordinal"]) is int and intent["ordinal"]==i and intent["gate_sha256"]==pin,"INTENT")
    d=intent["deadline_ns"];need(type(d) is int and time.monotonic_ns()<d and d-time.monotonic_ns()<=ATTEMPT*10**9,"INTENT_DEADLINE")
    # Exclusive child claim prevents same-lane duplication even if invoked twice.
    write_new(root/f"{i:03d}.claimed",canon({"ordinal":i,"state":"CLAIMED_NO_RETRY"}))
    need(time.time()<gate["expiry_unix"],"EXPIRY")
    b=fetch_once(coords[i],intent["remaining"],d/10**9,ns,c)
    write_new(root/f"{i:03d}.body",b)
    write_new(root/f"{i:03d}.returned.json",canon({"ordinal":i,"bytes":len(b),"sha256":sha(b),"status":"HTTP_200_JSON_IDENTITY"}))
# Public output is a strict dependency metadata allowlist, never arbitrary provider text.
RANGE_TOKEN=re.compile(r"(?:[<>]=?|=|~|\^)?(?:[xX*]|[0-9]+(?:\.(?:[0-9]+|[xX*])){0,2}(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?)\Z")
def public_range(value):
    # Deliberately conservative ordinary range grammar; not semver evaluation.
    if type(value) is not str or not 0<len(value)<=256 or value.strip()!=value:return False
    for clause in value.split("||"):
        tokens=clause.strip().split()
        if not tokens:return False
        if "-" in tokens:
            if len(tokens)!=3 or tokens[1]!="-" or not RANGE_TOKEN.fullmatch(tokens[0]) or not RANGE_TOKEN.fullmatch(tokens[2]):return False
        elif not all(RANGE_TOKEN.fullmatch(token) for token in tokens):return False
    return True
PLATFORM=re.compile(r"!?[a-z0-9][a-z0-9_-]{0,31}\Z")
def project_candidate(i,raw,ident,ns):
    o=ns["parse"](raw)
    need(o.get("name")==ident["name"] and o.get("version")==ident["version"],"IDENTITY")
    d=o.get("dist");need(type(d) is dict and d.get("tarball")==ident["url"]==ns["expected_tarball"](ident["name"],ident["version"]),"DIST_URL")
    ns["sri_check"](d.get("integrity"))
    public={"ordinal":i,"name":ident["name"],"version":ident["version"],"body_bytes":len(raw),"body_sha256":sha(raw),"dist_tarball":ident["url"],"dist_integrity":d["integrity"],"dist_integrity_prior":"UNSET_NEW_METADATA","advisory_hold":True,"resolver_authority":False}
    for key in ("dependencies","optionalDependencies","peerDependencies"):
        if key not in o:public[key]=None;continue
        m=o[key];ns["typed_map"](key,m);need(len(m)<=512,"RELATIONSHIP_CAP")
        need(all(ns["NAME"].fullmatch(n) and len(n)<=214 and public_range(v) for n,v in m.items()),"RELATIONSHIP_VALUE")
        public[key]=m
    if "peerDependenciesMeta" in o:
        m=o["peerDependenciesMeta"];ns["typed_map"]("peerDependenciesMeta",m)
        need(len(m)<=512 and all(ns["NAME"].fullmatch(n) and n in (public["peerDependencies"] or {}) for n in m),"PEER_META_KEY")
        public["peerDependenciesMeta"]=m
    else:public["peerDependenciesMeta"]=None
    if "engines" in o:
        m=o["engines"];ns["typed_map"]("engines",m)
        need(set(m)<={"node","npm","yarn","pnpm","bun"} and all(public_range(v) for v in m.values()),"ENGINE_VALUE")
        public["engines"]=m
    else:public["engines"]=None
    for key in ("os","cpu","libc"):
        if key not in o:public[key]=None;continue
        v=o[key];need(type(v) is list and len(v)<=64 and len(set(v))==len(v) and all(type(x) is str and PLATFORM.fullmatch(x) for x in v),"PLATFORM_TYPE")
        public[key]=v
    public["platform_eligible"]=ns["platform_eligible"](o)
    # Mark flags, not untrusted raw scripts, bundle lists or deprecation messages.
    bundle=False
    for key in ns["BUNDLE"]:
        if key in o:
            v=o[key];need(type(v) in (bool,list,dict,str),"BUNDLE_TYPE")
            bundle |= v is not False and v!=[]
    public["bundle_or_shrinkwrap_review"]=bundle
    if "scripts" in o:ns["typed_map"]("scripts",o["scripts"])
    public["scripts_present"]=bool(o.get("scripts"))
    if "deprecated" in o:need(type(o["deprecated"]) is str,"DEPRECATED_TYPE")
    public["deprecated"]=bool(o.get("deprecated"))
    public["native_or_config_review"]=any(k in o for k in ("gypfile","binary","installConfig","config","workspaces","directories","_hasInstallScript","hasInstallScript","bin"))
    need(len(canon(public))<=16384,"PROJECTION_CAP")
    return public
def budget(start,now):return max(0,min(ATTEMPT,BATCH-(now-start)))
def supervisor(pin):
    start=time.monotonic();gate,ns,coords=gate_read(pin);runtime,_=context();STATE["runtime"]=runtime
    need(len(coords)==COUNT,"COUNT")
    root=pathlib.Path(tempfile.mkdtemp(prefix="jbravo-public-meta-",dir="/tmp"));safe_root(root)
    write_new(root/"claim.json",canon({"gate_sha256":pin,"scope_sha256":SCOPE_SHA,"state":"CONSUMED_NO_RETRY"}))
    total=0
    try:
        for i,ident in enumerate(coords):
            now=time.monotonic();remain=budget(start,now)
            if remain<=0 or total>=TOTAL or time.time()>=gate["expiry_unix"]:break
            deadline=now+remain
            write_new(root/f"{i:03d}.intent.json",canon({"ordinal":i,"remaining":TOTAL-total,"deadline_ns":int(deadline*10**9),"gate_sha256":pin}))
            STATE["attempts"]+=1
            # No shell, worker stays in outer timeout's process group; no descendants in
            # worker code. Per-worker direct kill/reap; outer GNU timeout whole group.
            p=subprocess.Popen([sys.executable,"-I","-B","-S",str(BASE/"run_public.py"),"--worker",pin,str(root),str(i)],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,env=dict(os.environ))
            try:p.wait(timeout=max(0,deadline-time.monotonic()))
            except BaseException:
                if p.poll() is None:p.kill()
                try:p.wait(timeout=1)
                except BaseException:STATE["closure"]="UNKNOWN";raise
                STATE["closure"]="WORKER_REAPED_AFTER_KILL";break
            need(time.monotonic()<deadline and p.returncode==0,"WORKER_HOLD")
            ret=strict(read(root/f"{i:03d}.returned.json",4096));b=read(root/f"{i:03d}.body",min(CAP,TOTAL-total))
            need(ret=={"ordinal":i,"bytes":len(b),"sha256":sha(b),"status":"HTTP_200_JSON_IDENTITY"},"WORKER_RECEIPT")
            total+=len(b)
            STATE["last_observed"]={"ordinal":i,"body_bytes":len(b),"body_sha256":sha(b)}
            rec=project_candidate(i,b,ident,ns);write_new(root/f"{i:03d}.receipt.json",canon(rec));STATE["records"].append(rec)
    except BaseException:
        STATE["status"]="HOLD_NO_RETRY"
    STATE["accepted_body_bytes"]=total
    if len(STATE["records"])==COUNT:STATE["status"]="NEW_VERSION_METADATA_OBSERVED_ADVISORY_HOLD"
    STATE["unmatched_count"]=COUNT-len(STATE["records"])
    STATE["record_sha256"]=sha(canon(STATE["records"]))
    write_new(root/"terminal.json",canon(STATE))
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
            supervisor(sys.argv[1])
        except BaseException:STATE["status"]="HOLD_NO_RETRY"
        # No exception text, body, or external values in logs. Terminal cap.
        out=canon(STATE)
        if len(out)>262144:
            STATE["status"]="HOLD_NO_RETRY"
            out=canon({"status":"HOLD_NO_RETRY","reason":"OUTPUT_CAP","authority":False})
        print(out.decode("ascii"))
        raise SystemExit(0 if STATE["status"]=="NEW_VERSION_METADATA_OBSERVED_ADVISORY_HOLD" and len(out)<=262144 else 2)
