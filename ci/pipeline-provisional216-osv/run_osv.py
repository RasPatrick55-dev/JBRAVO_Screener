"""One fixed public OSV batch. Inactive without fresh exact approved local gate."""
import datetime,hashlib,http.client,json,os,pathlib,re,signal,ssl,stat,subprocess,sys,time
BASE=pathlib.Path(__file__).resolve().parent
QUERY_SHA="7d8eb297d19044ca0ed578e84ce2f54d23c50ea92c1a887e8f8f95acf7b5642e"
VALIDATOR_SHA="8111b8659b490188a2700e190db4df997133787c9e1a2d1f616b3fb895e0ad69"
HOST="api.osv.dev";PATH="/v1/querybatch";CAP=2097152;SOCKET=20;WALL=60;LOG_CAP=92160
REPO="RasPatrick55-dev/JBRAVO_Screener";BRANCH="refs/heads/codex/pipeline-provisional216-osv-once-20270101";PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a";IMAGE="20261129.29.1"
PYTHON_SHA="e50d468e8b0adfb05733f5b87b3cff34829c4a8c1aea50c865aa8bdfe4bb150f";CA_SHA="e05a523d99de77c6b1f2c7b7c3af502c8378f29e6e8484358ec55f96b0972ad6"
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(o):return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def pin(s):return type(s) is str and re.fullmatch("[0-9a-f]{64}",s) is not None
def read(p,cap,expected=None):
    need(p.resolve()==p,"PATH")
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        st=os.fstat(fd);need(stat.S_ISREG(st.st_mode) and st.st_nlink==1 and 0<st.st_size<=cap,"FILE")
        data=bytearray()
        while len(data)<=cap:
            z=os.read(fd,min(65536,cap+1-len(data)))
            if not z:break
            data.extend(z)
        s=os.fstat(fd);key=lambda x:(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns)
        need(len(data)==st.st_size and key(st)==key(s)==key(p.lstat()),"FILE_DRIFT")
        need(expected is None or sha(data)==expected,"FILE_PIN")
        return bytes(data)
    finally:os.close(fd)
def strict(b):
    def pairs(p):
        d={}
        for k,v in p:need(k not in d,"GATE_DUP");d[k]=v
        return d
    def deny(x):raise Hold("GATE_NUMBER")
    return json.loads(b,object_pairs_hook=pairs,parse_constant=deny,parse_float=deny)
def write_new(p,b):
    fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    with os.fdopen(fd,"wb") as f:f.write(b);f.flush();os.fsync(f.fileno())
    d=os.open(p.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
    try:os.fsync(d)
    finally:os.close(d)
def validator():
    b=read(BASE/"strict_receipt.py",65536,VALIDATOR_SHA);ns={"__name__":"pinned_validator"}
    exec(compile(b,"strict_receipt.py","exec"),ns);return ns
def gate(pin_value,worker=False):
    need(sys.platform=="linux" and hasattr(os,"O_NOFOLLOW") and sys.flags.isolated==1 and sys.flags.no_site==1 and sys.dont_write_bytecode and os.geteuid()!=0,"RUNTIME")
    need(pin(pin_value),"GATE_PIN")
    need(BASE.name=="source" and BASE.parent.parent==pathlib.Path("/tmp") and re.fullmatch("jbravo-public-osv-[A-Za-z0-9_]+",BASE.parent.name) and BASE.resolve()==BASE,"ROOT")
    for x in (BASE,BASE.parent):
        root=x.lstat();need(root.st_uid==os.geteuid() and stat.S_ISDIR(root.st_mode) and stat.S_IMODE(root.st_mode)==0o700,"ROOT_CUSTODY")
    allowed={"PATH","LANG","GITHUB_REPOSITORY","GITHUB_REF","GITHUB_EVENT_NAME","GITHUB_RUN_ATTEMPT","GITHUB_SHA","GITHUB_ACTIONS","RUNNER_OS","ImageOS","ImageVersion"}
    need(set(os.environ)<=allowed and os.environ.get("PATH")=="/usr/bin:/bin" and os.environ.get("LANG")=="C.UTF-8","ENV")
    need(os.environ.get("GITHUB_REPOSITORY")==REPO and os.environ.get("GITHUB_REF")==BRANCH and os.environ.get("GITHUB_EVENT_NAME")=="push" and os.environ.get("GITHUB_RUN_ATTEMPT")=="1" and os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux" and os.environ.get("ImageOS")=="ubuntu24" and os.environ.get("ImageVersion")==IMAGE and re.fullmatch("[0-9a-f]{40}",os.environ.get("GITHUB_SHA","")),"RUNNER")
    o=strict(read(BASE/"APPROVED_SCOPE.json",8192,pin_value))
    need(type(o) is dict and set(o)=={"schema","query_sha256","validator_sha256","adapter_sha256","owner_receipt_sha256","review_receipt_sha256","approval_unix","expiry_unix","parent","runner_image_version","python_sha256","ca_sha256","ca_route"},"GATE_SCHEMA")
    need(o["schema"]=="OSV216_ONE_PUBLIC_BATCH_R001" and o["query_sha256"]==QUERY_SHA and o["validator_sha256"]==VALIDATOR_SHA and o["parent"]==PARENT and o["runner_image_version"]==IMAGE,"GATE_SCOPE")
    need(all(pin(o[k]) for k in ("adapter_sha256","owner_receipt_sha256","review_receipt_sha256","python_sha256","ca_sha256")),"GATE_HASH")
    read(BASE/"run_osv.py",65536,o["adapter_sha256"])
    a,e=o["approval_unix"],o["expiry_unix"];now=int(time.time())
    need(type(a) is int and type(e) is int and 0<e-a<=900 and a<=now<e and (worker or e-now>=WALL+5),"GATE_TIME")
    exe=pathlib.Path(sys.executable).resolve()
    need(str(exe).startswith("/usr/bin/python3.") and sys.version_info[:3]==(3,12,3) and o["python_sha256"]==PYTHON_SHA and o["ca_sha256"]==CA_SHA,"RUNTIME_PIN")
    for x in (pathlib.Path("/usr"),pathlib.Path("/usr/bin"),exe):
        st=x.stat();need(st.st_uid==0 and not(st.st_mode&0o022),"SYSTEM_PATH")
    read(exe,32*1024*1024,PYTHON_SHA)
    need(o["ca_route"]=="MANAGED_ALIAS","CA_ROUTE")
    return o
def tls_context(g):
    need(not any(os.environ.get(k) for k in ("SSLKEYLOGFILE","SSL_CERT_DIR","SSL_CERT_FILE")),"TLS_ENV")
    p=ssl.get_default_verify_paths();need(p.cafile=="/usr/lib/ssl/cert.pem" and g["ca_route"]=="MANAGED_ALIAS","CA_ROUTE")
    source=pathlib.Path(p.cafile);ca=pathlib.Path("/etc/ssl/certs/ca-certificates.crt")
    need(source.resolve(strict=True)==ca,"CA_ROUTE")
    for parent in set(source.parents)|set(ca.parents):
        st=parent.lstat();need(stat.S_ISDIR(st.st_mode) and st.st_uid==0 and not(st.st_mode&0o022),"CA_PARENT")
    st=source.lstat();need(stat.S_ISLNK(st.st_mode) and st.st_uid==0 and os.path.normpath(os.path.join(str(source.parent),os.readlink(source)))==str(ca),"CA_ALIAS")
    t=ca.lstat();need(stat.S_ISREG(t.st_mode) and t.st_uid==0 and not(t.st_mode&0o022),"CA_TARGET")
    raw=read(ca,8*1024*1024,CA_SHA)
    ctx=ssl.create_default_context()
    need(ctx.verify_mode==ssl.CERT_REQUIRED and ctx.check_hostname and not ctx.keylog_filename and len(ctx.get_ca_certs())==120,"TLS_VERIFY")
    need(ssl.get_default_verify_paths().cafile==p.cafile and source.resolve(strict=True)==ca and sha(read(ca,8*1024*1024))==sha(raw),"CA_DRIFT")
    return ctx
def fetch_once(body,ctx,deadline,connection_factory=None):
    need(type(body) is bytes and len(body)==15907 and sha(body)==QUERY_SHA,"QUERY_PIN")
    remaining=min(SOCKET,deadline-time.monotonic());need(remaining>0,"DEADLINE")
    # http.client direct connection; no proxy discovery, authentication, redirect or fallback.
    factory=http.client.HTTPSConnection if connection_factory is None else connection_factory
    conn=factory(HOST,443,context=ctx,timeout=remaining)
    try:
        conn.request("POST",PATH,body=body,headers={"Content-Type":"application/json","Accept":"application/json","Accept-Encoding":"identity","Connection":"close","User-Agent":"public-npm-provisional-advisory-review/1"})
        r=conn.getresponse();need(r.status==200,"HTTP_STATUS")
        def one(k):
            x=r.headers.get_all(k,[]);need(len(x)<=1,"DUP_HEADER");return x[0] if x else None
        ct=one("Content-Type");ce=one("Content-Encoding");cl=one("Content-Length");te=one("Transfer-Encoding")
        need(type(ct) is str and ct.split(";")[0].strip().lower()=="application/json" and (ce is None or ce.lower()=="identity"),"MEDIA_ENCODING")
        need(not(cl is not None and te is not None),"AMBIGUOUS_FRAMING")
        if te is not None:need(te.lower()=="chunked" and r.chunked is True,"FRAMING")
        else:need(r.chunked is False and type(cl) is str and re.fullmatch("[0-9]{1,10}",cl) and int(cl)<=CAP,"LENGTH")
        # HTTPResponse.read() may treat a truncated zero chunk/trailer as EOF.
        # Read its underlying already-header-parsed stream with explicit framing.
        fp=r.fp;need(fp is not None,"RESPONSE_STREAM")
        out=bytearray()
        def exact(n):
            need(time.monotonic()<deadline,"DEADLINE")
            z=fp.read(n);need(type(z) is bytes and len(z)==n,"BODY_INCOMPLETE")
            need(time.monotonic()<deadline,"DEADLINE");return z
        if te is None:
            remain=int(cl)
            while remain:
                n=min(remain,65536);out.extend(exact(n));remain-=n
        else:
            chunks=0
            while True:
                need(time.monotonic()<deadline,"DEADLINE")
                line=fp.readline(32)
                need(type(line) is bytes and re.fullmatch(rb"[0-9a-fA-F]{1,8}\r\n",line),"CHUNK_HEADER")
                size=int(line[:-2],16)
                if size==0:
                    need(exact(2)==b"\r\n","CHUNK_TERMINAL")
                    break
                chunks+=1;need(chunks<=65536,"CHUNK_COUNT")
                need(len(out)+size<=CAP,"BODY_CAP")
                remain=size
                while remain:
                    n=min(remain,65536);out.extend(exact(n));remain-=n
                need(exact(2)==b"\r\n","CHUNK_DELIMITER")
        need(bool(out) and len(out)<=CAP and time.monotonic()<deadline,"BODY_TERMINAL")
        # Request Connection: close; no trailers, extra messages or trailing octets.
        need(fp.read(1)==b"" and time.monotonic()<deadline,"BODY_TRAILING_OR_DEADLINE")
        return bytes(out)
    finally:conn.close()
def worker(pin_value,deadline_ns):
    g=gate(pin_value,True);ns=validator();body=read(BASE/"QUERY.json",15907,QUERY_SHA);ns["validate_query"](body)
    need(type(deadline_ns) is int and 0<deadline_ns-time.monotonic_ns()<=WALL*10**9,"DEADLINE")
    need(strict(read(BASE/"attempt.claim",4096))=={"gate_sha256":pin_value,"query_sha256":QUERY_SHA,"state":"CONSUMED_NO_RETRY","deadline_ns":deadline_ns,"supervisor_pid":os.getppid()} and os.getpgid(os.getpid())==os.getpgid(os.getppid()),"CLAIM")
    ctx=tls_context(g);write_new(BASE/"worker.claim",canon({"gate_sha256":pin_value,"state":"ONE_REQUEST_NO_RETRY"}))
    need(time.time()<g["expiry_unix"],"GATE_TIME")
    raw=fetch_once(body,ctx,deadline_ns/10**9)
    receipt=ns["result_projection"](raw)
    need(len(canon(receipt))<=CAP,"RECEIPT_CAP")
    print(canon(receipt).decode("ascii"))
def supervise(pin_value):
    start=time.monotonic();g=gate(pin_value);ns=validator();ns["validate_query"](read(BASE/"QUERY.json",15907,QUERY_SHA));tls_context(g)
    deadline=start+WALL
    deadline_ns=int(deadline*10**9)
    write_new(BASE/"attempt.claim",canon({"gate_sha256":pin_value,"query_sha256":QUERY_SHA,"state":"CONSUMED_NO_RETRY","deadline_ns":deadline_ns,"supervisor_pid":os.getpid()}))
    status="HOLD_UNKNOWN_NO_RETRY";closure="UNSET";p=None
    try:
        need(time.monotonic()<deadline,"DEADLINE")
        p=subprocess.Popen([sys.executable,"-I","-B","-S",str(BASE/"run_osv.py"),"--worker",pin_value,str(deadline_ns)],stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        need(os.getpgid(p.pid)==os.getpgrp(),"PROCESS_GROUP")
        try:out,_=p.communicate(timeout=max(0,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill();p.communicate(timeout=2);raise Hold("TIMEOUT") from None
        closure="DIRECT_WORKER_REAPED"
        need(p.returncode==0 and time.monotonic()<deadline and 0<len(out)<=CAP+2,"WORKER_RECEIPT")
        value=strict(out)
        need(type(value) is dict and value.get("status")=="PROVISIONAL_OSV_OBSERVED_ADVISORY_HOLD" and value.get("query_sha256")==QUERY_SHA and value.get("ordered_results")==216 and value.get("security_cleared") is False and value.get("resolver_authority") is False and value.get("raw_published") is False,"WORKER_RECEIPT")
        write_new(BASE/"observed_receipt.json",canon(value))
        status="PROVISIONAL_OSV_OBSERVED_ADVISORY_HOLD"
    except BaseException:
        if p is not None and p.poll() is None:
            try:p.kill();p.communicate(timeout=2);closure="DIRECT_WORKER_REAPED"
            except BaseException:closure="UNKNOWN"
        elif p is not None:closure="DIRECT_WORKER_REAPED"
    terminal={"status":status,"closure":closure,"query_sha256":QUERY_SHA,"attempt_consumed":True,"security_cleared":False,"retry_authorized":False,"operational_authority":False}
    receipt=None
    if status=="PROVISIONAL_OSV_OBSERVED_ADVISORY_HOLD":
        receipt=canon(value);terminal["receipt_sha256"]=sha(receipt);terminal["receipt_bytes"]=len(receipt)
        if len(receipt)+1+len(canon(terminal))+1>LOG_CAP:
            status="PUBLIC_RECEIPT_CAP_HOLD";terminal["status"]=status;receipt=None
    write_new(BASE/"terminal.json",canon(terminal))
    if receipt is not None:print(receipt.decode("ascii"))
    print(canon(terminal).decode("ascii"))
    return status=="PROVISIONAL_OSV_OBSERVED_ADVISORY_HOLD"
if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="--worker":
        try:worker(sys.argv[2],int(sys.argv[3]))
        except BaseException:raise SystemExit(2)
    else:
        try:need(len(sys.argv)==2,"ARGS");ok=supervise(sys.argv[1])
        except BaseException:print('{"status":"HOLD_NO_RETRY","security_cleared":false}');ok=False
        raise SystemExit(0 if ok else 2)
