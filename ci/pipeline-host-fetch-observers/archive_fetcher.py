"""Inert source-only raw archive wire reader; actual transport/owner gate absent."""
import base64,hashlib,json,re
from urllib.parse import urlsplit
ACTUAL_SEAL="6098a294dc88aae96366f0363084622e16bf8b434b7440ef45e8f31b83f5f949"
EXACT_SCOPE_SHA="d5f08a8265b779c4f9eb8592747d6c300c9cf70e3ab1e4b77fde234c4af8f994"
HOST="registry.npmjs.org"
COUNT=223;PER_CAP=16*1024*1024;TOTAL_CAP=256*1024*1024
HEADER_CAP=32768;CHUNK_COUNT=32768;WIRE_OVERHEAD_CAP=1024*1024
class Hold(ValueError):pass
def need(x,code):
    if not x:raise Hold(code)
def digest(x):return hashlib.sha256(x).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def sri_bytes(x):
    need(type(x) is str and x.startswith("sha512-"),"SRI")
    try:b=base64.b64decode(x[7:],validate=True)
    except Exception:raise Hold("SRI") from None
    need(len(b)==64 and base64.b64encode(b).decode()==x[7:],"SRI");return b
def target(r):
    need(type(r) is dict and set(r)=={"ordinal","name","version","url","integrity"},"TARGET")
    n=r["name"];v=r["version"]
    need(type(r["ordinal"]) is int and 0<=r["ordinal"]<COUNT and type(n) is str and len(n)<=214 and re.fullmatch(r"(?:@[a-z0-9][a-z0-9._-]*/)?[a-z0-9][a-z0-9._-]*",n) and type(v) is str and len(v)<=128 and re.fullmatch(r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:-[A-Za-z0-9.-]+)?(?:\+[A-Za-z0-9.-]+)?",v),"TARGET_ID")
    path="/"+n+"/-/"+n.split("/")[-1]+"-"+v+".tgz"
    need(r["url"]=="https://"+HOST+path,"TARGET_URL");u=urlsplit(r["url"])
    need(u.scheme=="https" and u.hostname==HOST and u.netloc==HOST and u.path==path and not u.query and not u.fragment,"TARGET_URL")
    sri_bytes(r["integrity"]);return path
def scope_check(scope,pin):
    need(type(scope) is dict and set(scope)=={"schema","source_projection_sha256","targets","count","total_cap","per_cap","authority"},"SCOPE")
    need(digest(canonical(scope))==pin and scope["schema"]=="FIXED_PUBLIC_ARCHIVE_FETCH_SCOPE_R001" and type(scope["count"]) is int and scope["count"]==COUNT and type(scope["total_cap"]) is int and scope["total_cap"]==TOTAL_CAP and type(scope["per_cap"]) is int and scope["per_cap"]==PER_CAP and scope["authority"] is False,"SCOPE_PIN")
    need(type(scope["source_projection_sha256"]) is str and re.fullmatch("[0-9a-f]{64}",scope["source_projection_sha256"]),"SCOPE")
    a=scope["targets"];need(type(a) is list and len(a)==COUNT,"COUNT")
    for i,r in enumerate(a):target(r);need(r["ordinal"]==i,"ORDINAL")
    need(len({r["url"] for r in a})==COUNT and len({(r["name"],r["version"]) for r in a})==COUNT,"DUPLICATE_TARGET")
    return a
def request(r):
    p=target(r)
    return ("GET "+p+" HTTP/1.1\r\nHost: "+HOST+"\r\nAccept: application/octet-stream, application/gzip\r\nAccept-Encoding: identity\r\nConnection: close\r\nUser-Agent: jbravo-public-fixed-archive/1\r\n\r\n").encode("ascii")
class Wire:
    """Bounded raw application-byte stream; recv(n) <=n, empty only at TLS EOF."""
    def __init__(self,recv,beat,body_cap):
        self.recv=recv;self.beat=beat;self.buf=bytearray();self.eof=False
        self.wire_bytes=0;self.limit=body_cap+HEADER_CAP+WIRE_OVERHEAD_CAP
    def fill(self,n):
        need(type(n) is int and 1<=n<=65536,"WIRE_REQUEST")
        if self.eof:return
        self.beat();requested=min(n,self.limit-self.wire_bytes+1);b=self.recv(requested)
        need(type(b) is bytes and len(b)<=requested,"WIRE_RECV")
        self.wire_bytes+=len(b);need(self.wire_bytes<=self.limit,"WIRE_CAP")
        if not b:self.eof=True
        else:self.buf.extend(b)
    def line(self,cap):
        need(type(cap) is int and 2<=cap<=8192,"LINE_CAP")
        while True:
            i=self.buf.find(b"\r\n")
            if i>=0:
                need(i+2<=cap,"LINE_CAP");b=bytes(self.buf[:i]);del self.buf[:i+2];return b
            need(not self.eof and len(self.buf)<cap,"LINE_EOF_OR_CAP")
            self.fill(min(4096,cap-len(self.buf)))
    def exact(self,n):
        need(type(n) is int and 0<=n<=65536,"READ_CAP")
        while len(self.buf)<n:
            need(not self.eof,"SHORT_BODY");self.fill(n-len(self.buf))
        b=bytes(self.buf[:n]);del self.buf[:n];return b
    def end(self):
        need(not self.buf,"TRAILING_BYTES")
        if not self.eof:self.fill(1)
        need(self.eof and not self.buf,"TRAILING_BYTES");self.beat()
def headers(w):
    line=w.line(512)
    need(re.fullmatch(rb"HTTP/1\.1 200(?: [\x20-\x7e]{0,100})?",line),"HTTP_STATUS")
    used=len(line)+2;h={};seen=set()
    while True:
        line=w.line(8192);used+=len(line)+2;need(used<=HEADER_CAP and len(seen)<=96,"HEADERS_CAP")
        if not line:break
        m=re.fullmatch(rb"([!#$%&'*+\-.^_|\x60~0-9A-Za-z]+):[ \t]*([\x20-\x7e\t]*)",line)
        need(m is not None,"HEADER_SYNTAX")
        k=m[1].lower()
        need(k not in seen,"DUP_HEADER");seen.add(k)
        # Stateless client: RFC6265 section 5.2 permits ignoring Set-Cookie.
        # Count and syntactically validate it exactly like every other field,
        # but never store its value, parse cookie state, or send a Cookie.
        # Transient input buffer memory is not claimed zeroized.
        if k==b"set-cookie":
            del m,line
            continue
        h[k]=m[2].strip(b" \t")
    for key,code in ((b"location","HEADER_LOCATION"),(b"www-authenticate","HEADER_WWW_AUTHENTICATE"),(b"proxy-authenticate","HEADER_PROXY_AUTHENTICATE"),(b"trailer","HEADER_TRAILER")):
        need(key not in h,code)
    need(h.get(b"content-encoding",b"identity").lower()==b"identity","CONTENT_ENCODING")
    typ=h.get(b"content-type",b"").lower()
    need(typ in (b"application/octet-stream",b"application/gzip",b"application/x-gzip"),"CONTENT_TYPE")
    need(h.get(b"connection",b"close").lower()==b"close","CONNECTION")
    cl=h.get(b"content-length");te=h.get(b"transfer-encoding")
    need((cl is None)!=(te is None),"FRAMING")
    if cl is not None:
        need(re.fullmatch(rb"[1-9][0-9]{0,8}",cl),"LENGTH");return "CL",int(cl)
    need(te.lower()==b"chunked","FRAMING");return "CHUNKED",None
def read_verified(r,recv,beat,write,reserved):
    """Sink bytes are tentative; no parser admission until separate closure."""
    target(r);expected=sri_bytes(r["integrity"])
    need(type(reserved) is int and 0<reserved<=PER_CAP,"RESERVATION")
    w=Wire(recv,beat,reserved);kind,length=headers(w)
    h=hashlib.sha512();s=hashlib.sha256();count=0;chunks=0
    def consume(n):
        nonlocal count
        need(type(n) is int and 0<n<=reserved-count,"BODY_CAP")
        while n:
            beat();b=w.exact(min(n,65536))
            wrote=write(b);need(type(wrote) is int and wrote==len(b),"WRITE_SHORT")
            h.update(b);s.update(b);count+=len(b);n-=len(b)
    if kind=="CL":consume(length)
    else:
        while True:
            beat();line=w.line(32);need(re.fullmatch(rb"(?:0|[1-9a-fA-F][0-9a-fA-F]{0,7})",line),"CHUNK_HEADER")
            n=int(line,16)
            if n==0:
                need(w.exact(2)==b"\r\n","CHUNK_TRAILER");break
            chunks+=1;need(chunks<=CHUNK_COUNT,"CHUNK_COUNT")
            consume(n);need(w.exact(2)==b"\r\n","CHUNK_TERMINAL")
    w.end();need(count>0 and h.digest()==expected,"ARCHIVE_SRI")
    return {"ordinal":r["ordinal"],"bytes":count,"sha256":s.hexdigest(),"integrity":r["integrity"],"framing":kind,"reserved":reserved,"wire_bytes":w.wire_bytes,"tls_application_eof":True,"payload_admitted":False}
def receipt(r,proto,readback_bytes,readback_sha256,readback_sri,run_sha,claim_sha,terminal):
    target(r)
    need(type(proto) is dict and set(proto)=={"ordinal","bytes","sha256","integrity","framing","reserved","wire_bytes","tls_application_eof","payload_admitted"},"RECEIPT_SCHEMA")
    need(type(proto["ordinal"]) is int and proto["ordinal"]==r["ordinal"] and type(proto["bytes"]) is int and type(proto["reserved"]) is int and 0<proto["bytes"]<=proto["reserved"]<=PER_CAP and proto["integrity"]==r["integrity"] and proto["framing"] in ("CL","CHUNKED") and type(proto["wire_bytes"]) is int and proto["bytes"]<proto["wire_bytes"]<=proto["bytes"]+HEADER_CAP+WIRE_OVERHEAD_CAP and proto["tls_application_eof"] is True and proto["payload_admitted"] is False,"RECEIPT_BIND")
    need(type(readback_bytes) is int and readback_bytes==proto["bytes"] and readback_sha256==proto["sha256"] and readback_sri==r["integrity"],"READBACK")
    for x in (run_sha,claim_sha,readback_sha256):need(type(x) is str and re.fullmatch("[0-9a-f]{64}",x),"RECEIPT_HASH")
    need(type(terminal) is dict and set(terminal)=={"exit","reaped","within_deadline","same_file_id","no_other_children"} and type(terminal["exit"]) is int and terminal["exit"]==0 and all(terminal[k] is True for k in ("reaped","within_deadline","same_file_id","no_other_children")),"CLOSURE")
    return {"schema":"VERIFIED_ARCHIVE_TRANSPORT_ONLY_R001","run_sha256":run_sha,"claim_sha256":claim_sha,"record":dict(r),"source":dict(proto),"readback_sha256":readback_sha256,"readback_sri":readback_sri,"closure":dict(terminal),"parser_authority":False,"production_authority":False}
def fixed_ipv4_registry_address():
    """Fixed hostname resolution only; no address cache, literal override,
    alternate hostname, second lookup, address fallback or response truncation.
    All returned IPv4 rows validated before choosing the first.
    """
    import socket,ipaddress
    try:infos=socket.getaddrinfo(HOST,443,family=socket.AF_INET,type=socket.SOCK_STREAM,proto=socket.IPPROTO_TCP)
    except socket.gaierror:raise Hold("DNS_RESOLVER_ERROR") from None
    need(type(infos)is list,"DNS_RESULT_SHAPE")
    need(bool(infos),"DNS_EMPTY")
    need(len(infos)<=64,"DNS_EXCESS_64")
    for row in infos:
        need(type(row)is tuple and len(row)==5,"DNS_RESULT_SHAPE")
        family,kind,proto,canonname,addr=row
        need(type(family) in (int,socket.AddressFamily) and family==socket.AF_INET,"DNS_NON_IPV4")
        need(type(kind) in (int,socket.SocketKind) and kind==socket.SOCK_STREAM and type(proto)is int and proto==socket.IPPROTO_TCP and type(canonname)is str and canonname=="" and type(addr)is tuple and len(addr)==2 and type(addr[0])is str and type(addr[1])is int and addr[1]==443,"DNS_RESULT_SHAPE")
        try:ip=ipaddress.IPv4Address(addr[0])
        except ipaddress.AddressValueError:raise Hold("DNS_NON_IPV4") from None
        need(str(ip)==addr[0],"DNS_NON_IPV4")
        need(ip.is_global and not any((ip.is_multicast,ip.is_reserved,ip.is_unspecified,ip.is_loopback,ip.is_link_local,ip.is_private)),"DNS_NON_GLOBAL")
    family,kind,proto,_,addr=infos[0]
    return family,kind,proto,addr

def future_fetch_to_fd(scope,scope_sha,ordinal,ca_pem,ca_sha,fd,file_id,reserved,deadline):
    """Prospective one exact worker. No launch allowed by this source version.
    Future independently reviewed external allocator owns file custody, process
    and hard deadline; there is no URL or filesystem-path argument here."""
    need(ACTUAL_SEAL is not None,"HOLD_ACTUAL_TLS_WORKER_AND_OWNER_UNBOUND")
    import os,stat,time,ssl,socket
    need(scope_sha==EXACT_SCOPE_SHA,"FIXED_SCOPE_PIN")
    rows=scope_check(scope,scope_sha)
    need(type(ordinal) is int and 0<=ordinal<COUNT and type(reserved) is int and 0<reserved<=PER_CAP,"RESERVATION")
    need(type(ca_pem) is bytes and 1<=len(ca_pem)<=1024*1024 and digest(ca_pem)==ca_sha,"CA_PIN")
    need(not any(os.environ.get(k) for k in ("HTTP_PROXY","HTTPS_PROXY","ALL_PROXY","http_proxy","https_proxy","all_proxy","SSL_CERT_FILE","SSL_CERT_DIR","SSLKEYLOGFILE")),"ENV")
    need(type(fd) is int and fd>=0 and type(file_id) is tuple and len(file_id)==2 and all(type(v) is int and v>=0 for v in file_id),"FILE_ID")
    def check_file(size):
        s=os.fstat(fd)
        need(stat.S_ISREG(s.st_mode) and (s.st_dev,s.st_ino)==file_id and s.st_nlink==1 and s.st_uid==os.geteuid() and stat.S_IMODE(s.st_mode)==0o600 and s.st_size==size,"FILE_DRIFT")
        return s
    check_file(0)
    def left():
        remain=deadline-time.monotonic();need(0<remain<=15,"DEADLINE");return remain
    left()
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version=ssl.TLSVersion.TLSv1_2;ctx.set_alpn_protocols(["http/1.1"])
    need(ctx.check_hostname and ctx.verify_mode==ssl.CERT_REQUIRED and ctx.keylog_filename is None,"TLS_CONTEXT")
    ctx.load_verify_locations(cadata=ca_pem.decode("ascii",errors="strict"))
    need(ctx.cert_store_stats().get("x509_ca",0)>0,"CA_EMPTY")
    # No connect fallback, redirect or retry. OS DNS and TLS transport internals
    # not asserted as exact packet counts; external deadline/egress required.
    family,kind,proto,addr=fixed_ipv4_registry_address();left()
    raw=socket.socket(family,kind,proto)
    try:
        raw.settimeout(left());raw.connect(addr)
        tls=ctx.wrap_socket(raw,server_hostname=HOST,do_handshake_on_connect=False,suppress_ragged_eofs=False)
        try:
            def beat():tls.settimeout(left())
            beat();tls.do_handshake();need(tls.selected_alpn_protocol() in (None,"http/1.1"),"TLS_ALPN");beat();tls.sendall(request(rows[ordinal]))
            result=read_verified(rows[ordinal],tls.recv,beat,lambda b:os.write(fd,b),reserved)
            check_file(result["bytes"]);os.fsync(fd);check_file(result["bytes"]);left()
        finally:tls.close()
    finally:raw.close()
    return result
def reserve(accepted,outstanding):
    """Pure budget. Next fixed ordinal supplied by future supervisor; no replay."""
    need(type(accepted) is int and 0<=accepted<=TOTAL_CAP and type(outstanding) in (tuple,list) and len(outstanding)<4 and all(type(x) is int and 0<x<=PER_CAP for x in outstanding),"BUDGET")
    free=TOTAL_CAP-accepted-sum(outstanding);need(free>0,"TOTAL_CAP")
    return min(PER_CAP,free)
def aggregate(scope,pin,rows,run_sha,claim_sha):
    targets=scope_check(scope,pin)
    need(type(rows) is list and len(rows)==COUNT,"BATCH_COUNT")
    need(all(type(x) is str and re.fullmatch("[0-9a-f]{64}",x) for x in (run_sha,claim_sha)),"BATCH_ID")
    total=0
    for r,out in zip(targets,rows):
        need(type(out) is dict and set(out)=={"schema","run_sha256","claim_sha256","record","source","readback_sha256","readback_sri","closure","parser_authority","production_authority"} and out["schema"]=="VERIFIED_ARCHIVE_TRANSPORT_ONLY_R001" and out["run_sha256"]==run_sha and out["claim_sha256"]==claim_sha and out["record"]==r and out["parser_authority"] is False and out["production_authority"] is False,"BATCH_BIND")
        target(out["record"])
        verified=receipt(r,out["source"],out["source"]["bytes"],out["readback_sha256"],out["readback_sri"],run_sha,claim_sha,out["closure"])
        need(out==verified,"BATCH_BIND");total+=out["source"]["bytes"];need(total<=TOTAL_CAP,"TOTAL_CAP")
    return {"schema":"FIXED_ARCHIVE_BATCH_TRANSPORT_REVIEW_R001","count":COUNT,"bytes":total,"rows_sha256":digest(canonical(rows)),"run_sha256":run_sha,"claim_sha256":claim_sha,"parser_authority":False,"production_authority":False}
def actual_dispatch(*a,**k):raise Hold("HOLD_ACTUAL_TLS_WORKER_AND_OWNER_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY_NO_AUTHORITY")
