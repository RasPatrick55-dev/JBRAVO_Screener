"""Protected exact source loader. Actual dispatch is deliberately unbound."""
import os,sys,stat,hashlib,json,types,re,time,base64
ACTUAL_LOADER_SEAL="ed482fc5251477626fc20f068753776d16f0b3392fa759de216ac0e367b6a716"
MODULES=("materialization","native_elf","package_admission","admission_glue","archive_inspection","batch_inspection","archive_fetcher","held_archive_reader","inspection_workflow","owned_fetch_port","private_result_lane","role_adapters")
DATA=("SCOPE.json","FIXED_FETCH_SCOPE.json")
FILES=tuple(x+".py" for x in MODULES)+DATA
CAP=512*1024
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def sha(x):return hashlib.sha256(x).hexdigest()
def h(x):return type(x)is str and re.fullmatch("[a-f0-9]{64}",x) is not None
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def strict(raw,cap):
    need(type(raw)is bytes and 0<len(raw)<=cap,"JSON_CAP")
    def pairs(seq):
        out={}
        for k,v in seq:need(k not in out,"JSON_DUP");out[k]=v
        return out
    def reject(_):raise Hold("JSON_NUMBER")
    try:o=json.loads(raw.decode("utf-8","strict"),object_pairs_hook=pairs,parse_constant=reject)
    except Hold:raise
    except (ValueError,UnicodeError,RecursionError):raise Hold("JSON") from None
    need(type(o)is dict and canonical(o)==raw,"JSON_CANONICAL");return o
def review_path(role,base):
    need(type(role)is str and role in ("ACQUIRE","OBSERVER_1","OBSERVER_2"),"ROLE")
    if role=="ACQUIRE":need(type(base)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}/review-acquire",base),"HOST_REVIEW")
    else:need(base=="/review","OBSERVER_REVIEW")
    return base
def validate_manifest(raw,pin):
    need(h(pin) and sha(raw)==pin,"MANIFEST_PIN");m=strict(raw,32768)
    need(set(m)=={"schema","files"} and m["schema"]=="FIXED_HOST_FETCH_OBSERVER_SOURCE_R001" and type(m["files"])is dict and set(m["files"])==set(FILES),"MANIFEST_SCHEMA")
    for name,r in m["files"].items():
        need(type(r)is list and len(r)==2 and type(r[0])is int and 0<r[0]<=CAP and h(r[1]),"SOURCE_RECORD")
    need(sum(r[0] for r in m["files"].values())<=1024*1024,"SOURCE_BYTES");return m["files"]

def validate_gate(raw,pin,role,manifest_pin,scope_pin,expected_run=None,expected_claim=None):
    need(h(pin) and sha(raw)==pin,"GATE_PIN");g=strict(raw,CAP)
    base={"schema","role","source_manifest_sha256","scope_sha256","run_sha256","claim_sha256","nonce","preflight_binding_sha256","phase_end_ns","archive_key","result_key","authority"}
    more={"ca_sha256","reconcile_end_ns","termination_consent","watchdog_group"} if role=="ACQUIRE" else {"transport","file_keys","prior"}
    need(set(g)==base|more and g["schema"]=="FIXED_HOST_FETCH_ROLE_GATE_R001" and g["role"]==role and g["source_manifest_sha256"]==manifest_pin and g["scope_sha256"]==scope_pin and g["authority"] is False and all(h(g[k]) for k in ("run_sha256","claim_sha256","nonce","preflight_binding_sha256")),"GATE")
    need(type(g["phase_end_ns"])is int and g["phase_end_ns"]>0,"DEADLINE")
    if expected_run is not None or expected_claim is not None:
        need(h(expected_run) and h(expected_claim) and g["run_sha256"]==expected_run and g["claim_sha256"]==expected_claim,"LAUNCHER_RUN_CLAIM")
    for key in ("archive_key","result_key"):need(type(g[key])is list and len(g[key])==2 and all(type(x)is int and x>0 for x in g[key]),"ROOT_KEY")
    need(g["archive_key"][0]!=g["result_key"][0],"ROOT_DEVICE")
    if role=="ACQUIRE":need(h(g["ca_sha256"]) and type(g["reconcile_end_ns"])is int and 0<g["reconcile_end_ns"]-g["phase_end_ns"]<=60*10**9 and g["termination_consent"] is None and type(g["watchdog_group"])is int and g["watchdog_group"]>0,"ACQUIRE_GATE")
    else:need(type(g["transport"])is dict and type(g["file_keys"])is list and len(g["file_keys"])==223 and type(g["prior"])is dict,"OBSERVER_GATE")
    return g

def held_key(s):return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def capture(fd,name,cap,guard):
    need(name in FILES+("SOURCE_MANIFEST.json","ROLE_GATE.json"),"SOURCE_NAME")
    guard();before=os.stat(name,dir_fd=fd,follow_symlinks=False)
    need(stat.S_ISREG(before.st_mode) and before.st_uid==before.st_gid==0 and stat.S_IMODE(before.st_mode)==0o444 and before.st_nlink==1 and 0<before.st_size<=cap,"SOURCE_FILE")
    child=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=fd)
    try:
        seen=os.fstat(child);need(held_key(seen)==held_key(before),"SOURCE_OPEN")
        raw=bytearray();remain=seen.st_size
        while remain:
            guard();b=os.read(child,min(65536,remain));need(0<len(b)<=remain,"SOURCE_SHORT");raw.extend(b);remain-=len(b)
        guard();need(os.read(child,1)==b"" and held_key(os.fstat(child))==held_key(seen)==held_key(os.stat(name,dir_fd=fd,follow_symlinks=False)),"SOURCE_DRIFT")
        out=bytes(raw)
    finally:os.close(child)
    guard();return out

def ca_capture(pin,guard):
    # Existing managed runner CA path only; signed/provider trust remains adopted
    # externally. No SSL_CERT_* overrides and no alternate CA fallback.
    path="/etc/ssl/certs/ca-certificates.crt"
    for q in ("/","/etc","/etc/ssl","/etc/ssl/certs"):
        s=os.stat(q,follow_symlinks=False);need(stat.S_ISDIR(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022,"CA_PARENT")
    guard();s=os.stat(path,follow_symlinks=False);need(stat.S_ISREG(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022 and 0<s.st_size<=1024*1024,"CA_FILE")
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        need(held_key(os.fstat(fd))==held_key(s),"CA_OPEN")
        raw=bytearray();remain=s.st_size
        while remain:
            guard();b=os.read(fd,min(65536,remain));need(0<len(b)<=remain,"CA_SHORT");raw.extend(b);remain-=len(b)
        need(os.read(fd,1)==b"" and held_key(os.fstat(fd))==held_key(s)==held_key(os.stat(path,follow_symlinks=False)),"CA_DRIFT")
    finally:os.close(fd)
    body=bytes(raw);guard();need(sha(body)==pin,"CA_PIN");return body

def load_and_run(role,base,manifest_pin,gate_pin,scope_pin,run_sha,claim_sha,deadline_ns):
    need(ACTUAL_LOADER_SEAL is not None and ACTUAL_LOADER_SEAL==manifest_pin,"ACTUAL_LOADER_UNBOUND")
    need(h(run_sha) and h(claim_sha),"LAUNCHER_RUN_CLAIM")
    base=review_path(role,base);need(os.getcwd()==base and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,"LOADER_CONTEXT")
    need(type(deadline_ns)is int and time.monotonic_ns()<deadline_ns,"DEADLINE");last=time.monotonic_ns()
    def guard():
        nonlocal last
        now=time.monotonic_ns();need(last<=now<deadline_ns,"LOADER_DEADLINE");last=now
    fd=os.open(base,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
    try:
        s=os.fstat(fd);need(stat.S_ISDIR(s.st_mode) and s.st_uid==s.st_gid==0 and stat.S_IMODE(s.st_mode)==0o755 and held_key(s)==held_key(os.stat(base,follow_symlinks=False)),"SOURCE_ROOT")
        need(set(os.listdir(fd))==set(FILES+("SOURCE_MANIFEST.json","ROLE_GATE.json","source_loader.py")),"SOURCE_INVENTORY")
        m=validate_manifest(capture(fd,"SOURCE_MANIFEST.json",32768,guard),manifest_pin)
        g=validate_gate(capture(fd,"ROLE_GATE.json",CAP,guard),gate_pin,role,manifest_pin,scope_pin,run_sha,claim_sha)
        need(g["phase_end_ns"]==deadline_ns,"DEADLINE_BIND")
        data={}
        for name,(size,pin) in m.items():
            b=capture(fd,name,size,guard);need(len(b)==size and sha(b)==pin,"SOURCE_PIN");data[name]=b
        need(held_key(os.fstat(fd))==held_key(s)==held_key(os.stat(base,follow_symlinks=False)) and set(os.listdir(fd))==set(FILES+("SOURCE_MANIFEST.json","ROLE_GATE.json","source_loader.py")),"SOURCE_ROOT_DRIFT")
    finally:os.close(fd)
    # Load ONLY immutable verified captured source, not arbitrary import path.
    # Module literal actual seals remain None in this source candidate; future
    # approved successor must pin exact changed bytes, never monkeypatch.
    for name in MODULES:
        guard();need(name not in sys.modules,"MODULE_PRELOADED")
        module=types.ModuleType(name);module.__file__=base+"/"+name+".py";module.__package__=""
        sys.modules[name]=module;exec(compile(data[name+".py"],module.__file__,"exec"),module.__dict__)
    guard();ad=sys.modules["role_adapters"]
    if role=="ACQUIRE":
        ca=ca_capture(g["ca_sha256"],guard)
        scope=sys.modules["package_admission"].strict_json(data["FIXED_FETCH_SCOPE.json"],65536)
        out=ad.acquisition_role(scope,ca,g["ca_sha256"],tuple(g["archive_key"]),tuple(g["result_key"]),g["run_sha256"],g["claim_sha256"],deadline_ns,g["reconcile_end_ns"],g["termination_consent"],g["nonce"],base,g["watchdog_group"])
    else:
        tr=g["transport"];tr["rows"]=tuple(tuple(x) for x in tr["rows"])
        out=ad.observation_role(int(role[-1]),data["SCOPE.json"],data["FIXED_FETCH_SCOPE.json"],tr,tuple(g["archive_key"]),tuple(tuple(x) for x in g["file_keys"]),tuple(g["result_key"]),g["prior"],deadline_ns)
    guard();return out

def main():
    need(ACTUAL_LOADER_SEAL is not None and len(sys.argv)==9,"ACTUAL_LOADER_UNBOUND")
    role,base,manifest,gate,scope,run_sha,claim_sha,deadline=sys.argv[1:]
    need(deadline.isascii() and deadline.isdecimal(),"DEADLINE")
    out=load_and_run(role,base,manifest,gate,scope,run_sha,claim_sha,int(deadline))
    # Only finite small private-file pin receipt, never raw output.
    need(type(out)is dict and set(out)=={"name","body_bytes","body_sha256","size","sha256","device","inode","authority"} and out["authority"] is False and h(out["body_sha256"]) and h(out["sha256"]),"ROLE_RECEIPT")
    expected={"ACQUIRE":"acquire.transport","OBSERVER_1":"observer-1.json","OBSERVER_2":"observer-2.json"}[role]
    need(out["name"]==expected and all(type(out[k])is int and out[k]>0 for k in ("body_bytes","size","device","inode")),"ROLE_RECEIPT")
    body=canonical(out)+b"\n";need(len(body)<=1024,"ROLE_RECEIPT");sys.stdout.buffer.write(body)
if __name__=="__main__":
    try:main()
    except BaseException:sys.stdout.buffer.write(b'{"status":"HOLD_SOURCE_ONLY_NO_RETRY","authority":false}\n');raise SystemExit(2)
