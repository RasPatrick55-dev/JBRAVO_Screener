"""Tiny neutral container-startup probe source, not authorized or executed."""
import hashlib,json,os,pathlib,re,socket,sys,tempfile
def need(v):
    if not v:raise RuntimeError("NEUTRAL_HOLD")
st={"stage":"SCOPE","checks":0}
def mark(stage):st["stage"]=stage
def scope_digest(p):
    fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        need(0<os.fstat(fd).st_size<=16384)
        with os.fdopen(fd,"rb",closefd=False) as f:b=f.read(16385)
        need(0<len(b)<=16384);return hashlib.sha256(b).hexdigest()
    finally:os.close(fd)
def main():
    # The actual trusted outer reservation supplies the exact digest. This child
    # does not authenticate the external owner claim or grant its own execution.
    need(len(sys.argv)==2 and re.fullmatch(r"[a-f0-9]{64}",sys.argv[1]) is not None)
    p=pathlib.Path("/review/APPROVED_SCOPE.json")
    need(scope_digest(p)==sys.argv[1]);st["checks"]+=1
    mark("IDENTITY");need(sys.version_info[:3]==(3,12,16) and os.getuid()==65534 and os.getgid()==65534);st["checks"]+=1
    mark("CAP_SECCOMP");s={k:v.strip() for k,v in (l.split(":",1) for l in pathlib.Path("/proc/self/status").read_text().splitlines() if ":" in l)}
    need(int(s["CapEff"],16)==0 and s["NoNewPrivs"]=="1" and s["Seccomp"]=="2");st["checks"]+=1
    mark("NETWORK");need({n for _,n in socket.if_nameindex()}=={"lo"});st["checks"]+=1
    mark("MOUNTS");need(all(os.statvfs(x).f_flag&os.ST_RDONLY for x in ("/","/source","/wheels","/review")));st["checks"]+=1
    mark("SECRETLESS");need(not pathlib.Path("/var/run/docker.sock").exists() and not any(k.startswith(("APCA","ALPACA","AWS","PG","GITHUB","RUNNER")) for k in os.environ));st["checks"]+=1
    mark("TMPFS");p=pathlib.Path("/tmp/neutral-write-once");fd=os.open(p,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600)
    try:need(os.write(fd,b"JBRAVO_NEUTRAL_START")==20)
    finally:os.close(fd)
    need(p.read_bytes()==b"JBRAVO_NEUTRAL_START");st["checks"]+=1
    mark("TERMINAL")
if __name__=="__main__":
    try:main();print(json.dumps({"status":"NEUTRAL_START_PASS",**st},sort_keys=True,separators=(",",":")))
    except Exception:print(json.dumps({"status":"NEUTRAL_START_HOLD",**st},sort_keys=True,separators=(",",":")));raise SystemExit(2)