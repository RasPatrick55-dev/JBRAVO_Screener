"""Inert exact public wheel acquisition/static review candidate. No CLI authority."""
import base64,csv,hashlib,http.client,io,json,os,re,ssl,stat,struct,time,zipfile
from pathlib import PurePosixPath
from urllib.parse import urlsplit
LOCK_SHA="35cb9a25efbf8e5fcccfa22d2a8ec67a8a516ee9cffeb7be798c82aba4c19841"
LOCK_SIZE=44553
TOTAL=39537277
MAX_MEMBER=64*1024*1024
MAX_WHEEL_DECODED=256*1024*1024
MAX_ALL_DECODED=512*1024*1024
MAX_ENTRIES=20000
MAX_ALL_ENTRIES=100000
MAX_METADATA=2*1024*1024
MAX_RECEIPT=256*1024
ACTUAL_AUTHORITY=None
class Hold(ValueError):pass
def need(x):
    if not x:raise Hold("WHEEL_REVIEW_HOLD_NO_RETRY")
def sha(b):return hashlib.sha256(b).hexdigest()
def digest(x):return type(x) is str and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def pairs(xs):
    d={}
    for k,v in xs:need(k not in d);d[k]=v
    return d
def strict(raw):return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:need(False))
def canon(v):return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False,ensure_ascii=True).encode("ascii")
def load_lock(raw):
    need(type(raw)is bytes and len(raw)==LOCK_SIZE and sha(raw)==LOCK_SHA)
    o=strict(raw);rows=o["rows"]
    need(o["schema"]=="JBRAVO_CP312_DOCUMENTARY_WHEEL_LOCK_R001" and o["authorization"] is False)
    need(type(rows)is list and len(rows)==26 and len({r["name"] for r in rows})==26 and len({r["filename"] for r in rows})==26)
    need(sum(r["wheel_bytes"] for r in rows)==TOTAL)
    for r in rows:
        need(type(r["wheel_bytes"]) is int and 0<r["wheel_bytes"]<=TOTAL and digest(r["wheel_sha256"]) and digest(r["core_metadata_sha256"]))
        need(re.fullmatch(r"[A-Za-z0-9_.-]+\.whl",r["filename"]) is not None)
        u=urlsplit(r["wheel_url"])
        need(u.scheme=="https" and u.netloc=="files.pythonhosted.org" and not u.query and not u.fragment and re.fullmatch(r"/packages/[a-f0-9]{2}/[a-f0-9]{2}/[a-f0-9]{60}/"+re.escape(r["filename"]),u.path) is not None)
    return rows
def live(deadline):need(time.monotonic()<deadline)
def response(host,path,deadline,cap,expected=None,json_only=False):
    live(deadline); ctx=ssl.create_default_context();ctx.minimum_version=ssl.TLSVersion.TLSv1_2
    c=http.client.HTTPSConnection(host,443,timeout=min(10,max(.001,deadline-time.monotonic())),context=ctx)
    r=None
    try:
        c.request("GET",path,headers={"Accept-Encoding":"identity","Connection":"close","User-Agent":"JBravo-public-wheel-review"})
        r=c.getresponse();head=lambda k:r.headers.get_all(k,[])
        need(r.status==200 and head("Content-Encoding") in ([],["identity"]) and head("Transfer-Encoding")==[])
        cl=head("Content-Length");need(len(cl)==1 and re.fullmatch(r"[0-9]{1,9}",cl[0]) is not None)
        n=int(cl[0]);need(0<n<=cap and (expected is None or n==expected))
        if json_only:need(len(head("Content-Type"))==1 and head("Content-Type")[0].split(";")[0].strip().lower()=="application/json")
        remaining=n
        while remaining:
            live(deadline)
            if c.sock is not None:c.sock.settimeout(min(10,max(.001,deadline-time.monotonic())))
            b=r.read(min(65536,remaining));need(bool(b));remaining-=len(b);yield b
        live(deadline);need(r.read(1)==b"");live(deadline)
    finally:
        if r is not None:r.close()
        c.close()
def release_check(row,deadline):
    """One fixed release GET. Retain bounded public facts, not raw metadata."""
    obs={"name":row["name"],"version":row["version"],"release_json_sha256":None,"bytes":None,
         "selected_identity_matched":False,"not_yanked_observed":None,
         "vulnerability_ids_observed":None,"security_qualified":False,"status":"RELEASE_METADATA_UNKNOWN"}
    path="/pypi/"+row["name"]+"/"+row["version"]+"/json"
    try:
        raw=b"".join(response("pypi.org",path,min(deadline,time.monotonic()+15),MAX_METADATA,json_only=True))
    except Exception:
        obs["status"]="RELEASE_TRANSPORT_OR_FRAMING_UNKNOWN";return obs
    obs["release_json_sha256"]=sha(raw);obs["bytes"]=len(raw)
    try:
        o=strict(raw);vul=o.get("vulnerabilities")
        need(type(vul)is list and len(vul)<=100 and all(type(x)is dict and type(x.get("id")) is str and re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}",x["id"]) is not None for x in vul))
        obs["vulnerability_ids_observed"]=[x["id"] for x in vul]
        if o["info"]["version"]!=row["version"] or re.sub(r"[-_.]+","-",o["info"]["name"]).lower()!=re.sub(r"[-_.]+","-",row["name"]).lower():
            obs["status"]="RELEASE_SELECTED_IDENTITY_MISMATCH";return obs
        files=[x for x in o["urls"] if x["filename"]==row["filename"]]
        if len(files)!=1:obs["status"]="RELEASE_SELECTED_IDENTITY_MISMATCH";return obs
        f=files[0]
        if not (f["url"]==row["wheel_url"] and type(f["size"]) is int and f["size"]==row["wheel_bytes"] and f["digests"]["sha256"]==row["wheel_sha256"] and f["packagetype"]=="bdist_wheel"):
            obs["status"]="RELEASE_SELECTED_IDENTITY_MISMATCH";return obs
        obs["selected_identity_matched"]=True
        if type(f.get("yanked")) is not bool:obs["status"]="RELEASE_YANK_STATUS_UNKNOWN";return obs
        obs["not_yanked_observed"]=not f["yanked"]
        if f["yanked"]:obs["status"]="RELEASE_YANKED";return obs
        if obs["vulnerability_ids_observed"]:obs["status"]="RELEASE_ADVISORY_REPORTED";return obs
        obs["status"]="RELEASE_MATCHED_NO_REPORTED_ADVISORY";return obs
    except Exception:
        obs["status"]="RELEASE_METADATA_UNKNOWN";return obs

def acquire_one(row,root,deadline,decoded_budget,entry_budget):
    """Future actual root must be independently qualified private retained dir.
    No automatic root creation/cleanup/retry, exclusive new file only."""
    u=urlsplit(row["wheel_url"]);dest=os.path.join(root,row["filename"])
    flags=os.O_RDWR|os.O_CREAT|os.O_EXCL|getattr(os,"O_BINARY",0)|getattr(os,"O_NOINHERIT",0)
    fd=os.open(dest,flags,0o600);h=hashlib.sha256();n=0
    try:
        for b in response(u.netloc,u.path,min(deadline,time.monotonic()+60),row["wheel_bytes"],row["wheel_bytes"]):
            n+=len(b);need(n<=row["wheel_bytes"]);h.update(b)
            v=memoryview(b)
            while v:
                written=os.write(fd,v);need(written>0);v=v[written:]
        need(n==row["wheel_bytes"] and h.hexdigest()==row["wheel_sha256"]);os.fsync(fd)
        a=os.fstat(fd);need(a.st_size==n and stat.S_ISREG(a.st_mode) and a.st_nlink==1);live(deadline)
        with os.fdopen(fd,"r+b",closefd=False) as f:
            f.seek(0);result=review_wheel(f,row,deadline,decoded_budget,entry_budget)
        b=os.fstat(fd);need((a.st_dev,a.st_ino,a.st_size,a.st_mtime_ns,a.st_ctime_ns)==(b.st_dev,b.st_ino,b.st_size,b.st_mtime_ns,b.st_ctime_ns))
        live(deadline);return result
    finally:os.close(fd)
def safe_name(s):
    need(type(s)is str and 0<len(s)<=512 and s.isascii() and all(32<=ord(c)<127 for c in s) and "\\" not in s and ":" not in s and not s.startswith("/"))
    parts=s.rstrip("/").split("/");need(all(x not in ("",".","..") and not x.endswith((" ",".")) for x in parts))
    return "/".join(parts)
def elf(data):
    """Static x86_64 ELF shared-object metadata from bytes only."""
    need(len(data)>=64 and data[:6]==b"\x7fELF\x02\x01")
    eh=struct.unpack_from("<16sHHIQQQIHHHHHH",data,0);need(eh[1]==3 and eh[2]==62 and eh[9]==56 and 0<eh[10]<=4096)
    off=eh[5];need(off+eh[9]*eh[10]<=len(data));loads=[];dyn=[]
    for i in range(eh[10]):
        typ,flags,po,va,pa,fs,ms,al=struct.unpack_from("<IIQQQQQQ",data,off+i*56)
        need(po+fs<=len(data))
        if typ==1:loads.append((va,po,fs))
        if typ==2:dyn.append((po,fs))
    need(len(dyn)==1)
    def vaddr(v,n):
        m=[po+(v-va) for va,po,fs in loads if va<=v and v+n<=va+fs]
        need(len(m)==1);return m[0]
    p,n=dyn[0];need(n%16==0 and n<=1048576)
    tags={}
    ended=False
    for at in range(p,p+n,16):
        k,v=struct.unpack_from("<qQ",data,at)
        if k==0:ended=True;break
        tags.setdefault(k,[]).append(v)
    need(ended)
    def one(k):need(len(tags.get(k,[]))==1);return tags[k][0]
    size=one(10);need(0<size<=16*1024*1024);st=vaddr(one(5),size)
    def string(i):
        need(0<=i<size);e=data.find(b"\x00",st+i,st+size);need(e>=0 and e-st-i<=512)
        s=data[st+i:e].decode("ascii");need(s and all(32<=ord(c)<127 for c in s));return s
    needed=[string(i) for i in tags.get(1,[])];need(len(needed)<=256)
    glibc=[];vnames=[]
    if 0x6ffffffe in tags or 0x6fffffff in tags:
        count=one(0x6fffffff);need(0<count<=4096);at=vaddr(one(0x6ffffffe),16);seen=set()
        for i in range(count):
            need(at not in seen and at+16<=len(data));seen.add(at)
            version,naux,file,aux,nxt=struct.unpack_from("<HHIII",data,at);need(version==1 and 0<naux<=4096)
            lib=string(file);a=at+aux;sa=set()
            for j in range(naux):
                need(a not in sa and a+16<=len(data));sa.add(a)
                hv,flags,other,name,anxt=struct.unpack_from("<IHHII",data,a);vn=string(name);vnames.append([lib,vn])
                if vn.startswith("GLIBC_"):glibc.append(vn)
                if j+1<naux:need(anxt>=16);a+=anxt
                else:need(anxt==0)
            if i+1<count:need(nxt>=16);at+=nxt
            else:need(nxt==0)
            need(len(vnames)<=10000)
    return {"arch":"ELF64_LE_X86_64_ET_DYN","dt_needed":sorted(set(needed)),"glibc_required_versions":sorted(set(glibc)),"version_needed":sorted(vnames),"abi_qualified":False}
def review_wheel(f,row,deadline,decoded_budget,entry_budget):
    """Already independently retained regular exact file handle; no extraction."""
    h=hashlib.sha256();n=0
    while True:
        live(deadline);b=f.read(65536)
        if not b:break
        n+=len(b);need(n<=row["wheel_bytes"]);h.update(b)
    need(n==row["wheel_bytes"] and h.hexdigest()==row["wheel_sha256"]);f.seek(0)
    with zipfile.ZipFile(f) as z:
        infos=z.infolist();need(0<len(infos)<=min(MAX_ENTRIES,entry_budget))
        names=set();fold=set();total=0;records={};metas=[];record_names=[];elfs=[];file_names=set()
        for x in infos:
            live(deadline);need(x.orig_filename==x.filename);name=safe_name(x.filename)
            need(name not in names and name.casefold() not in fold);names.add(name);fold.add(name.casefold())
            mode=(x.external_attr>>16)&0xffff
            need(not(x.flag_bits&1) and x.compress_type in (zipfile.ZIP_STORED,zipfile.ZIP_DEFLATED) and (stat.S_IFMT(mode) in (0,stat.S_IFREG,stat.S_IFDIR)))
            if x.is_dir():need(x.file_size==0 and stat.S_IFMT(mode) in (0,stat.S_IFDIR));continue
            need(stat.S_IFMT(mode) in (0,stat.S_IFREG) and 0<=x.file_size<=MAX_MEMBER)
            file_names.add(name);total+=x.file_size;need(total<=min(MAX_WHEEL_DECODED,decoded_budget))
            h=hashlib.sha256();read=0;hold=bytearray()
            capture=(name.endswith(".dist-info/METADATA") or name.endswith(".dist-info/RECORD") or re.search(r"\.so(?:\.[0-9]+)*$",name) is not None)
            with z.open(x) as m:
                while True:
                    live(deadline);b=m.read(65536)
                    if not b:break
                    if read==0 and b.startswith(b'ELF'):capture=True
                    read+=len(b);need(read<=x.file_size);h.update(b)
                    if capture:hold.extend(b)
            need(read==x.file_size)
            records[name]=(h.digest(),read)
            if name.endswith(".dist-info/METADATA"):need(read<=MAX_METADATA);metas.append((name,sha(hold)))
            elif name.endswith(".dist-info/RECORD"):need(read<=8*1024*1024);record_names.append((name,bytes(hold)))
            elif capture:
                # Filename-selected shared object only; native content never
                # invoked. Unexpected ELF under other name is not established
                # by this mode, so no complete native closure claim.
                e=elf(hold);elfs.append({"member":name,**e})
            need(len(elfs)<=512)
        file_fold={x.casefold() for x in file_names}
        need(all(not any('/'.join(k.split('/')[:i]).casefold() in file_fold for i in range(1,len(k.split('/')))) for k in names))
        need(len(metas)==len(record_names)==1 and metas[0][1]==row["core_metadata_sha256"])
        rn,rb=record_names[0];need(metas[0][0].rsplit("/",1)[0]==rn.rsplit("/",1)[0])
        seen=set()
        for rec in csv.reader(io.StringIO(rb.decode("utf-8"),newline=""),strict=True):
            need(len(rec)==3);name,d,s=rec;need(safe_name(name)==name and name in records and name not in seen);seen.add(name)
            if name==rn:need(d==s=="");continue
            hh,n=records[name];expected="sha256="+base64.urlsafe_b64encode(hh).rstrip(b"=").decode("ascii")
            need(d==expected and s==str(n))
        need(seen==set(records))
        return {"name":row["name"],"wheel_sha256":row["wheel_sha256"],"wheel_bytes":row["wheel_bytes"],"entries":len(infos),"decoded_bytes":total,"metadata_hash_matched":True,"record_sha256_rows_matched":True,"native_elf":elfs,"physical_zip_structure_fully_verified":False,"abi_qualified":False}
def future_batch(lock_raw,root,authority,state):
    need(ACTUAL_AUTHORITY is not None and authority==ACTUAL_AUTHORITY)
    rows=load_lock(lock_raw);need(root==authority["accepted_private_root"])
    seconds=authority["approved_cooperative_seconds"];need(type(seconds)is int and 0<seconds<=600)
    deadline=time.monotonic()+seconds
    checks=state["metadata_observations"]
    state["stop_stage"]="RELEASE_METADATA";state["stop_category"]="RELEASE_METADATA_UNKNOWN"
    for r in rows:
        live(deadline);state["metadata_attempted"]+=1
        obs=release_check(r,deadline);checks.append(obs);state["metadata_completed"]+=1
        if obs["status"]!="RELEASE_MATCHED_NO_REPORTED_ADVISORY":
            state["stop_category"]=obs["status"];raise Hold("RELEASE_METADATA_HOLD")
    need(len(checks)==26 and all(x["status"]=="RELEASE_MATCHED_NO_REPORTED_ADVISORY" for x in checks))
    state["stop_stage"]="WHEEL_ACQUISITION_STATIC";state["stop_category"]="WHEEL_ACQUISITION_OR_STATIC_UNKNOWN"
    vals=[];allbytes=entries=decoded=0
    for row in rows:
        live(deadline);state["wheel_attempted"]+=1
        out=acquire_one(row,root,deadline,MAX_ALL_DECODED-decoded,MAX_ALL_ENTRIES-entries);state["wheel_static_completed"]+=1
        allbytes+=out["wheel_bytes"];entries+=out["entries"];decoded+=out["decoded_bytes"]
        need(allbytes<=TOTAL and entries<=MAX_ALL_ENTRIES and decoded<=MAX_ALL_DECODED)
        vals.append(out)
    need(allbytes==TOTAL)
    result={"status":"STATIC_WHEEL_BYTES_ONLY_HOLD","authorization":False,"lock_sha256":LOCK_SHA,"release_checks":checks,"wheels":vals,"wheel_bytes":allbytes,"decoded_bytes":decoded,"entries":entries,"security_qualified":False,"abi_qualified":False}
    need(len(canon(result))<=MAX_RECEIPT);live(deadline);state["stop_stage"]="COMPLETE";state["stop_category"]=None;return result
if __name__=="__main__":raise SystemExit(2)




