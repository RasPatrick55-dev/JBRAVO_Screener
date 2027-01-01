"""Inert exact-version public metadata review. No operational authorization."""
import base64, hashlib, json, re, time, ssl, os, http.client
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote

LOCK_SHA = "b90fe2fe64e7322c2968057bd349004b600d85c0939824d6d530863d3c5bb64b"
PROJECTION_SHA = "6f923434f5be233cc569e1b97ae85b8c5ff2f8419e1ebf32d729e5793a26857f"
ADVISORY_SHA = "4b195ab54f064c7f6803cae6bb8d8e0b01d3130f1527dbca3c850dc583ec2543"
HOST = "registry.npmjs.org"
MAX_BODY = 1 << 20
MAX_TOTAL = 32 << 20
MAX_REQUESTS = 240
MAX_SECONDS = 300
REQUEST_SECONDS = 15
LIVE_ADMISSION = False
NAME = re.compile(r"(?:@[a-z0-9][a-z0-9._-]*/)?[a-z0-9][a-z0-9._-]*\Z")
VERSION = re.compile(r"(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)\.(?:0|[1-9]\d*)(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?\Z")
MAPS=("dependencies","optionalDependencies","peerDependencies","peerDependenciesMeta","engines")
PLATFORMS=("os","cpu","libc")
BUNDLE=("bundleDependencies","bundledDependencies","hasShrinkwrap","_hasShrinkwrap","_shrinkwrap","shrinkwrap","npm-shrinkwrap","npm-shrinkwrap.json")
SPECIAL=("scripts","bin","gypfile","binary","os","cpu","libc","deprecated","installConfig","config","workspaces","directories","_hasInstallScript","hasInstallScript")
class Hold(ValueError): pass
def require(ok, reason):
    if not ok: raise Hold(reason)
def sha(b): return hashlib.sha256(b).hexdigest()
def canonical(o): return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def unique(pairs):
    out={}
    for k,v in pairs:
        require(k not in out,"DUPLICATE_KEY")
        out[k]=v
    return out
def no_constant(_): raise Hold("NONFINITE")
def scalar_text(value): return not any(0xd800<=ord(c)<=0xdfff for c in value)
def parse(raw,limit=MAX_BODY):
    require(type(raw) is bytes and 0<len(raw)<=limit,"BODY_CAP")
    try:
        obj=json.loads(raw.decode("utf-8"),object_pairs_hook=unique,parse_constant=no_constant)
    except (ValueError,UnicodeError,RecursionError) as exc:
        if isinstance(exc,Hold): raise
        raise Hold("JSON_INVALID") from None
    todo=[(obj,0)]; count=0
    import math
    while todo:
        x,d=todo.pop();count+=1
        require(d<=32 and count<=50000,"JSON_COMPLEXITY")
        if type(x) is dict: 
            require(len(x)<=10000 and all(len(k)<=4096 and scalar_text(k) for k in x),"OBJECT_CAP")
            todo.extend((v,d+1) for v in x.values())
        elif type(x) is list: todo.extend((v,d+1) for v in x)
        elif type(x) is str: require(len(x)<=262144 and scalar_text(x),"STRING_CAP_OR_SURROGATE")
        elif type(x) is float: require(math.isfinite(x),"NONFINITE")
        else: require(type(x) in (bool,int,type(None)),"JSON_TYPE")
    require(type(obj) is dict,"OBJECT_REQUIRED")
    return obj
def allowed(values, actual):
    if values is None: return True
    require(type(values) is list and all(type(x) is str and x for x in values) and len(set(values))==len(values),"PLATFORM_TYPE")
    return "!"+actual not in values and (not any(not x.startswith("!") for x in values) or actual in values)
def name_version(name,version):
    require(type(name) is str and NAME.fullmatch(name) and len(name)<=214,"NAME")
    require(type(version) is str and VERSION.fullmatch(version) and len(version)<=128,"VERSION")
def endpoint(name,version):
    name_version(name,version)
    return "/"+quote(name,safe="")+"/"+quote(version,safe="")
def expected_tarball(name,version):
    return f"https://{HOST}/{name}/-/{name.rsplit('/',1)[-1]}-{version}.tgz"
def sri_check(value):
    require(type(value) is str and value.startswith("sha512-"),"SRI_TYPE")
    try: b=base64.b64decode(value[7:],validate=True)
    except ValueError: raise Hold("SRI_ENCODING") from None
    require(len(b)==64 and base64.b64encode(b).decode()==value[7:],"SRI_LENGTH_OR_CANONICAL")
def derive(lock_raw,projection_raw):
    require(len(lock_raw)==167463 and sha(lock_raw)==LOCK_SHA,"LOCK_PIN")
    require(len(projection_raw)==80438 and sha(projection_raw)==PROJECTION_SHA,"PROJECTION_PIN")
    lock=parse(lock_raw); projection=parse(projection_raw)
    require(type(lock["lockfileVersion"]) is int and lock["lockfileVersion"]==3,"LOCK_VERSION")
    packages=lock["packages"]; require(len(packages)==340 and "" in packages,"LOCK_COUNT")
    groups=defaultdict(list); projected=[]
    for path,value in sorted(packages.items()):
        if not path: continue
        if not all(allowed(value.get(k),actual) for k,actual in zip(PLATFORMS,("linux","x64","glibc"))): continue
        name=path.split("node_modules/")[-1]; version=value["version"]; name_version(name,version)
        require(value["resolved"]==expected_tarball(name,version),"LOCK_URL");sri_check(value["integrity"])
        require(not any(value.get(k) for k in ("link","inBundle")),"LOCK_SPECIAL")
        group=(name,version,value["resolved"],value["integrity"])
        fields={k:{"present":k in value,"value":value.get(k)} for k in MAPS+PLATFORMS+("hasInstallScript","bin")}
        groups[group].append({"path":path,"optional":value.get("optional",False),"fields":fields})
        projected.append({"path":path,"version":version,"url":value["resolved"],"integrity":value["integrity"],"optional":value.get("optional",False),"os":value.get("os"),"cpu":value.get("cpu"),"libc":value.get("libc"),"has_install_script":value.get("hasInstallScript",False)})
    require(sorted(projected,key=lambda x:x["path"])==sorted(projection["rows"],key=lambda x:x["path"]),"PROJECTION_DIFF")
    require(len(projected)==246 and len(groups)==240 and len({(k[0],k[1]) for k in groups})==240,"SELECTED_COUNT")
    coords=[{"name":n,"version":v,"url":u,"integrity":s,"endpoint":endpoint(n,v),"destinations":groups[n,v,u,s]} for n,v,u,s in sorted(groups)]
    return {"schema":"OLD_SELECTED_METADATA_SCOPE_R001","lock_sha256":LOCK_SHA,"projection_sha256":PROJECTION_SHA,"advisory_sha256":ADVISORY_SHA,"advisory_hold":True,"full_packument_qualified":False,"operational_authority":False,"coordinates":coords}
def typed_map(key,value):
    require(type(value) is dict and len(value)<=4096,"MAP_TYPE")
    for k,v in value.items():
        require(type(k) is str and bool(k),"MAP_KEY")
        if key=="peerDependenciesMeta":
            require(type(v) is dict and set(v)<= {"optional"} and all(type(x) is bool for x in v.values()),"PEER_META_TYPE")
        else: require(type(v) is str and len(v)<=8192,"MAP_VALUE")
def platform_eligible(o):
    return all(allowed(o.get(k),a) for k,a in zip(PLATFORMS,("linux","x64","glibc")))
def classify(raw,identity):
    o=parse(raw); name=identity["name"]; version=identity["version"]
    require(o.get("name")==name and o.get("version")==version,"IDENTITY_MISMATCH")
    d=o.get("dist");require(type(d) is dict,"DIST_REQUIRED")
    sri_check(d.get("integrity"));require(d["integrity"]==identity["integrity"],"SRI_MISMATCH")
    require(d.get("tarball")==identity["url"]==expected_tarball(name,version),"URL_MISMATCH")
    for k in MAPS:
        if k in o: typed_map(k,o[k])
    for k,a in zip(PLATFORMS,("linux","x64","glibc")):
        if k in o: require(o[k] is not None,"PLATFORM_NULL");allowed(o[k],a)
    flags=[]
    # Missing or empty markers alone do not exclude archive-hidden facts.
    for k in BUNDLE:
        if k in o:
            v=o[k];require(type(v) in (bool,list,dict,str),"BUNDLE_TYPE")
            if v is not False and v!=[]: flags.append("BUNDLE_OR_SHRINKWRAP_REVIEW")
    for k in ("scripts","bin"):
        if k in o:
            v=o[k]
            if k=="bin" and type(v) is str: pass
            else: typed_map(k,v)
    if o.get("scripts"): flags.append("SCRIPTS_PRESENT")
    if any(k in o for k in ("gypfile","binary","installConfig","config","workspaces","directories","_hasInstallScript","hasInstallScript")): flags.append("NATIVE_OR_CONFIG_REVIEW")
    if "deprecated" in o:
        require(type(o["deprecated"]) is str,"DEPRECATED_TYPE");flags.append("DEPRECATED_REVIEW")
    if not platform_eligible(o): flags.append("PLATFORM_EXCLUSION")
    for k in ("dependencies","optionalDependencies","peerDependencies"):
        for n,s in o.get(k,{}).items():
            if not NAME.fullmatch(n) or re.search(r"[:/\\#@]",s) or s.strip()!=s or not re.fullmatch(r"[0-9A-Za-z.*+<>=~^| -]+",s):
                flags.append("SPECIAL_DEPENDENCY_REVIEW")
    comparisons=[]
    for dest in identity["destinations"]:
        fields={}
        for k in MAPS+PLATFORMS+("bin",):
            h=dest["fields"][k]
            fields[k]="UNKNOWN_MISSING" if not (h["present"] and k in o) else ("MATCH" if h["value"]==o[k] else "DIFFERENT")
        if "DIFFERENT" in fields.values(): flags.append("LOCK_METADATA_DIFFERENCE")
        comparisons.append({"path":dest["path"],"fields":fields})
    return {"name":name,"version":version,"body_bytes":len(raw),"body_sha256":sha(raw),"dist_identity":"EXACT","platform_eligible":platform_eligible(o),"flags":sorted(set(flags)),"destinations":comparisons,"observed_keys":sorted(o),"unknown_resolver_fields":"REVIEW_REQUIRED","archive_hidden_facts":"UNKNOWN","advisory_hold":True,"resolver_authority":False}
def read_body(response, remaining, deadline, clock=time.monotonic):
    # No decompression and no body allocation above cap; read one extra byte.
    require(type(remaining) is int and remaining>0,"AGGREGATE_CAP")
    cap=min(MAX_BODY,remaining); out=bytearray()
    while True:
        require(clock()<deadline,"DEADLINE")
        chunk=response.read(min(65536,cap-len(out)+1))
        require(type(chunk) is bytes,"CHUNK_TYPE")
        if not chunk: break
        require(len(out)+len(chunk)<=cap,"BODY_CAP")
        out.extend(chunk)
    require(clock()<deadline and bool(out),"DEADLINE_OR_EMPTY")
    return bytes(out)
def tls_context():
    require(not os.environ.get("SSLKEYLOGFILE"),"KEYLOG")
    c=ssl.create_default_context()
    require(c.verify_mode==ssl.CERT_REQUIRED and c.check_hostname and not c.keylog_filename and c.get_ca_certs(),"TLS_PREFLIGHT")
    return c
def validate_framing(headers, chunked, remaining):
    def one(k):
        values=headers.get_all(k,[])
        require(len(values)<=1,"DUPLICATE_HEADER")
        return values[0] if values else None
    ct=one("Content-Type");enc=one("Content-Encoding")
    cl=one("Content-Length");te=one("Transfer-Encoding")
    require(type(ct) is str and ct.split(";")[0].strip().lower()=="application/json","MEDIA_TYPE")
    require(enc is None or enc.lower()=="identity","CONTENT_ENCODING")
    require(not (cl is not None and te is not None),"AMBIGUOUS_FRAMING")
    require(type(chunked) is bool,"CHUNKED_TYPE")
    if te is not None:
        require(te.lower()=="chunked" and chunked,"TRANSFER_ENCODING")
    else:
        require(not chunked and cl is not None and re.fullmatch(r"[0-9]{1,10}",cl) and int(cl)<=min(MAX_BODY,remaining),"LENGTH_CAP_OR_UNFRAMED")
    return int(cl) if cl is not None else None
def prospective_fetch(identity,remaining,deadline):
    # Inert even on direct function call. Never activate by modifying this file.
    require(LIVE_ADMISSION is True,"LIVE_ADMISSION_UNSET")
    c=tls_context()
    until=min(deadline,time.monotonic()+REQUEST_SECONDS)
    require(time.monotonic()<until,"DEADLINE")
    p=endpoint(identity["name"],identity["version"]);require(p==identity["endpoint"],"ENDPOINT_PIN")
    conn=http.client.HTTPSConnection(HOST,443,context=c,timeout=min(REQUEST_SECONDS,until-time.monotonic()))
    try:
        conn.request("GET",p,headers={"Accept":"application/json","Accept-Encoding":"identity","Connection":"close","User-Agent":"metadata-only-review/1"})
        r=conn.getresponse()
        require(r.status==200,"HTTP_STATUS")
        # No redirect, cookie, auth, proxy, decompression or second request.
        cl=validate_framing(r.headers,r.chunked,remaining)
        raw=read_body(r,remaining,until)
        require(cl is None or len(raw)==cl,"LENGTH_MISMATCH")
        return raw,{"http_status":200,"media_type":"application/json","content_encoding":"identity"}
    finally: conn.close()
def dry_run(scope_raw,expected_sha):
    require(sha(scope_raw)==expected_sha,"SCOPE_PIN");s=parse(scope_raw)
    require(len(s["coordinates"])==240 and sum(len(x["destinations"]) for x in s["coordinates"])==246,"SCOPE_COUNT")
    require(s["advisory_hold"] is True and s["operational_authority"] is False and s["full_packument_qualified"] is False,"SCOPE_HOLD")
    return {"status":"DRY_RUN_HOLD","scope_sha256":expected_sha,"coordinates":240,"destinations":246,"actual_requests":0,"advisory_hold":True,"resolver_authority":False}


SCOPE_SHA="211412e81eb922c91e4a84c2e81aac47c5df41e7de56cc2eec4329f7100c8767"
def prospective_batch(scope_raw, output):
    require(LIVE_ADMISSION is True,"LIVE_ADMISSION_UNSET")
    # A later reviewed active successor must bind fresh owner authorization and
    # an external absolute-deadline supervisor BEFORE this branch is enabled.
    dry_run(scope_raw,SCOPE_SHA);scope=parse(scope_raw)
    output=Path(output);output.mkdir(exist_ok=False)
    deadline=time.monotonic()+MAX_SECONDS;total=0;rows=[];attempts=0
    for i,coord in enumerate(scope["coordinates"]):
        if time.monotonic()>=deadline or total>=MAX_TOTAL: break
        attempts+=1
        with (output/f"{i:03d}.intent.json").open("xb") as f:
            f.write(canonical({"ordinal":i,"name":coord["name"],"version":coord["version"],"state":"REQUEST_INTENT"}));f.flush();os.fsync(f.fileno())
        try:
            raw,headers=prospective_fetch(coord,MAX_TOTAL-total,deadline)
            total+=len(raw)
            with (output/f"{i:03d}.json").open("xb") as f:f.write(raw)
            result=classify(raw,coord)
            result.update(headers)
        except (Hold,OSError,http.client.HTTPException,ValueError) as exc:
            # Never print external exception text. Unknown attempt remains consumed.
            rows.append({"ordinal":i,"outcome":"HOLD_NO_RETRY"});break
        rows.append({"ordinal":i,"outcome":"OBSERVED",**result})
        with (output/f"{i:03d}.receipt.json").open("xb") as f:f.write(canonical(rows[-1]))
    result={"status":"METADATA_OBSERVED_HOLD" if len(rows)==240 and all(x["outcome"]=="OBSERVED" for x in rows) else "PARTIAL_HOLD_NO_RETRY","request_attempts":attempts,"total_bytes":total,"rows":rows,"unmatched_ordinals":[i for i in range(240) if not any(x["ordinal"]==i and x["outcome"]=="OBSERVED" for x in rows)],"advisory_hold":True,"resolver_authority":False}
    with (output/"TERMINAL.json").open("xb") as f:f.write(canonical(result))
    return result
if __name__=="__main__":
    # Sole CLI path is local dry run; no argument can enable network.
    print(canonical(dry_run(Path(__file__).with_name("COORDINATES.json").read_bytes(),SCOPE_SHA)).decode("ascii"))
