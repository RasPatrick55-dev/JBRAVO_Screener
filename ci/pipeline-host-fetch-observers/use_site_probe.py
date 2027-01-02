"""Inert bounded literal-use review; never imports or executes package code.

Input bodies only from separately authenticated fresh sealed readback and exact
whole-plan/custody. This module never opens a package file or invokes Node.
Candidate text occurrences are NOT parsed JS semantics, reachability or a proof
of complete use-sites; subsequent resolver-only calls on candidates are separate.
"""
import hashlib,json,re,posixpath
ACTUAL_USE_SITE_SEAL=None
SCOPE_SHA="36bfa553a1ff90e173ec1c058db12a4f2a89896b53e5bc2742400479bf1aec12"
RESOLUTION_SCOPE_SHA="fb16c24b48b48b7517e4accaba9c7b3e34cd4774ad924631d27f34b7629d8536"
CAP=33554432
FILE_CAP=4194304
REQUEST_CAP=256
FILE_COUNT=748
TARGETS=(23,47,95,122,144,146,216,230,280,249)
EXTENSIONS=(".js",".cjs",".mjs",".jsx",".ts",".cts",".mts",".tsx")
DECL_EXTENSIONS=(".d.ts",".d.cts",".d.mts")
class Hold(ValueError):pass
def need(x,k):
    if not x:raise Hold(k)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(q):return json.dumps(q,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def h(x):return type(x)is str and re.fullmatch(r"[a-f0-9]{64}",x) is not None
def rel(p):
    need(type(p)is str and 0<len(p)<=1024 and all(x not in (".","..") and re.fullmatch(r"[A-Za-z0-9_@+.,~!#$%&'=() -]{1,255}",x) for x in p.split("/")),"USE_PATH")
    return p
def load(raw,pin,cap):
    need(type(raw)is bytes and 0<len(raw)<=cap and sha(raw)==pin,"USE_SOURCE_PIN")
    return json.loads(raw)
def scope(raw,resolution_raw):
    u=load(raw,SCOPE_SHA,32768);s=load(resolution_raw,RESOLUTION_SCOPE_SHA,262144)
    need(u["authority"] is False and s["actual_authority"] is False and [x["ordinal"] for x in u["rows"]]==list(TARGETS) and u["historical_source_total_files"]==FILE_COUNT and u["max_source_files"]==FILE_COUNT and u["max_source_bytes"]==CAP and u["max_source_file_bytes"]==FILE_CAP and u["max_literal_requests"]==REQUEST_CAP,"USE_SCOPE")
    for x in u["rows"]:
        p=s["probes"][x["ordinal"]]
        need(x["source"]==p["source"] and x["specifier"]==p["specifier"] and x["kind"]==p["kind"] and x["range"]==p["range"] and x["target"]==s["paths"][p["target_index"]],"USE_SCOPE_BIND")
    need(set(u["source_owner_counts"])=={x["source"].removesuffix("/package.json") for x in u["rows"] if x["ordinal"]!=249} and sum(v["exact_files"] for v in u["source_owner_counts"].values())==FILE_COUNT,"USE_SOURCE_SCOPE")
    return u,s
def owner_path(p,packages):
    matches=[x for x in packages if p.startswith(x+"/")]
    return max(matches,key=len) if matches else None
def inventory(u,s,files):
    """Return only exact targeted owner rows. Caller must verify whole tree first."""
    need(type(files)is list and len(files)==8084,"USE_INVENTORY_COUNT")
    pkgs={x["path"] for x in s["paths"]};owners=u["source_owner_counts"];rows={};selected={k:[] for k in owners}
    for f in files:
        need(type(f)is dict and set(f)=={"path","size","sha256","mode"},"USE_INVENTORY_ROW")
        p=rel(f["path"]);need(p not in rows and type(f["size"])is int and 0<=f["size"]<=32*1024*1024 and h(f["sha256"]) and f["mode"]==0o400 and type(f["mode"])is int,"USE_INVENTORY_ROW")
        rows[p]=f;owner=owner_path(p,pkgs)
        need(owner is not None,"USE_INVENTORY_OWNER")
        if owner in owners:selected[owner].append(f)
    need(all(len(selected[k])==owners[k]["exact_files"] for k in owners) and sum(map(len,selected.values()))==FILE_COUNT,"USE_OWNER_FILE_COUNT")
    return rows,selected
def request_safe(name,spec):
    if spec==name:return True
    if spec=="punycode/" and name=="punycode":return True
    if not spec.startswith(name+"/"):return False
    tail=spec[len(name)+1:]
    try:rel(tail)
    except Hold:return False
    # Source specifier never accepts backslash, percent escapes, wildcard,
    # colon, query or URL. Only ASCII ordinary relative subpath components.
    return len(spec)<=256 and all(re.fullmatch(r"[A-Za-z0-9_@+.,~-]+",x) and x not in (".","..") for x in tail.split("/"))
def literal_occurrences(body,name):
    """Extract target-family quoted *text* only, with bounded prefix hints."""
    need(type(body)is bytes and len(body)<=FILE_CAP,"USE_FILE_CAP")
    try:text=body.decode("utf-8","strict")
    except UnicodeError:raise Hold("USE_TEXT_UTF8") from None
    need("\x00" not in text,"USE_TEXT_NUL")
    # Quote pair, exact target family, bounded suffix; never interpret escapes,
    # templates, comments, regexes, JSX or arbitrary JS. No source content returned.
    pattern=re.compile(r"(?P<q>['\"])(?P<s>"+re.escape(name)+r"(?:/[^'\"\\\r\n]{0,250})?)(?P=q)")
    found={}
    for m in pattern.finditer(text):
        spec=m.group("s")
        if not request_safe(name,spec):
            # Explicit unsupported target-shaped text, not arbitrary acceptance.
            key=(None,"UNSUPPORTED_LITERAL_TEXT")
        else:
            before=text[max(0,m.start()-256):m.start()]
            if re.search(r"\brequire\s*[.]\s*resolve\s*\(\s*$",before):kind="CJS_RESOLVE_TEXT"
            elif re.search(r"\brequire\s*\(\s*$",before):kind="CJS_REQUIRE_TEXT"
            elif re.search(r"\bimport\s*\(\s*$",before):kind="ESM_DYNAMIC_TEXT"
            elif re.search(r"\b(?:from|import)\s*$",before):kind="ESM_STATIC_TEXT"
            else:kind="OTHER_QUOTED_TEXT"
            key=(spec,kind)
        found[key]=found.get(key,0)+1
        need(sum(found.values())<=4096 and len(found)<=REQUEST_CAP,"USE_LITERAL_CAP")
    return found, name in text
def body_exact(f,read_body,budget):
    need(f["size"]<=FILE_CAP and budget[0]+f["size"]<=CAP,"USE_BYTE_CAP")
    b=read_body(f["path"])
    need(type(b)is bytes and len(b)==f["size"] and sha(b)==f["sha256"],"USE_BODY_PIN")
    budget[0]+=len(b);return b
def candidates(u,s,files,read_body,*,fixture_only=False):
    """Pure source observation; actual caller must bind explicit fresh authority."""
    need(type(fixture_only)is bool and fixture_only is True,"ACTUAL_USE_SITE_UNBOUND")
    return _candidate_shape(u,s,files,read_body)
def _candidate_shape(u,s,files,read_body):
    # Actual route would call only through separately reviewed custody/owner
    # adapter. No effects here; read_body is external and must be nofollow,
    # bounded, current held bytes with fresh exact whole-plan verification.
    rows,selected=inventory(u,s,files)
    edges={x["source"].removesuffix("/package.json"):x for x in u["rows"] if x["ordinal"]!=249}
    need(len(edges)==9,"USE_OWNER_SCOPE")
    budget=[0];out=[];summary=[];total_files=0
    for owner,x in sorted(edges.items()):
        hits={};text_ref=False;read_count=0;unsupported=0;unclassified=0
        for f in sorted(selected[owner],key=lambda v:v["path"]):
            p=f["path"];low=p.lower()
            if not low.endswith(EXTENSIONS) or low.endswith(DECL_EXTENSIONS):continue
            body=body_exact(f,read_body,budget);total_files+=1;read_count+=1
            z,found=literal_occurrences(body,x["specifier"]);text_ref|=found
            for (spec,kind),count in z.items():
                if spec is None:unsupported+=count;continue
                if kind=="OTHER_QUOTED_TEXT":unclassified+=count;continue
                # Same exact source directory + kind + specifier shares nearest
                # parent search scope. Retain representative actual source leaf,
                # count all text hints, never claim actual use.
                key=(posixpath.dirname(p),spec,kind)
                if key not in hits:hits[key]={"ordinal":x["ordinal"],"source_path":p,"source_sha256":f["sha256"],"specifier":spec,"kind":kind,"occurrences":0}
                hits[key]["occurrences"]+=count
                need(len(hits)+len(out)<=REQUEST_CAP,"USE_REQUEST_CAP")
        out+=list(hits.values())
        summary.append({"ordinal":x["ordinal"],"owner_file_count":len(selected[owner]),"eligible_text_files_read":read_count,"literal_candidate_count":len(hits),"unsupported_text_count":unsupported,"other_quoted_text_count":unclassified,"target_text_seen":text_ref,"actual_use_site_complete":False})
    native=u["exact_native_leaf"];x=next(z for z in u["rows"] if z["ordinal"]==native["ordinal"])
    leaf=x["target"]["path"]+"/"+native["relative"]
    need(rows.get(leaf)=={"path":leaf,"size":native["bytes"],"sha256":native["sha256"],"mode":native["mode"]},"USE_NATIVE_LEAF")
    special={"ordinal":native["ordinal"],"source_path":x["source"],"source_sha256":rows[x["source"]]["sha256"],"specifier":"@esbuild/linux-x64/bin/esbuild","kind":"FIXED_NATIVE_LEAF_RESOLVE_ONLY","occurrences":0}
    need(total_files<=FILE_COUNT and budget[0]<=CAP and len(out)<REQUEST_CAP,"USE_TOTAL_CAP")
    return {"schema":"USE_SITE_LITERAL_CANDIDATES_PRIVATE_R001","rows":sorted([*out,special],key=lambda z:(z["ordinal"],z["source_path"],z["specifier"],z["kind"])),"summary":sorted(summary,key=lambda z:z["ordinal"]),"bytes_read":budget[0],"files_read":total_files,"actual_use_site_complete":False,"package_execution":False,"authority":False}
def declaration_shape(raw,manifest_pin,file_index,owner):
    """Bounded source declaration diagnostic only; no TypeScript semantics."""
    need(type(raw)is bytes and 0<len(raw)<=65536 and h(manifest_pin) and sha(raw)==manifest_pin,"USE_DECLARATION_PIN")
    def pairs(seq):
        out={}
        for k,v in seq:need(k not in out,"USE_DECLARATION_DUP");out[k]=v
        return out
    def bad(_):raise Hold("USE_DECLARATION_JSON")
    try:o=json.loads(raw.decode("utf8","strict"),object_pairs_hook=pairs,parse_float=bad,parse_constant=bad)
    except (ValueError,UnicodeError,RecursionError) as x:raise Hold("USE_DECLARATION_JSON") from None
    need(type(o)is dict and o.get("name")=="ts-interface-checker" and o.get("version")=="0.1.13" and owner=="node_modules/ts-interface-checker","USE_DECLARATION_ID")
    fields=[k for k in ("types","typings") if k in o]
    result={"ordinal":249,"fields":fields,"shape":"ABSENT","value_sha256":None,"exact_leaf":False,"extensionless_dts_candidate":False,"extensionless_index_dts_candidate":False,"actual_typescript_resolution":False,"authority":False}
    if not fields:return result
    if len(fields)==2 and o[fields[0]]!=o[fields[1]]:result["shape"]="CONFLICTING";return result
    v=o[fields[0]]
    if type(v)is not str or not v or len(v)>1024:result["shape"]="NOT_BOUNDED_STRING";return result
    try:result["value_sha256"]=sha(v.encode("utf8","strict"))
    except UnicodeError:result["shape"]="UNSAFE_PATH";return result
    v=v.removeprefix("./")
    try:rel(v)
    except Hold:result["shape"]="UNSAFE_PATH";return result
    p=owner+"/"+v
    result["exact_leaf"]=p in file_index
    if v.endswith(DECL_EXTENSIONS):result["shape"]="EXPLICIT_DECLARATION_SUFFIX"
    elif "." not in v.rsplit("/",1)[-1]:
        result["shape"]="EXTENSIONLESS_TEXT"
        result["extensionless_dts_candidate"]=p+".d.ts" in file_index
        result["extensionless_index_dts_candidate"]=p+"/index.d.ts" in file_index
    else:result["shape"]="OTHER_SUFFIX"
    return result
def actual_dispatch(*a,**k):raise Hold("ACTUAL_USE_SITE_UNBOUND")
