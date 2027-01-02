"""Pure package.json declaration binding to frozen provisional graph and R006 receipts."""
import hashlib,json,math,re
ACTUAL_MATERIALIZATION_ADMISSION=None
SCOPE_SHA="f11115954606376160895de18e3344f2bf09ee17fe0dbcea1b4ad18e9c07be55"
SCOPE_BYTES=171154
NODE_TARGET="26.15.1"
FIELDS=("dependencies","optionalDependencies","peerDependencies","peerDependenciesMeta","acceptDependencies","engines","os","cpu","libc")
RELATIONS=FIELDS[:4]
PACKAGE=r"(?:@[a-z0-9._-]+/)?[a-z0-9._-]+"
LIFECYCLE=("preinstall","install","postinstall","prepare","prepublish","prepublishOnly","prepack","postpack","dependencies")
MAX_JSON=65536
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def sha(b):return hashlib.sha256(b).hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def h(x):return type(x)is str and re.fullmatch("[a-f0-9]{64}",x) is not None
def exact(x,y):
    return type(x)is type(y) and (x.keys()==y.keys() and all(exact(x[k],y[k]) for k in y) if type(x)is dict else len(x)==len(y) and all(exact(a,b) for a,b in zip(x,y)) if type(x)is list else x==y)
def strict_json(raw,cap=MAX_JSON):
    need(type(raw)is bytes and 1<=len(raw)<=cap,"JSON_CAP")
    def pairs(items):
        o={}
        for k,v in items:
            need(k not in o,"JSON_DUPLICATE");o[k]=v
        return o
    def integer(s):
        need(len(s)<=21,"JSON_NUMBER");return int(s)
    def finite(s):
        need(len(s)<=100,"JSON_NUMBER");v=float(s);need(math.isfinite(v),"JSON_NUMBER");return v
    def reject(_):raise Hold("JSON_NUMBER")
    try:o=json.loads(raw.decode("utf-8","strict"),object_pairs_hook=pairs,parse_int=integer,parse_float=finite,parse_constant=reject)
    except Hold:raise
    except (ValueError,TypeError,RecursionError,OverflowError):raise Hold("JSON_PARSE") from None
    need(type(o)is dict,"JSON_OBJECT")
    # Reject escaped surrogate halves and unusual depth/field volume as data.
    nodes=0;stack=[(o,0)]
    while stack:
        x,depth=stack.pop();nodes+=1
        need(nodes<=100000 and depth<=32,"JSON_COMPLEXITY")
        if type(x)is dict:stack.extend((k,depth+1) for k in x);stack.extend((v,depth+1) for v in x.values())
        elif type(x)is list:stack.extend((v,depth+1) for v in x)
        elif type(x)is str:need(not any(0xd800<=ord(c)<=0xdfff for c in x),"JSON_SURROGATE")
    return o
def part_path(x):
    need(type(x)is str and 1<=len(x)<=1024 and all(re.fullmatch(r"[A-Za-z0-9_@+.,~!#$%&'=() -]{1,255}",p) is not None and p not in (".","..") for p in x.split("/")),"PATH")
    return x
def rel_value(k,x):
    if k in ("os","cpu","libc"):
        need(type(x)is list and 1<=len(x)<=64 and all(type(v)is str and re.fullmatch(r"!?[a-zA-Z0-9_-]{1,32}",v) for v in x) and len(set(x))==len(x),"PLATFORM_DECLARATION")
    else:
        need(type(x)is dict and len(x)<=512,"DECLARATION_MAP")
        for n,v in x.items():
            need(type(n)is str and re.fullmatch(PACKAGE,n),"DECLARATION_KEY")
            if k=="peerDependenciesMeta":need(type(v)is dict and set(v)=={"optional"} and type(v["optional"])is bool,"PEER_META_DECLARATION")
            else:need(type(v)is str and 1<=len(v)<=256 and not any(ord(c)<32 or ord(c)==127 for c in v),"DECLARATION_VALUE")
def bins(obj,name):
    x=obj.get("bin",{})
    if type(x)is str:x={name.split("/")[-1]:x}
    need(type(x)is dict and len(x)<=32,"BIN_TYPE")
    result={}
    for k,v in x.items():
        part_path(k);need("/" not in k and type(v)is str,"BIN_TYPE")
        if v.startswith("./"):v=v[2:]
        part_path(v);result[k]=v
    return result
def scope_entry(raw,location):
    need(type(raw)is bytes and len(raw)==SCOPE_BYTES and sha(raw)==SCOPE_SHA,"SCOPE_PIN")
    q=strict_json(raw,262144)
    need(set(q)=={"schema","actual_authority","identities","locations"} and q["schema"]=="PROVISIONAL_PACKAGE_DECLARATION_SCOPE_R001" and q["actual_authority"] is False,"SCOPE_SCHEMA")
    need(type(q["locations"])is list and len(q["locations"])==225 and type(q["identities"])is list and len(q["identities"])==223,"SCOPE_COUNT")
    l=[x for x in q["locations"] if x["path"]==location]
    need(len(l)==1,"SCOPE_LOCATION")
    e=[x for x in q["identities"] if (x["name"],x["version"])==(l[0]["name"],l[0]["version"])]
    need(len(e)==1,"SCOPE_IDENTITY")
    return e[0]
def archive_bind(record,receipt,expected,location,raw):
    need(type(record)is dict and set(record)=={"location","name","version","resolved","integrity","compressed_bytes","relations","bin","native"},"R006_RECORD")
    need(all(type(record[k])is str and record[k]==expected[k] for k in ("name","version","integrity","resolved")) and record["location"]==location and type(record["compressed_bytes"])is int and 18<=record["compressed_bytes"]<=16*1024*1024,"ARCHIVE_SCOPE")
    need(type(receipt)is dict and set(receipt)=={"location","name","version","archive_sha256","files","bins","native","scripts_executed","abi_qualified","materialized"},"R006_RECEIPT")
    need(all(receipt[k]==record[k] for k in ("location","name","version")) and h(receipt["archive_sha256"]) and all(receipt[k] is False for k in ("scripts_executed","abi_qualified","materialized")),"R006_RECEIPT")
    need(type(receipt["files"])is tuple and 1<=len(receipt["files"])<=80000,"RECEIPT_FILES")
    leafs={}
    for row in receipt["files"]:
        need(type(row)is tuple and len(row)==4,"RECEIPT_FILE")
        path,size,digest,executable=row
        part_path(path);need(path not in leafs and type(size)is int and 0<=size<=32*1024*1024 and h(digest) and type(executable)is bool,"RECEIPT_FILE")
        need("node_modules" not in path.split("/") and path.split("/")[-1] not in ("npm-shrinkwrap.json","package-lock.json"),"HIDDEN_BUNDLE")
        leafs[path]=(size,digest,executable)
    need(leafs.get("package.json")== (len(raw),sha(raw),False),"PACKAGE_JSON_RECEIPT_BIND")
    need(type(record["native"])is dict and exact(record["native"],receipt["native"]) and all(type(k)is str and k in leafs and h(v) and leafs[k][1]==v for k,v in record["native"].items()),"R006_NATIVE_BIND")
    return leafs
def project(raw,scope_raw,location,record,receipt):
    """Exact public scope + supplied R006 receipt, not actual SRI/filesystem verification."""
    return project_entry(raw,scope_entry(scope_raw,location),location,record,receipt,SCOPE_SHA)
def project_entry(raw,expected,location,record,receipt,scope_sha):
    """Common byte projection; fixture callers only use separate fictional identities."""
    need(h(scope_sha),"SCOPE_DIGEST")
    obj=strict_json(raw)
    need(type(obj.get("name"))is str and obj["name"]==expected["name"] and type(obj.get("version"))is str and obj["version"]==expected["version"],"PACKAGE_JSON_IDENTITY")
    leafs=archive_bind(record,receipt,expected,location,raw)
    need(not any(k in obj for k in ("workspaces","bundleDependencies","bundledDependencies")) and not any(obj.get(k,False) is not False for k in ("_hasShrinkwrap","hasShrinkwrap","_shrinkwrap")),"BUNDLE_DECLARATION")
    fields={};holds=set()
    for k in FIELDS:
        observed=expected["fields"][k]; present=k in obj
        if present:rel_value(k,obj[k]) # explicit null is refused
        actual=obj.get(k)
        if observed is None:
            fields[k]="UNPROJECTED_PRESENT" if present else "ACTUAL_ABSENCE_OBSERVED"
            if present:holds.add("UNPROJECTED_METADATA")
        elif exact(actual,observed):
            fields[k]="MATCH"
        else:
            fields[k]="MISMATCH";holds.add("DECLARATION_DRIFT")
    need(type(record["relations"])is dict and set(record["relations"])==set(RELATIONS) and all(exact(record["relations"][k],obj.get(k)) for k in RELATIONS),"R006_RELATION_BIND")
    if set(obj.get("dependencies",{}))&set(obj.get("optionalDependencies",{})):holds.add("OPTIONAL_OVERRIDE_REVIEW")
    if "acceptDependencies" in obj:holds.add("ACCEPT_DEPENDENCIES_REVIEW")
    actual_bins=bins(obj,expected["name"])
    need(exact(actual_bins,record["bin"]) and exact(actual_bins,receipt["bins"]) and set(actual_bins.values())<=leafs.keys(),"R006_BIN_BIND")
    if expected["bin_observed"]:
        b=bins({"bin":expected["bin_value"]} if expected["bin_value"] is not None else {},expected["name"])
        if not exact(b,actual_bins):holds.add("BIN_DRIFT")
        bin_state="MATCH" if exact(b,actual_bins) else "MISMATCH"
    else:
        bin_state="UNPROJECTED_PRESENT" if actual_bins else "ACTUAL_ABSENCE_OBSERVED"
        if actual_bins:holds.add("BIN_UNPROJECTED_REVIEW")
    scripts=obj.get("scripts",{})
    need(type(scripts)is dict and len(scripts)<=256 and all(type(k)is str and 1<=len(k)<=128 and type(v)is str and len(v)<=8192 for k,v in scripts.items()),"SCRIPTS_TYPE")
    sd=sha(canonical(scripts))
    if expected["scripts_present"] is not None and expected["scripts_present"] is not bool(scripts):holds.add("SCRIPT_PRESENCE_DRIFT")
    if expected["scripts_sha256"] is not None and expected["scripts_sha256"]!=sd:holds.add("SCRIPT_DIGEST_DRIFT")
    lifecycle=[k for k in LIFECYCLE if k in scripts]
    gyp=obj.get("gypfile",False);need(type(gyp)is bool,"GYPFILE_TYPE")
    install_flag=obj.get("hasInstallScript",False);need(type(install_flag)is bool,"INSTALL_FLAG_TYPE")
    if gyp or install_flag or "binding.gyp" in leafs or expected["install_script"] is True or any(k in scripts for k in ("preinstall","install","postinstall","prepare","dependencies")):
        holds.add("INSTALL_BEHAVIOR_REVIEW")
    if "devDependencies" in obj:rel_value("devDependencies",obj["devDependencies"])
    dev=obj.get("devDependencies",{})
    # No claim runtime resolution or engine satisfaction; no script contents emitted.
    return {"status":"PACKAGE_DECLARATION_REVIEW_HOLD","location":location,"scope_sha256":scope_sha,
            "name":expected["name"],"version":expected["version"],"integrity":expected["integrity"],
            "package_json_sha256":sha(raw),"archive_receipt_sha256":sha(canonical({**receipt,"files":[list(x) for x in receipt["files"]]})),
            "archive_sha256":receipt["archive_sha256"],"record_sha256":sha(canonical(record)),
            "fields":fields,"bin_key_present":"bin" in obj,"bin_state":bin_state,"bin_count":len(actual_bins),"bin_sha256":sha(canonical(actual_bins)),
            "scripts_count":len(scripts),"scripts_sha256":sd,"known_lifecycle":lifecycle,
            "dev_declarations_count":len(dev),"dev_declarations_sha256":sha(canonical(dev)),
            "holds":sorted(holds),"scripts_executed":False,"target_node":NODE_TARGET,
            "node_engine_qualified":False,"platform_qualified":False,"placement_qualified":False,
            "archive_identity_verified_here":False,"actual_materialization":False,"authority":False}
def refuse_dispatch(*a,**kw):raise Hold("ACTUAL_MATERIALIZATION_ADMISSION_UNBOUND")
