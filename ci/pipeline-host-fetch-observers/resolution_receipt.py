"""Independent bounded receipt-shape parser for selected Node resolve-only lane."""
import hashlib,json,math,posixpath,re
ACTUAL_RESOLUTION_AUTHORITY=None
ROOT="/project/frontend"
SCOPE_SHA="fb16c24b48b48b7517e4accaba9c7b3e34cd4774ad924631d27f34b7629d8536"
SCOPE_BYTES=165144
MAX_OUT=262144
MAX_CUSTODY=48*1024*1024
class Hold(ValueError):pass
def need(x,why):
    if not x:raise Hold(why)
def sha(b):return hashlib.sha256(b).hexdigest()
def canon(o):return json.dumps(o,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def h(x):return type(x)is str and re.fullmatch("[a-f0-9]{64}",x) is not None
def shape(x,keys,why):need(type(x)is dict and x.keys()==set(keys),why)
def integer(x,lo,hi):return type(x)is int and lo<=x<=hi
def rel(x):
    need(type(x)is str and 1<=len(x)<=1024 and all(re.fullmatch(r"[A-Za-z0-9_@+.,~!#$%&'=() -]{1,255}",p) is not None and p not in (".","..") for p in x.split("/")),"PATH")
    return x
def parse(raw,cap,max_nodes):
    need(type(raw)is bytes and 1<=len(raw)<=cap,"BYTE_CAP")
    def pairs(x):
        out={}
        for k,v in x:
            need(k not in out,"DUPLICATE_KEY");out[k]=v
        return out
    def num(s):
        need(len(s)<=21,"NUMBER");return int(s)
    def refuse(_):raise Hold("NUMBER")
    try:o=json.loads(raw.decode("utf-8","strict"),object_pairs_hook=pairs,parse_int=num,parse_float=refuse,parse_constant=refuse)
    except Hold:raise
    except (ValueError,TypeError,RecursionError,OverflowError):raise Hold("JSON") from None
    nodes=0;stack=[(o,0)]
    while stack:
        x,d=stack.pop();nodes+=1;need(nodes<=max_nodes and d<=32,"JSON_COMPLEXITY")
        if type(x)is dict:stack.extend((k,d+1) for k in x);stack.extend((v,d+1) for v in x.values())
        elif type(x)is list:stack.extend((v,d+1) for v in x)
        elif type(x)is str:need(not any(0xd800<=ord(c)<=0xdfff for c in x),"SURROGATE")
    return o
def scope(raw):
    need(type(raw)is bytes and len(raw)==SCOPE_BYTES and sha(raw)==SCOPE_SHA,"SCOPE_PIN")
    o=parse(raw,262144,50000)
    need(o["schema"]=="PROVISIONAL_NODE_RESOLUTION_SCOPE_R001" and o["actual_authority"] is False and len(o["paths"])==225 and len(o["probes"])==354 and len(o["absence_probes"])==77 and len(o["source_files"])==18,"SCOPE_COUNT")
    return o
def plan(nonce):
    need(h(nonce),"NONCE")
    scratch="/tmp/jbravo-qa-"+nonce
    return {"argv":["/usr/local/bin/node","--no-global-search-paths","--experimental-import-meta-resolve","/review/resolve-only.mjs"],
            "cwd":ROOT,"env":{"HOME":scratch,"TMPDIR":scratch,"PATH":"/usr/local/bin:/usr/bin:/bin","LANG":"C.UTF-8","CI":"1","NODE_DISABLE_COMPILE_CACHE":"1"},
            "stdin":"CLOSED_NO_TTY","network":"NONE_REQUIRED","launch_allowed":False}
def owner_path(path,packages):
    matches=[x for x in packages if path.startswith(x+"/")]
    return max(matches,key=len) if matches else None
def custody(raw,pin,s,tree,run,claim):
    need(type(raw)is bytes and h(pin) and sha(raw)==pin and all(h(v) for v in (tree,run,claim)),"CUSTODY_PIN")
    c=parse(raw,MAX_CUSTODY,3500000)
    shape(c,("schema","scope_sha256","tree_receipt_sha256","test_scope_sha256","run_sha256","claim_sha256","dirs","files","authority"),"CUSTODY_SCHEMA")
    need(c["schema"]=="NODE_RESOLUTION_CUSTODY_SHAPE_R001" and c["scope_sha256"]==SCOPE_SHA and c["tree_receipt_sha256"]==tree and c["test_scope_sha256"]==s["test_scope_sha256"] and c["run_sha256"]==run and c["claim_sha256"]==claim and c["authority"] is False,"CUSTODY_BIND")
    need(type(c["dirs"])is list and 1<=len(c["dirs"])<=160001 and type(c["files"])is list and 243<=len(c["files"])<=80018,"CUSTODY_CAP")
    ids=set();dirs={};files={};ordered=[];packages={p["path"] for p in s["paths"]}
    src={r["path"].removeprefix("frontend/"):r for r in s["source_files"]}
    def identity(r):
        for k in ("device","inode"):
            need(type(r[k])is str and re.fullmatch(r"[1-9][0-9]{0,19}",r[k]) is not None and int(r[k])<2**64,"CUSTODY_ID")
        pair=(r["device"],r["inode"]);need(pair not in ids,"CUSTODY_ALIAS");ids.add(pair)
        need(integer(r["uid"],0,2**32-1) and integer(r["gid"],0,2**32-1) and integer(r["mode"],0,0o777),"CUSTODY_MODE")
    for r in c["dirs"]:
        shape(r,("path","device","inode","uid","gid","mode"),"CUSTODY_DIR")
        p=r["path"]
        if p!="":rel(p)
        need(p not in dirs,"CUSTODY_DUPLICATE");identity(r);dirs[p]=r
    prev="";required_dirs={""};physical_bytes=0
    for r in c["files"]:
        shape(r,("path","device","inode","uid","gid","mode","size","sha256","nlink"),"CUSTODY_FILE")
        p=rel(r["path"]);need(p>prev and p not in files and integer(r["size"],0,32*1024*1024) and h(r["sha256"]) and integer(r["nlink"],1,1),"CUSTODY_FILE")
        need(p not in dirs,"CUSTODY_CROSS_KIND_PATH")
        identity(r);prev=p
        if p in src:need(r["size"]==src[p]["bytes"] and r["sha256"]==src[p]["sha256"],"SOURCE_FILE_PIN")
        else:
            need(owner_path(p,packages)is not None and r["mode"]==0o400,"PACKAGE_FILE_SCOPE")
            physical_bytes+=r["size"];need(physical_bytes<=512*1024*1024,"PHYSICAL_CAP")
        parts=p.split("/")
        required_dirs.update("/".join(parts[:i]) for i in range(1,len(parts)))
        files[p]=len(ordered);ordered.append(r)
    need(dirs.keys()==required_dirs and all(p in dirs for p in packages) and src.keys()<=files.keys(),"CUSTODY_SET")
    for p in packages:
        i=files.get(p+"/package.json");need(i is not None and 1<=ordered[i]["size"]<=65536,"PACKAGE_JSON_SET")
    return ordered,files,packages

LOAD_STATUSES={"RESOLVED_TARGET_FILE","EXPORTS_BLOCKED","MODULE_NOT_FOUND_NOT_ABSENCE","DIRECTORY_IMPORT_UNSUPPORTED","PACKAGE_CONFIG_REFUSED","UNCLASSIFIED_LOADER_HOLD","CORE_COLLISION_HOLD","NONFILE_RESULT_HOLD","OUTSIDE_TARGET_HOLD","RESOLVED_FILE_UNQUALIFIED","MANIFEST_EXPORT_OTHER_FILE"}
def project(raw,scope_raw,custody_raw,custody_sha,tree_sha,run_sha,claim_sha):
    """Independent projection of supplied bytes; never verified actual runtime."""
    s=scope(scope_raw);ordered,files,packages=custody(custody_raw,custody_sha,s,tree_sha,run_sha,claim_sha)
    need(type(raw)is bytes and 2<=len(raw)<=MAX_OUT+1 and raw.endswith(b"\n") and b"\n" not in raw[:-1],"OUTPUT_FRAME")
    o=parse(raw[:-1],MAX_OUT,100000)
    shape(o,("schema","scope_sha256","custody_sha256","tree_receipt_sha256","test_scope_sha256","run_sha256","claim_sha256","node_version","mount_proof","rows","absence_rows","modeled_bindings","root_bindings","test_direct_probes","optional_edges_unqualified","actual_resolution_qualified","authority"),"OUTPUT_SCHEMA")
    need(o["schema"]=="NODE_RESOLUTION_OBSERVED_SHAPE_R001" and o["scope_sha256"]==SCOPE_SHA and o["custody_sha256"]==custody_sha and o["tree_receipt_sha256"]==tree_sha and o["test_scope_sha256"]==s["test_scope_sha256"] and o["run_sha256"]==run_sha and o["claim_sha256"]==claim_sha and o["node_version"]=="26.15.1" and o["actual_resolution_qualified"] is False and o["authority"] is False,"OUTPUT_BIND")
    m=o["mount_proof"];shape(m,("sha256","source_mount","package_mount","review_mount","all_readonly_noexec"),"RESOLUTION_MOUNT")
    ids=[m[k] for k in ("source_mount","package_mount","review_mount")]
    need(h(m["sha256"]) and m["all_readonly_noexec"] is True and all(type(x)is str and re.fullmatch("[1-9][0-9]{0,19}",x) for x in ids) and len(set(ids))==3,"RESOLUTION_MOUNT")
    for k,v in (("modeled_bindings",331),("root_bindings",13),("test_direct_probes",4),("optional_edges_unqualified",85)):need(integer(o[k],v,v),"OUTPUT_COUNT")
    need(type(o["rows"])is list and len(o["rows"])==len(s["probes"])==354,"ROW_COUNT")
    counts={k:{} for k in ("cjs","esm","manifest_cjs","type_status","search_status")};seen={}
    def bump(k,v):counts[k][v]=counts[k].get(v,0)+1
    def file_index(i,target):
        need(integer(i,0,len(ordered)-1) and owner_path(ordered[i]["path"],packages)==target,"FILE_OWNER")
    for probe,row in zip(s["probes"],o["rows"]):
        shape(row,("ordinal","target_index","nearest_index","package_json_index","search_status","search_sha256","has_exports","type_status","type_file_index","cjs","esm","manifest_cjs"),"ROW_SCHEMA")
        target=probe["target_index"];tp=s["paths"][target]["path"];json_i=files[tp+"/package.json"]
        need(integer(row["ordinal"],probe["ordinal"],probe["ordinal"]) and integer(row["target_index"],target,target) and integer(row["nearest_index"],target,target) and integer(row["package_json_index"],json_i,json_i) and type(row["has_exports"])is bool,"ROW_BIND")
        search=row["search_status"];need(search in ("MATCH","CORE_COLLISION_HOLD"),"SEARCH_STATUS")
        if search=="MATCH":need(row["search_sha256"]==sha(canon(probe["search"])),"SEARCH_PIN")
        else:need(row["search_sha256"] is None,"SEARCH_CORE")
        ts=row["type_status"]
        need(ts in ("NO_DECLARATION_FIELD","DECLARATION_PATH_UNQUALIFIED","DECLARED_FILE_PRESENT"),"TYPE_STATUS")
        if ts=="DECLARED_FILE_PRESENT":file_index(row["type_file_index"],tp)
        else:need(row["type_file_index"] is None,"TYPE_FILE")
        prev=(row["has_exports"],ts,row["type_file_index"])
        need(target not in seen or seen[target]==prev,"PACKAGE_SHAPE_DRIFT");seen[target]=prev
        bump("type_status",ts);bump("search_status",search)
        for k in ("cjs","esm","manifest_cjs"):
            a=row[k];shape(a,("status","file_index"),"LOADER_SCHEMA")
            status=a["status"];need(type(status)is str and status in LOAD_STATUSES,"LOADER_STATUS")
            need((status!="NONFILE_RESULT_HOLD" or k=="esm") and (status!="MANIFEST_EXPORT_OTHER_FILE" or k=="manifest_cjs") and (status!="CORE_COLLISION_HOLD" or k in ("cjs","esm")),"LOADER_STATUS_CONTEXT")
            if status=="RESOLVED_TARGET_FILE":
                file_index(a["file_index"],tp)
                if k=="manifest_cjs":need(a["file_index"]==json_i,"MANIFEST_EXPORT_DRIFT")
            else:need(a["file_index"] is None,"LOADER_FILE")
            if k in ("cjs","esm"):
                need((status=="CORE_COLLISION_HOLD")== (search=="CORE_COLLISION_HOLD"),"CORE_BIND")
            bump(k,status)
    # The same pinned custody must itself contain no candidate directory/file
    # in any modeled absence search. Actual loader codes are separate evidence.
    raw_c=parse(custody_raw,MAX_CUSTODY,3500000)
    dirs={r["path"] for r in raw_c["dirs"]}
    need(type(o["absence_rows"])is list and len(o["absence_rows"])==77,"ABSENCE_COUNT")
    ac={k:{} for k in ("cjs","esm")}
    for probe,row in zip(s["absence_probes"],o["absence_rows"]):
        shape(row,("ordinal","optional_ordinal","physical","search_sha256","cjs","esm"),"ABSENCE_ROW")
        need(integer(row["ordinal"],probe["ordinal"],probe["ordinal"]) and integer(row["optional_ordinal"],probe["optional_ordinal"],probe["optional_ordinal"]) and row["physical"]=="SEARCH_DIRS_ABSENT" and row["search_sha256"]==sha(canon(probe["search"])),"ABSENCE_BIND")
        need(probe["source"] in files,"ABSENCE_SOURCE")
        for search in probe["search"]:
            if search.startswith(ROOT+"/"):
                rp=search[len(ROOT)+1:]+"/"+probe["package"];need(rp not in dirs and rp not in files,"ABSENCE_CUSTODY")
            else:need(search in ("/project/node_modules","/node_modules"),"ABSENCE_SEARCH")
        for k in ("cjs","esm"):
            v=row[k];need(type(v)is str and v in ("MODULE_NOT_FOUND_OBSERVED","UNEXPECTED_RESOLUTION_HOLD","OTHER_LOADER_REFUSAL_HOLD"),"ABSENCE_STATUS")
            ac[k][v]=ac[k].get(v,0)+1
    return {"status":"RESOLUTION_RECEIPT_SHAPE_REVIEW_HOLD","resolution_receipt_sha256":sha(raw),
            "scope_sha256":SCOPE_SHA,"custody_sha256":custody_sha,"tree_receipt_sha256":tree_sha,
            "test_scope_sha256":s["test_scope_sha256"],"modeled_lookups":331,"required_edges":344,
            "test_direct_probes":4,"physical_paths":225,"optional_edges_unqualified":85,
            "counts":counts,"mount_proof_sha256":sha(canon(m)),"readonly_noexec_mount_roles":3,"positive_probes":354,"absence_probes":77,"absence_counts":ac,"actual_resolution_qualified":False,"actual_engine_qualified":False,
            "actual_process_closure":False,"actual_no_package_import_verified":False,"authority":False}
def hold_projection(raw,exit_code):
    """Typed refusal only; no raw output or process ownership inferred."""
    need(integer(exit_code,2,2) and type(raw)is bytes and 2<=len(raw)<=512 and raw.endswith(b"\n") and b"\n" not in raw[:-1],"HOLD_FRAME")
    o=parse(raw[:-1],512,100)
    if o=={"status":"HOLD_RESOLUTION_UNBOUND","authority":False} and o["authority"] is False:
        return {"status":"HOLD_RESOLUTION_UNBOUND","actual_process_closure":False,"authority":False}
    shape(o,("status","stage","ordinal","authority"),"HOLD_SCHEMA")
    need(o["status"]=="HOLD_RESOLUTION_NO_RETRY" and o["authority"] is False,"HOLD_STATUS")
    stages=("CONTEXT","SCOPE_CUSTODY","SOURCE_FILES","PACKAGE_FILES","NEAREST_SEARCH","CJS_RESOLVE","ESM_RESOLVE","MANIFEST_EXPORT","OPTIONAL_ABSENCE","OUTPUT")
    need(o["stage"] in stages,"HOLD_STAGE")
    if o["stage"] in ("CONTEXT","SCOPE_CUSTODY","SOURCE_FILES","OUTPUT"):need(o["ordinal"] is None,"HOLD_ORDINAL")
    elif o["stage"]=="PACKAGE_FILES":need(integer(o["ordinal"],0,224),"HOLD_ORDINAL")
    elif o["stage"]=="OPTIONAL_ABSENCE":need(integer(o["ordinal"],0,76),"HOLD_ORDINAL")
    else:need(integer(o["ordinal"],0,353),"HOLD_ORDINAL")
    return {**o,"actual_process_closure":False}
def lane_link(projection,material_evidence,phase_terminal_sha):
    """Shape-only continuity. Native ABI is deliberately not a resolver prerequisite."""
    need(type(projection)is dict and projection.get("status")=="RESOLUTION_RECEIPT_SHAPE_REVIEW_HOLD" and projection.get("actual_resolution_qualified") is False and projection.get("authority") is False and projection.get("positive_probes")==354 and projection.get("absence_probes")==77 and h(projection.get("resolution_receipt_sha256")),"LANE_PROJECTION")
    shape(material_evidence,("tree_receipt_sha256","plan_sha256","inventory_sha256","files","dirs","bytes","omitted","original","historical_descendants","actual_abi","authority"),"LANE_MATERIAL")
    need(material_evidence["tree_receipt_sha256"]==projection["tree_receipt_sha256"] and material_evidence["plan_sha256"]=="433eef7e85839aa162b7d2b96a819b60116fb3c2cd243c282293c53909ebdbf6" and material_evidence["inventory_sha256"]=="be5b6ee5e17c4a69adbcb4074c09e58321c303c849ec2c3de23796c2f7a3dc21" and h(phase_terminal_sha),"LANE_TREE_BIND")
    need(all(integer(material_evidence[k],v,v) for k,v in (("files",8084),("dirs",931),("bytes",102935050),("omitted",2),("original",8086))) and material_evidence["historical_descendants"]=="UNKNOWN" and material_evidence["actual_abi"] is False and material_evidence["authority"] is False,"LANE_MATERIAL")
    return {"status":"NODE_RESOLUTION_LANE_LINK_HOLD","tree_receipt_sha256":projection["tree_receipt_sha256"],"test_scope_sha256":projection["test_scope_sha256"],"resolution_receipt_sha256":projection["resolution_receipt_sha256"],"phase_terminal_sha256":phase_terminal_sha,"plan_sha256":material_evidence["plan_sha256"],"inventory_sha256":material_evidence["inventory_sha256"],"positive_probes":354,"absence_probes":77,"actual_resolution_qualified":False,"actual_engine_qualified":False,"actual_process_closure":False,"actual_abi":False,"authority":False}
def actual_dispatch(*a,**kw):raise Hold("ACTUAL_RESOLUTION_AUTHORITY_UNBOUND")
