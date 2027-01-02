"""Strict independent receipt shape for bounded actual-use-site resolver profile."""
import posixpath,re
import resolution_receipt as rr
import use_site_probe as u
ACTUAL_USE_SITE_RECEIPT=None
KINDS=("CJS_REQUIRE_TEXT","CJS_RESOLVE_TEXT","ESM_STATIC_TEXT","ESM_DYNAMIC_TEXT","FIXED_NATIVE_LEAF_RESOLVE_ONLY")
STATUSES=tuple(sorted((rr.LOAD_STATUSES-{"CORE_COLLISION_HOLD","MANIFEST_EXPORT_OTHER_FILE"})|{"CORE_BUILTIN_OBSERVED"}))
DECL_SHAPES=("ABSENT","CONFLICTING","NOT_BOUNDED_STRING","UNSAFE_PATH","EXPLICIT_DECLARATION_SUFFIX","EXTENSIONLESS_TEXT","OTHER_SUFFIX")
MAX_OUT=262144
def need(x,k):rr.need(x,k)
def sha(b):return rr.sha(b)
def canon(o):return rr.canon(o)
def integer(x,a,b):return rr.integer(x,a,b)
def project(raw,use_raw,scope_raw,custody_raw,custody_sha,tree,run,claim):
    use,s=u.scope(use_raw,scope_raw);ordered,files,packages=rr.custody(custody_raw,custody_sha,s,tree,run,claim)
    need(type(raw)is bytes and 2<=len(raw)<=MAX_OUT+1 and raw.endswith(b"\n") and raw.count(b"\n")==1,"USE_OUTPUT_FRAME")
    o=rr.parse(raw[:-1],MAX_OUT,100000)
    rr.shape(o,("schema","scope_sha256","use_site_scope_sha256","custody_sha256","tree_receipt_sha256","test_scope_sha256","run_sha256","claim_sha256","node_version","mount_proof","rows","summary","declaration","files_read","bytes_read","actual_use_site_complete","package_execution","actual_abi","authority"),"USE_OUTPUT_SCHEMA")
    need(o["schema"]=="NODE_USE_SITE_OBSERVATION_R001" and o["scope_sha256"]==rr.SCOPE_SHA and o["use_site_scope_sha256"]==u.SCOPE_SHA and o["custody_sha256"]==custody_sha and o["tree_receipt_sha256"]==tree and o["test_scope_sha256"]==s["test_scope_sha256"] and o["run_sha256"]==run and o["claim_sha256"]==claim and o["node_version"]=="26.15.1" and all(o[k] is False for k in ("actual_use_site_complete","package_execution","actual_abi","authority")),"USE_OUTPUT_BIND")
    m=o["mount_proof"];rr.shape(m,("sha256","source_mount","package_mount","review_mount","all_readonly_noexec"),"USE_MOUNT")
    ids=[m[k] for k in ("source_mount","package_mount","review_mount")]
    need(rr.h(m["sha256"]) and m["all_readonly_noexec"] is True and all(type(x)is str and re.fullmatch("[1-9][0-9]{0,19}",x) for x in ids) and len(set(ids))==3,"USE_MOUNT")
    pfiles=[{k:r[k] for k in ("path","size","sha256","mode")} for r in ordered if rr.owner_path(r["path"],packages) is not None]
    _,selected=u.inventory(use,s,pfiles)
    targets={x["ordinal"]:x for x in use["rows"]};owners={x["ordinal"]:x["source"].removesuffix("/package.json") for x in use["rows"] if x["ordinal"]!=249}
    def eligible(f):
        low=f["path"].lower();return low.endswith(u.EXTENSIONS) and not low.endswith(u.DECL_EXTENSIONS)
    expect={i:[f for f in selected[p] if eligible(f)] for i,p in owners.items()}
    count=sum(len(x) for x in expect.values());size=sum(f["size"] for v in expect.values() for f in v)
    need(integer(o["files_read"],count,count) and integer(o["bytes_read"],size,size) and size<=u.CAP and all(f["size"]<=u.FILE_CAP for v in expect.values() for f in v),"USE_SCAN_BOUND")
    need(type(o["rows"])is list and 1<=len(o["rows"])<=u.REQUEST_CAP,"USE_ROW_COUNT")
    seen=set();order=[];public=[];nativ=0;counts={};per={i:0 for i in owners}
    for x in o["rows"]:
        rr.shape(x,("ordinal","source_path","source_sha256","specifier","kind","occurrences","outcome"),"USE_ROW")
        i=x["ordinal"];need(type(i)is int and i in owners,"USE_ROW_ORDINAL");target=targets[i]["target"]["path"];name=targets[i]["specifier"]
        src=rr.rel(x["source_path"]);spec=x["specifier"];kind=x["kind"]
        need(src in files and rr.owner_path(src,packages)==owners[i] and x["source_sha256"]==ordered[files[src]]["sha256"] and type(kind)is str and kind in KINDS and type(spec)is str and u.request_safe(name,spec),"USE_ROW_BIND")
        key=(i,posixpath.dirname(src),spec,kind);need(key not in seen,"USE_ROW_DUP");seen.add(key);order.append((i,src,spec,kind))
        special=kind=="FIXED_NATIVE_LEAF_RESOLVE_ONLY"
        if special:
            nativ+=1;need(i==146 and src==targets[i]["source"] and spec=="@esbuild/linux-x64/bin/esbuild" and integer(x["occurrences"],0,0),"USE_NATIVE_BIND")
        else:
            need(eligible(ordered[files[src]]) and integer(x["occurrences"],1,4096*max(1,len(expect[i]))),"USE_OCCURRENCES")
            per[i]+=1
        y=x["outcome"];rr.shape(y,("status","file_index"),"USE_OUTCOME");status=y["status"]
        need(type(status)is str and status in STATUSES,"USE_OUTCOME_STATUS")
        leaf_sha=None
        if status=="RESOLVED_TARGET_FILE":
            f=y["file_index"];need(integer(f,0,len(ordered)-1) and rr.owner_path(ordered[f]["path"],packages)==target,"USE_OUTCOME_TARGET")
            row=ordered[f];leaf_sha=row["sha256"]
            if special:
                n=use["exact_native_leaf"];need(row["path"]==target+"/"+n["relative"] and row["size"]==n["bytes"] and row["sha256"]==n["sha256"] and row["mode"]==n["mode"],"USE_NATIVE_BIND")
        else:
            need(y["file_index"] is None,"USE_OUTCOME_FILE")
            if status=="CORE_BUILTIN_OBSERVED":need(i==280 and spec=="punycode" and not special,"USE_CORE_BIND")
            if status=="NONFILE_RESULT_HOLD":need(kind.startswith("ESM_"),"USE_OUTCOME_CONTEXT")
        counts[status]=counts.get(status,0)+1
        public.append([i,KINDS.index(kind),STATUSES.index(status),sha(src.encode("ascii")),sha(spec.encode("ascii")),x["occurrences"],leaf_sha])
    need(nativ==1 and order==sorted(order),"USE_ROW_ORDER")
    summary=o["summary"];need(type(summary)is list and len(summary)==9,"USE_SUMMARY")
    for i,x in zip(sorted(owners),summary):
        rr.shape(x,("ordinal","owner_file_count","eligible_text_files_read","literal_candidate_count","unsupported_text_count","other_quoted_text_count","target_text_seen","actual_use_site_complete"),"USE_SUMMARY")
        need(integer(x["ordinal"],i,i) and integer(x["owner_file_count"],len(selected[owners[i]]),len(selected[owners[i]])) and integer(x["eligible_text_files_read"],len(expect[i]),len(expect[i])) and integer(x["literal_candidate_count"],per[i],per[i]) and all(integer(x[k],0,4096*len(expect[i])) for k in ("unsupported_text_count","other_quoted_text_count")) and type(x["target_text_seen"])is bool and x["actual_use_site_complete"] is False,"USE_SUMMARY_BIND")
        need(x["target_text_seen"] or (per[i]==x["unsupported_text_count"]==x["other_quoted_text_count"]==0),"USE_SUMMARY_SEEN")
    d=o["declaration"];rr.shape(d,("ordinal","fields","shape","value_sha256","safe_relative","exact_file_index","extensionless_dts_index","extensionless_index_dts_index","actual_typescript_resolution","authority"),"USE_DECLARATION")
    need(integer(d["ordinal"],249,249) and d["fields"] in ([],["types"],["typings"],["types","typings"]) and d["shape"] in DECL_SHAPES and d["actual_typescript_resolution"] is False and d["authority"] is False,"USE_DECLARATION")
    shape=d["shape"];relative=d["safe_relative"];inds=[d[k] for k in ("exact_file_index","extensionless_dts_index","extensionless_index_dts_index")];root=targets[249]["target"]["path"]
    if shape in ("ABSENT","CONFLICTING","NOT_BOUNDED_STRING","UNSAFE_PATH"):
        need(relative is None and inds==[None,None,None] and (rr.h(d["value_sha256"]) if shape=="UNSAFE_PATH" else d["value_sha256"] is None) and (bool(d["fields"])==(shape!="ABSENT")) and (shape!="CONFLICTING" or len(d["fields"])==2),"USE_DECLARATION_NULL")
    else:
        rr.rel(relative);need(all(x.lower()!="node_modules" for x in relative.split("/")) and d["fields"] and d["value_sha256"] in (sha(relative.encode("ascii")),sha(("./"+relative).encode("ascii"))),"USE_DECLARATION_HASH")
        path=root+"/"+relative
        actual_shape="EXPLICIT_DECLARATION_SUFFIX" if relative.endswith(u.DECL_EXTENSIONS) else "EXTENSIONLESS_TEXT" if "." not in relative.rsplit("/",1)[-1] else "OTHER_SUFFIX"
        def idx(p):return files[p] if p in files and rr.owner_path(p,packages)==root else None
        expected=[idx(path),idx(path+".d.ts") if actual_shape=="EXTENSIONLESS_TEXT" else None,idx(path+"/index.d.ts") if actual_shape=="EXTENSIONLESS_TEXT" else None]
        need(actual_shape==shape and all((a is None if b is None else integer(a,b,b)) for a,b in zip(inds,expected)),"USE_DECLARATION_LEAF")
    decl={"ordinal":249,"fields":d["fields"],"shape":shape,"value_sha256":d["value_sha256"],"exact_leaf":inds[0] is not None,"extensionless_dts_candidate":inds[1] is not None,"extensionless_index_dts_candidate":inds[2] is not None,"actual_typescript_resolution":False,"authority":False}
    return {"schema":"USE_SITE_RESOLUTION_PROJECTION_R001","status":"USE_SITE_RESOLUTION_OBSERVED_REVIEW_HOLD","scope_sha256":rr.SCOPE_SHA,"use_site_scope_sha256":u.SCOPE_SHA,"custody_sha256":custody_sha,"tree_receipt_sha256":tree,"test_scope_sha256":s["test_scope_sha256"],"receipt_sha256":sha(raw),"mount_proof_sha256":sha(canon(m)),"readonly_noexec_mount_roles":3,"files_read":count,"bytes_read":size,"request_count":len(public),"kind_enum":list(KINDS),"status_enum":list(STATUSES),"request_rows":public,"counts":counts,"summary":summary,"declaration":decl,"actual_use_site_complete":False,"actual_typescript_resolution":False,"actual_abi":False,"package_execution":False,"authority":False}
def hold_projection(raw,exit_code):
    need(integer(exit_code,2,2) and type(raw)is bytes and 2<=len(raw)<=512 and raw.endswith(b"\n") and raw.count(b"\n")==1,"USE_HOLD_FRAME")
    o=rr.parse(raw[:-1],512,100)
    if o=={"status":"HOLD_RESOLUTION_UNBOUND","authority":False} and o["authority"] is False:return o
    rr.shape(o,("status","stage","ordinal","authority"),"USE_HOLD")
    need(o["status"]=="HOLD_RESOLUTION_NO_RETRY" and o["authority"] is False,"USE_HOLD")
    stage=o["stage"];i=o["ordinal"]
    if stage in ("CONTEXT","SCOPE_CUSTODY","SOURCE_FILES","OUTPUT"):need(i is None,"USE_HOLD_ORDINAL")
    elif stage in ("USE_SITE_TEXT","USE_SITE_RESOLVE"):need(type(i)is int and i in u.TARGETS[:-1],"USE_HOLD_ORDINAL")
    elif stage=="NATIVE_LOOKUP":need(integer(i,146,146),"USE_HOLD_ORDINAL")
    elif stage=="DECLARATION":need(integer(i,249,249),"USE_HOLD_ORDINAL")
    else:raise rr.Hold("USE_HOLD_STAGE")
    return o
def actual_dispatch(*a,**k):raise rr.Hold("ACTUAL_USE_SITE_RECEIPT_UNBOUND")
