"""Trusted fixed continuation only after current writer and both RO readers."""
import resolution_host as host
import resolution_operator as op
import resolution_receipt as rr
import use_site_receipt as ur
import use_site_probe as up
import outer_controller as old
import noexec_controller as c
ACTUAL_RESOLUTION_CONTROLLER_SEAL="0e55f288c60a6ec111f5d87d5b1d7e705c55d0fb58b1924101cb1dbaa159eddb"
EXTRA_RESERVE=240
def need(x,k):rr.need(x,k)
def preflight(g,bundle):
    policy=g["bootstrap_policy_sha256"]
    need(rr.h(policy) and ACTUAL_RESOLUTION_CONTROLLER_SEAL==op.ACTUAL_RESOLUTION_OPERATOR_SEAL==op.oci.ACTUAL_SEAL==host.ACTUAL_RESOLUTION_HOST_SEAL==host.cb.ACTUAL_CUSTODY_SEAL==policy,"RESOLUTION_CONTROLLER_UNBOUND")
    need(g["resolution_scope_sha256"]==rr.SCOPE_SHA and g["resolution_mode"]=="FIXED_NODE_USE_SITE_NINE_PLUS_DECLARATION_MAX256_NO_PACKAGE_EXEC" and g["use_site_scope_sha256"]==up.SCOPE_SHA and op.oci.IMAGE=="docker.io/library/node@sha256:4efb752c7d33702f7c9411ee09342c53b41dacc97fa06620593b20c33521bc7c" and op.oci.CONFIG=="7df5359c70915aa7be1b0e979c65bc453c7e1377e1151462ffd1ab02ab066104","RESOLUTION_OWNER_SCOPE")
    need(host.validate_static(bundle,policy),"RESOLUTION_STATIC")
    return True
def run(g,bundle,port,clock,prepared,writer_gate,writer_child,writer,proofs,public):
    need(ACTUAL_RESOLUTION_CONTROLLER_SEAL==g["bootstrap_policy_sha256"] and host.validate_static(bundle,g["bootstrap_policy_sha256"]),"RESOLUTION_CONTROLLER_UNBOUND")
    need(host.verify_material(proofs,public,writer,g)==old.sha(old.sl.canonical(public)),"RESOLUTION_MATERIAL_BIND")
    end=clock.mono_end;clock.guard(end,270*10**9);old.mark("RESOLUTION_IMAGE")
    old.DIAG["node_image"]="NOT_ADMITTED";op.pull_exact(prepared["route"],min(end-180*10**9,clock.guard(end)+90*10**9),clock)
    phase=end-30*10**9;clock.guard(phase,50*10**9)
    old.mark("RESOLUTION_STAGE");old.DIAG["resolution"]={"stage":"STAGE","effect":"NOT_ADMITTED","wait_exit":None,"closure":None}
    base=prepared["base"];payload={"base":base,"static":{k:port.b64_exact(bundle[k]) for k in host.STATIC_FILES},"archive_key":list(prepared["archive_key"]),"result_key":list(prepared["result_key"]),"writer_gate":writer_gate,"writer_child":writer_child,"writer":writer,"proofs":proofs,"public":public,"phase_end_ns":phase,"wall_end_ms":clock.wall_end//10**6,"receipt":None}
    receipt=port.resolution_exact("RESOLUTION_STAGE",payload,phase)
    need(type(receipt)is dict and set(receipt)=={"parent","source","review","backing","gate_sha256","custody_sha256","tree_receipt_sha256","authority"} and receipt["authority"] is False and receipt["tree_receipt_sha256"]==old.sha(old.sl.canonical(public)) and all(c.h(receipt[k]) for k in ("gate_sha256","custody_sha256")),"RESOLUTION_STAGE_RECEIPT")
    payload["receipt"]=receipt
    def recheck():
        clock.guard(phase);need(port.resolution_exact("RESOLUTION_RECHECK",payload,phase)==receipt,"RESOLUTION_STAGE_DRIFT");clock.guard(phase)
    old.mark("RESOLUTION_LAUNCH");old.DIAG["resolution"]["effect"]="INTENT_RECORDED_EFFECT_UNKNOWN"
    raw,proof=op.launch(prepared["route"],base+"/review-resolution",g,receipt,phase,clock,recheck)
    need(proof["receipt_sha256"]==old.sha(raw) and proof["gate_sha256"]==receipt["gate_sha256"] and proof["custody_sha256"]==receipt["custody_sha256"] and proof["tree_receipt_sha256"]==receipt["tree_receipt_sha256"] and proof["run_sha256"]==g["run_sha256"] and proof["claim_sha256"]==g["claim_sha256"] and proof["closure"]["both_pidfd_exited"] is True and proof["exit"]==proof["pid"]==0 and proof["start_ns"]<proof["end_ns"] and proofs[-1]["end_ns"]<=proof["start_ns"] and all(proof[k] is True for k in ("cli_eof","oci_verified","network_none","readonly_source")) and proof["historical_descendants"]=="UNKNOWN" and proof["authority"] is False,"RESOLUTION_TERMINAL")
    old.mark("RESOLUTION_PROJECT");project=port.resolution_exact("RESOLUTION_PROJECT",{**payload,"output":port.b64_exact(raw)},phase)
    need(project["receipt"]==receipt,"RESOLUTION_PROJECT_BIND");p=project["projection"]
    need(p["receipt_sha256"]==old.sha(raw) and p["custody_sha256"]==receipt["custody_sha256"] and p["tree_receipt_sha256"]==receipt["tree_receipt_sha256"] and p["use_site_scope_sha256"]==up.SCOPE_SHA and rr.integer(p["request_count"],1,256) and p["authority"] is False,"RESOLUTION_PROJECT_BIND")
    terminal=c.digest(proof)
    clock.guard(end);old.DIAG["resolution"]["effect"]="RETURNED_VERIFIED";old.mark("RESOLUTION_COMPLETE")
    return old.sl.canonical({"schema":"PUBLIC_NODE_USE_SITE_R001","status":"NODE_USE_SITE_OBSERVED_REVIEW_HOLD","tree":public,"use_site":p,"resolution_terminal_sha256":terminal,"node_image_exact":True,"actual_abi":False,"package_execution":False,"historical_descendants":"UNKNOWN","authority":False})
def validate_public(raw):
    import stock_material_controller as mc
    v=rr.parse(raw,65536,100000);rr.shape(v,("schema","status","tree","use_site","resolution_terminal_sha256","node_image_exact","actual_abi","package_execution","historical_descendants","authority"),"USE_PUBLIC_SCHEMA")
    need(v["schema"]=="PUBLIC_NODE_USE_SITE_R001" and v["status"]=="NODE_USE_SITE_OBSERVED_REVIEW_HOLD" and v["node_image_exact"] is True and v["historical_descendants"]=="UNKNOWN" and all(v[k] is False for k in ("actual_abi","package_execution","authority")) and rr.h(v["resolution_terminal_sha256"]),"USE_PUBLIC_BIND")
    t=mc.validate_public(old.sl.canonical(v["tree"]));need(t["plan_sha256"]==host.cb.HISTORICAL_PLAN and t["inventory_sha256"]==host.cb.HISTORICAL_INVENTORY and (t["files"],t["dirs"],t["bytes"],t["original"],t["omitted"])==(8084,931,102935050,8086,2),"USE_PUBLIC_TREE")
    p=v["use_site"]
    rr.shape(p,("schema","status","scope_sha256","use_site_scope_sha256","custody_sha256","tree_receipt_sha256","test_scope_sha256","receipt_sha256","mount_proof_sha256","readonly_noexec_mount_roles","files_read","bytes_read","request_count","kind_enum","status_enum","request_rows","counts","summary","declaration","actual_use_site_complete","actual_typescript_resolution","actual_abi","package_execution","authority"),"USE_PUBLIC_PROJECTION")
    need(p["schema"]=="USE_SITE_RESOLUTION_PROJECTION_R001" and p["status"]=="USE_SITE_RESOLUTION_OBSERVED_REVIEW_HOLD" and p["scope_sha256"]==rr.SCOPE_SHA and p["use_site_scope_sha256"]==up.SCOPE_SHA and p["tree_receipt_sha256"]==old.sha(old.sl.canonical(t)) and all(rr.h(p[k]) for k in ("custody_sha256","test_scope_sha256","receipt_sha256","mount_proof_sha256")) and all(p[k] is False for k in ("actual_use_site_complete","actual_typescript_resolution","actual_abi","package_execution","authority")),"USE_PUBLIC_PROJECTION")
    need(rr.integer(p["readonly_noexec_mount_roles"],3,3) and rr.integer(p["files_read"],0,748) and rr.integer(p["bytes_read"],0,33554432) and rr.integer(p["request_count"],1,256) and p["kind_enum"]==list(ur.KINDS) and p["status_enum"]==list(ur.STATUSES) and type(p["request_rows"])is list and len(p["request_rows"])==p["request_count"],"USE_PUBLIC_COUNTS")
    counts={};per={i:0 for i in up.TARGETS[:-1]};native=0;seen=set()
    for r in p["request_rows"]:
        need(type(r)is list and len(r)==7 and type(r[0])is int and r[0] in per and rr.integer(r[1],0,len(ur.KINDS)-1) and rr.integer(r[2],0,len(ur.STATUSES)-1) and rr.h(r[3]) and rr.h(r[4]),"USE_PUBLIC_ROW")
        kind=ur.KINDS[r[1]];status=ur.STATUSES[r[2]];key=tuple(r[:2]+r[3:5]);need(key not in seen,"USE_PUBLIC_ROW");seen.add(key)
        if kind=="FIXED_NATIVE_LEAF_RESOLVE_ONLY":
            native+=1;need(r[0]==146 and rr.integer(r[5],0,0) and r[4]==rr.sha(b"@esbuild/linux-x64/bin/esbuild"),"USE_PUBLIC_NATIVE")
            if status=="RESOLVED_TARGET_FILE":need(r[6]=="e1698a3d5c6c0798fee4fd3b5cc816651f460c63d390a7a26ea4beb0b1884100","USE_PUBLIC_NATIVE")
        else:per[r[0]]+=1;need(rr.integer(r[5],1,4096*748),"USE_PUBLIC_ROW")
        if status=="CORE_BUILTIN_OBSERVED":need(r[0]==280 and r[4]==rr.sha(b"punycode"),"USE_PUBLIC_CORE")
        need(rr.h(r[6]) if status=="RESOLVED_TARGET_FILE" else r[6] is None,"USE_PUBLIC_ROW");counts[status]=counts.get(status,0)+1
    need(native==1 and p["counts"]==counts,"USE_PUBLIC_COUNTS")
    need(type(p["summary"])is list and len(p["summary"])==9,"USE_PUBLIC_SUMMARY")
    expected=[17,64,31,11,284,7,36,291,7]
    for i,n,x in zip(up.TARGETS[:-1],expected,p["summary"]):
        rr.shape(x,("ordinal","owner_file_count","eligible_text_files_read","literal_candidate_count","unsupported_text_count","other_quoted_text_count","target_text_seen","actual_use_site_complete"),"USE_PUBLIC_SUMMARY")
        need(rr.integer(x["ordinal"],i,i) and rr.integer(x["owner_file_count"],n,n) and rr.integer(x["eligible_text_files_read"],0,n) and rr.integer(x["literal_candidate_count"],per[i],per[i]) and all(rr.integer(x[k],0,4096*n) for k in ("unsupported_text_count","other_quoted_text_count")) and type(x["target_text_seen"])is bool and x["actual_use_site_complete"] is False,"USE_PUBLIC_SUMMARY")
    need(sum(x["eligible_text_files_read"] for x in p["summary"])==p["files_read"],"USE_PUBLIC_SUMMARY")
    x=p["declaration"];rr.shape(x,("ordinal","fields","shape","value_sha256","exact_leaf","extensionless_dts_candidate","extensionless_index_dts_candidate","actual_typescript_resolution","authority"),"USE_PUBLIC_DECLARATION")
    need(rr.integer(x["ordinal"],249,249) and x["fields"] in ([],["types"],["typings"],["types","typings"]) and x["shape"] in ur.DECL_SHAPES and (x["value_sha256"] is None or rr.h(x["value_sha256"])) and all(type(x[k])is bool for k in ("exact_leaf","extensionless_dts_candidate","extensionless_index_dts_candidate")) and x["actual_typescript_resolution"] is False and x["authority"] is False,"USE_PUBLIC_DECLARATION")
    return v
def actual_dispatch(*a,**k):raise ValueError("RESOLUTION_CONTROLLER_UNBOUND")
