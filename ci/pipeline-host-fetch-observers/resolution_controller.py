"""Trusted fixed continuation only after current writer and both RO readers."""
import resolution_host as host
import resolution_operator as op
import resolution_receipt as rr
import native_static_receipt as nr
import outer_controller as old
import noexec_controller as c
ACTUAL_RESOLUTION_CONTROLLER_SEAL="1a24d6c446a48fc0c41a5fcffd6a0d25c8a9e85805ce705241b3bfdb60601cb9"
EXTRA_RESERVE=240
def need(x,k):rr.need(x,k)
def preflight(g,bundle):
    policy=g["bootstrap_policy_sha256"]
    need(rr.h(policy) and ACTUAL_RESOLUTION_CONTROLLER_SEAL==op.ACTUAL_RESOLUTION_OPERATOR_SEAL==op.oci.ACTUAL_SEAL==host.ACTUAL_RESOLUTION_HOST_SEAL==host.cb.ACTUAL_CUSTODY_SEAL==policy,"RESOLUTION_CONTROLLER_UNBOUND")
    need(g["resolution_scope_sha256"]==rr.SCOPE_SHA and g["resolution_mode"]=="FIXED_NODE_NATIVE_STATIC_LINKAGE_ONLY_NO_PACKAGE_EXEC" and g["native_static_scope_sha256"]==nr.SCOPE_SHA and op.oci.IMAGE=="docker.io/library/node@sha256:4efb752c7d33702f7c9411ee09342c53b41dacc97fa06620593b20c33521bc7c" and op.oci.CONFIG=="7df5359c70915aa7be1b0e979c65bc453c7e1377e1151462ffd1ab02ab066104","RESOLUTION_OWNER_SCOPE")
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
    need(p["receipt_sha256"]==old.sha(raw) and p["custody_sha256"]==receipt["custody_sha256"] and p["tree_receipt_sha256"]==receipt["tree_receipt_sha256"] and p["native_static_scope_sha256"]==nr.SCOPE_SHA and rr.integer(p["addon_required_symbols"],1,2048) and p["authority"] is False,"RESOLUTION_PROJECT_BIND")
    terminal=c.digest(proof)
    clock.guard(end);old.DIAG["resolution"]["effect"]="RETURNED_VERIFIED";old.mark("RESOLUTION_COMPLETE")
    return old.sl.canonical({"schema":"PUBLIC_NODE_NATIVE_STATIC_R001","status":"NODE_NATIVE_STATIC_LINKAGE_OBSERVED_REVIEW_HOLD","tree":public,"native_static":p,"resolution_terminal_sha256":terminal,"node_image_exact":True,"actual_abi":False,"package_execution":False,"historical_descendants":"UNKNOWN","authority":False})
def validate_public(raw):
    import stock_material_controller as mc
    v=rr.parse(raw,65536,100000);rr.shape(v,("schema","status","tree","native_static","resolution_terminal_sha256","node_image_exact","actual_abi","package_execution","historical_descendants","authority"),"NATIVE_STATIC_PUBLIC")
    need(v["schema"]=="PUBLIC_NODE_NATIVE_STATIC_R001" and v["status"]=="NODE_NATIVE_STATIC_LINKAGE_OBSERVED_REVIEW_HOLD" and v["node_image_exact"] is True and v["historical_descendants"]=="UNKNOWN" and all(v[k] is False for k in ("actual_abi","package_execution","authority")) and rr.h(v["resolution_terminal_sha256"]),"NATIVE_STATIC_PUBLIC")
    t=mc.validate_public(old.sl.canonical(v["tree"]));need(t["plan_sha256"]==host.cb.HISTORICAL_PLAN and t["inventory_sha256"]==host.cb.HISTORICAL_INVENTORY and (t["files"],t["dirs"],t["bytes"],t["original"],t["omitted"])==(8084,931,102935050,8086,2),"NATIVE_STATIC_PUBLIC_TREE")
    p=v["native_static"]
    rr.shape(p,("schema","status","scope_sha256","native_static_scope_sha256","custody_sha256","tree_receipt_sha256","test_scope_sha256","receipt_sha256","mount_proof_sha256","readonly_noexec_mount_roles","node_napi","node_modules_abi","providers","addon_version_matches","provider_version_matches","addon_required_symbols","addon_matched_symbols","strong_unmatched","weak_unmatched","unmatched","requirements_sha256","napi_register_export","static_candidate_matches","unknown_mapped_so_count","image_bytes_read","ld_cache_sha256","ld_cache_bytes","node_maps_sha256","actual_loader_selection","actual_abi","package_execution","authority"),"NATIVE_STATIC_PUBLIC_PROJECTION")
    need(p["schema"]=="NATIVE_STATIC_LINKAGE_PROJECTION_R001" and p["status"]=="NATIVE_STATIC_LINKAGE_OBSERVED_REVIEW_HOLD" and p["scope_sha256"]==rr.SCOPE_SHA and p["native_static_scope_sha256"]==nr.SCOPE_SHA and p["tree_receipt_sha256"]==old.sha(old.sl.canonical(t)) and all(rr.h(p[k]) for k in ("custody_sha256","test_scope_sha256","receipt_sha256","mount_proof_sha256","requirements_sha256","ld_cache_sha256","node_maps_sha256")) and all(p[k] is False for k in ("actual_loader_selection","actual_abi","package_execution","authority")),"NATIVE_STATIC_PUBLIC_BIND")
    need(rr.integer(p["readonly_noexec_mount_roles"],3,3) and all(type(p[k])is str and rr.re.fullmatch("[1-9][0-9]{0,5}",p[k]) for k in ("node_napi","node_modules_abi")) and rr.integer(p["addon_required_symbols"],1,2048) and all(rr.integer(p[k],0,p["addon_required_symbols"]) for k in ("addon_matched_symbols","strong_unmatched","weak_unmatched")) and p["addon_matched_symbols"]+p["strong_unmatched"]+p["weak_unmatched"]==p["addon_required_symbols"],"NATIVE_STATIC_PUBLIC_COUNTS")
    allowed={"ld-linux-x86-64.so.2","libc.so.6","libm.so.6","libgcc_s.so.1","librt.so.1","libpthread.so.0","libdl.so.2","libstdc++.so.6","libatomic.so.1","libz.so.1","libresolv.so.2","libutil.so.1"}
    by={};providers=p["providers"];need(type(providers)is list and 1<len(providers)<=13,"NATIVE_STATIC_PUBLIC_PROVIDER")
    for i,x in enumerate(providers):
        rr.shape(x,("name","sha256","bytes","type","needed","version_def_count","version_need_count","symbol_count","mapped_in_node","version_defs_sha256"),"NATIVE_STATIC_PUBLIC_PROVIDER")
        n=x["name"];need(type(n)is str and n not in by and (n==nr.NODE if i==0 else n in allowed) and rr.h(x["sha256"]) and rr.h(x["version_defs_sha256"]) and rr.integer(x["bytes"],1,201326592 if i==0 else 67108864) and rr.integer(x["type"],2,3) and rr.integer(x["version_def_count"],0,1024) and rr.integer(x["version_need_count"],0,32768) and rr.integer(x["symbol_count"],1,250000) and type(x["mapped_in_node"])is bool and type(x["needed"])is list and all(type(k)is str and k in allowed for k in x["needed"]) and len(x["needed"])==len(set(x["needed"]))<=64,"NATIVE_STATIC_PUBLIC_PROVIDER")
        by[n]=x
    rootlibs={"libgcc_s.so.1","librt.so.1","libpthread.so.0","libm.so.6","libc.so.6","ld-linux-x86-64.so.2"}
    closure=set();todo=[*rootlibs,*by[nr.NODE]["needed"]]
    while todo:
        x=todo.pop()
        if x in closure:continue
        need(x in by,"NATIVE_STATIC_PUBLIC_CLOSURE");closure.add(x);todo+=by[x]["needed"]
    need(closure==set(by)-{nr.NODE} and by[nr.NODE]["mapped_in_node"] and by["ld-linux-x86-64.so.2"]["mapped_in_node"] and all(by[x]["mapped_in_node"] for x in by[nr.NODE]["needed"]),"NATIVE_STATIC_PUBLIC_CLOSURE")
    ver=p["addon_version_matches"];need(type(ver)is list and len(ver)==12,"NATIVE_STATIC_PUBLIC_VERSION")
    expected={("librt.so.1","GLIBC_2.2.5"),("ld-linux-x86-64.so.2","GLIBC_2.3"),("libm.so.6","GLIBC_2.2.5"),("libpthread.so.0","GLIBC_2.2.5"),("libgcc_s.so.1","GCC_4.2.0"),("libgcc_s.so.1","GCC_3.0"),("libgcc_s.so.1","GCC_3.3"),("libc.so.6","GLIBC_2.14"),("libc.so.6","GLIBC_2.3"),("libc.so.6","GLIBC_2.4"),("libc.so.6","GLIBC_2.3.4"),("libc.so.6","GLIBC_2.2.5")}
    seen=set()
    for x in ver:
        rr.shape(x,("library","version","defined"),"NATIVE_STATIC_PUBLIC_VERSION");key=(x["library"],x["version"]);need(key in expected and key not in seen and type(x["defined"])is bool,"NATIVE_STATIC_PUBLIC_VERSION");seen.add(key)
    need(seen==expected,"NATIVE_STATIC_PUBLIC_VERSION")
    unmatched=p["unmatched"];need(type(unmatched)is list and len(unmatched)==p["strong_unmatched"]+p["weak_unmatched"]<=256,"NATIVE_STATIC_PUBLIC_SYMBOL")
    used=set();weak=0
    for x in unmatched:
        rr.shape(x,("ordinal","symbol_sha256","version_sha256","weak","api_prefix"),"NATIVE_STATIC_PUBLIC_SYMBOL")
        need(rr.integer(x["ordinal"],0,p["addon_required_symbols"]-1) and x["ordinal"] not in used and rr.h(x["symbol_sha256"]) and (x["version_sha256"] is None or rr.h(x["version_sha256"])) and type(x["weak"])is bool and type(x["api_prefix"])is bool,"NATIVE_STATIC_PUBLIC_SYMBOL");used.add(x["ordinal"]);weak+=int(x["weak"])
    need(weak==p["weak_unmatched"] and type(p["provider_version_matches"])is bool and type(p["napi_register_export"])is bool and rr.integer(p["unknown_mapped_so_count"],0,32768) and rr.integer(p["ld_cache_bytes"],1,8*1024*1024),"NATIVE_STATIC_PUBLIC_COUNTS")
    total=sum(x["bytes"] for x in providers)+p["ld_cache_bytes"]
    need(rr.integer(p["image_bytes_read"],total,total) and total<=268435456 and p["static_candidate_matches"] is (all(x["defined"] for x in ver) and p["strong_unmatched"]==0 and p["provider_version_matches"] and p["napi_register_export"] and p["unknown_mapped_so_count"]==0),"NATIVE_STATIC_PUBLIC_MATCH")
    return v
def actual_dispatch(*a,**k):raise ValueError("RESOLUTION_CONTROLLER_UNBOUND")
