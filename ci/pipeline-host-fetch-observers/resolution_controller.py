"""Trusted fixed continuation only after current writer and both RO readers."""
import resolution_host as host
import resolution_operator as op
import resolution_receipt as rr
import native_static_receipt as nr
import outer_controller as old
import noexec_controller as c
ACTUAL_RESOLUTION_CONTROLLER_SEAL="a0ec6283a12d7c2fe83653b2f1ed567224a49b7ad112c6fc24026f487d51800b"
EXTRA_RESERVE=300
def need(x,k):rr.need(x,k)
def preflight(g,bundle):
    policy=g["bootstrap_policy_sha256"]
    need(rr.h(policy) and ACTUAL_RESOLUTION_CONTROLLER_SEAL==op.ACTUAL_RESOLUTION_OPERATOR_SEAL==op.oci.ACTUAL_SEAL==host.ACTUAL_RESOLUTION_HOST_SEAL==host.cb.ACTUAL_CUSTODY_SEAL==policy,"RESOLUTION_CONTROLLER_UNBOUND")
    need(g["resolution_scope_sha256"]==rr.SCOPE_SHA and g["resolution_mode"]=="FIXED_DIRECT_FRONTEND_TEN_TESTS" and g["native_static_scope_sha256"]==nr.SCOPE_SHA and op.oci.IMAGE=="docker.io/library/node@sha256:4efb752c7d33702f7c9411ee09342c53b41dacc97fa06620593b20c33521bc7c" and op.oci.CONFIG=="7df5359c70915aa7be1b0e979c65bc453c7e1377e1151462ffd1ab02ab066104","RESOLUTION_OWNER_SCOPE")
    need(host.validate_static(bundle,policy),"RESOLUTION_STATIC")
    return True
def run(g,bundle,port,clock,prepared,writer_gate,writer_child,writer,proofs,public):
    need(ACTUAL_RESOLUTION_CONTROLLER_SEAL==g["bootstrap_policy_sha256"] and host.validate_static(bundle,g["bootstrap_policy_sha256"]),"RESOLUTION_CONTROLLER_UNBOUND")
    need(host.verify_material(proofs,public,writer,g)==old.sha(old.sl.canonical(public)),"RESOLUTION_MATERIAL_BIND")
    end=clock.mono_end;clock.guard(end,330*10**9);old.mark("RESOLUTION_IMAGE")
    old.DIAG["node_image"]="NOT_ADMITTED";op.pull_exact(prepared["route"],min(end-240*10**9,clock.guard(end)+90*10**9),clock)
    phase=end-30*10**9;clock.guard(phase,50*10**9)
    old.mark("RESOLUTION_STAGE");old.DIAG["resolution"]={"stage":"STAGE","effect":"NOT_ADMITTED","wait_exit":None,"closure":None}
    base=prepared["base"];payload={"base":base,"static":{k:port.b64_exact(bundle[k]) for k in host.STATIC_FILES},"archive_key":list(prepared["archive_key"]),"result_key":list(prepared["result_key"]),"writer_gate":writer_gate,"writer_child":writer_child,"writer":writer,"proofs":proofs,"public":public,"phase_end_ns":phase,"wall_end_ms":clock.wall_end//10**6,"receipt":None}
    receipt=port.resolution_exact("RESOLUTION_STAGE",payload,phase)
    need(type(receipt)is dict and set(receipt)=={"parent","source","review","backing","gate_sha256","custody_sha256","tree_receipt_sha256","authority"} and receipt["authority"] is False and receipt["tree_receipt_sha256"]==old.sha(old.sl.canonical(public)) and all(c.h(receipt[k]) for k in ("gate_sha256","custody_sha256")),"RESOLUTION_STAGE_RECEIPT")
    payload["receipt"]=receipt
    observed=[]
    def remember():
        m=port.last_resolution_meta;need(type(m)is dict and set(m)=={"invocation_sha256","terminal_sha256","started_ns","finished_ns"} and all(c.h(m[k]) for k in ("invocation_sha256","terminal_sha256")) and type(m["started_ns"])is int and type(m["finished_ns"])is int and m["started_ns"]<m["finished_ns"] and (not observed or observed[-1]["finished_ns"]<=m["started_ns"]) and all(m["invocation_sha256"]!=x["invocation_sha256"] and m["terminal_sha256"]!=x["terminal_sha256"] for x in observed),"RESOLUTION_TERMINAL");observed.append(m)
    remember()
    def recheck():
        clock.guard(phase);need(port.resolution_exact("RESOLUTION_RECHECK",payload,phase)==receipt,"RESOLUTION_STAGE_DRIFT");remember();clock.guard(phase)
    old.mark("RESOLUTION_LAUNCH");old.DIAG["resolution"]["effect"]="INTENT_RECORDED_EFFECT_UNKNOWN"
    raw,proof=op.launch(prepared["route"],base+"/review-resolution",g,receipt,phase,clock,recheck)
    need(proof["receipt_sha256"]==old.sha(raw) and proof["gate_sha256"]==receipt["gate_sha256"] and proof["custody_sha256"]==receipt["custody_sha256"] and proof["tree_receipt_sha256"]==receipt["tree_receipt_sha256"] and proof["run_sha256"]==g["run_sha256"] and proof["claim_sha256"]==g["claim_sha256"] and proof["closure"]["both_pidfd_exited"] is True and proof["exit"]==proof["pid"]==0 and proof["start_ns"]<proof["end_ns"] and proofs[-1]["end_ns"]<=proof["start_ns"] and all(proof[k] is True for k in ("cli_eof","oci_verified","network_none","readonly_source")) and proof["historical_descendants"]=="UNKNOWN" and proof["authority"] is False,"RESOLUTION_TERMINAL")
    old.mark("RESOLUTION_PROJECT");project=port.resolution_exact("RESOLUTION_PROJECT",{**payload,"output":port.b64_exact(raw)},phase)
    remember();need(len(observed)==5 and project["receipt"]==receipt,"RESOLUTION_PROJECT_BIND");p=project["projection"]
    need(p["receipt_sha256"]==old.sha(raw) and p["copy_sha256"]==receipt["custody_sha256"] and p["tree_receipt_sha256"]==receipt["tree_receipt_sha256"] and p["native_static_scope_sha256"]==nr.SCOPE_SHA and p["files"]==2 and p["tests"]==10 and p["esbuild_service_spawn_observed"] is True and p["rollup_loader_returned"] is True and p["authority"] is False,"RESOLUTION_PROJECT_BIND")
    terminal=c.digest(proof)
    clock.guard(end);old.DIAG["resolution"]["effect"]="RETURNED_VERIFIED";old.mark("RESOLUTION_COMPLETE")
    return old.sl.canonical({"schema":"PUBLIC_DIRECT_FRONTEND_QA_R001","status":"FRONTEND_TEN_REGRESSION_TESTS_PASSED_REVIEW_HOLD","tree":public,"qa":p,"resolution_terminal_sha256":terminal,"copy_readback_invocations":[x["terminal_sha256"] for x in observed],"node_image_exact":True,"actual_production_abi":False,"package_js_execution":True,"historical_descendants":"UNKNOWN","authority":False})
def validate_public(raw):
    import stock_material_controller as mc
    v=rr.parse(raw,65536,1000);rr.shape(v,("schema","status","tree","qa","resolution_terminal_sha256","copy_readback_invocations","node_image_exact","actual_production_abi","package_js_execution","historical_descendants","authority"),"NATIVE_STATIC_PUBLIC")
    need(v["schema"]=="PUBLIC_DIRECT_FRONTEND_QA_R001" and v["status"]=="FRONTEND_TEN_REGRESSION_TESTS_PASSED_REVIEW_HOLD" and v["node_image_exact"] is True and v["historical_descendants"]=="UNKNOWN" and v["package_js_execution"] is True and all(v[k] is False for k in ("actual_production_abi","authority")) and rr.h(v["resolution_terminal_sha256"]) and type(v["copy_readback_invocations"])is list and len(v["copy_readback_invocations"])==len(set(v["copy_readback_invocations"]))==5 and all(rr.h(x) for x in v["copy_readback_invocations"]),"NATIVE_STATIC_PUBLIC")
    t=mc.validate_public(old.sl.canonical(v["tree"]));need(t["plan_sha256"]==host.cb.HISTORICAL_PLAN and t["inventory_sha256"]==host.cb.HISTORICAL_INVENTORY and (t["files"],t["dirs"],t["bytes"],t["original"],t["omitted"])==(8084,931,102935050,8086,2),"NATIVE_STATIC_PUBLIC_TREE")
    p=v["qa"];rr.shape(p,("schema","run_sha256","claim_sha256","static_sha256","native_qualification_sha256","copy_sha256","tree_receipt_sha256","esbuild_service_spawn_observed","rollup_loader_returned","vitest_exit","authority","report_sha256","report_bytes","files","tests","receipt_sha256","native_static_scope_sha256"),"NATIVE_STATIC_PUBLIC_PROJECTION")
    need(p["schema"]=="DIRECT_FRONTEND_QA_OBSERVATION_R001" and p["static_sha256"]==nr.PRIOR_TERMINAL and p["native_qualification_sha256"]==nr.PRIOR_NATIVE and p["native_static_scope_sha256"]==nr.SCOPE_SHA and p["tree_receipt_sha256"]==old.sha(old.sl.canonical(t)) and all(rr.h(p[k]) for k in ("run_sha256","claim_sha256","copy_sha256","receipt_sha256","report_sha256")) and rr.integer(p["report_bytes"],1,65536) and rr.integer(p["files"],2,2) and rr.integer(p["tests"],10,10) and rr.integer(p["vitest_exit"],0,0) and p["esbuild_service_spawn_observed"] is True and p["rollup_loader_returned"] is True and p["authority"] is False,"NATIVE_STATIC_PUBLIC_BIND")
    return v
def actual_dispatch(*a,**k):raise ValueError("RESOLUTION_CONTROLLER_UNBOUND")
