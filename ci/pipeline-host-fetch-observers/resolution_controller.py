"""Trusted fixed continuation only after current writer and both RO readers."""
import resolution_host as host
import resolution_operator as op
import resolution_receipt as rr
import outer_controller as old
import noexec_controller as c
ACTUAL_RESOLUTION_CONTROLLER_SEAL="ba6d93adb51ba3985fcbbe702fcfba975110906f87f3bcd7872beed063a68277"
EXTRA_RESERVE=240
def need(x,k):rr.need(x,k)
def preflight(g,bundle):
    policy=g["bootstrap_policy_sha256"]
    need(rr.h(policy) and ACTUAL_RESOLUTION_CONTROLLER_SEAL==op.ACTUAL_RESOLUTION_OPERATOR_SEAL==op.oci.ACTUAL_SEAL==host.ACTUAL_RESOLUTION_HOST_SEAL==host.cb.ACTUAL_CUSTODY_SEAL==policy,"RESOLUTION_CONTROLLER_UNBOUND")
    need(g["resolution_scope_sha256"]==rr.SCOPE_SHA and g["resolution_mode"]=="FIXED_NODE_RESOLVE_ONLY_354_POSITIVE_77_ABSENCE_TWO_IMAGES_NO_PACKAGE_EXEC" and op.oci.IMAGE=="docker.io/library/node@sha256:4efb752c7d33702f7c9411ee09342c53b41dacc97fa06620593b20c33521bc7c" and op.oci.CONFIG=="7df5359c70915aa7be1b0e979c65bc453c7e1377e1151462ffd1ab02ab066104","RESOLUTION_OWNER_SCOPE")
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
    need(p["resolution_receipt_sha256"]==old.sha(raw) and p["custody_sha256"]==receipt["custody_sha256"] and p["tree_receipt_sha256"]==receipt["tree_receipt_sha256"] and p["positive_probes"]==354 and p["absence_probes"]==77 and p["authority"] is False,"RESOLUTION_PROJECT_BIND")
    link=rr.lane_link(p,{"tree_receipt_sha256":receipt["tree_receipt_sha256"],"plan_sha256":public["plan_sha256"],"inventory_sha256":public["inventory_sha256"],**{k:public[k] for k in ("files","dirs","bytes","original","omitted","historical_descendants","actual_abi","authority")}},c.digest(proof))
    clock.guard(end);old.DIAG["resolution"]["effect"]="RETURNED_VERIFIED";old.mark("RESOLUTION_COMPLETE")
    return old.sl.canonical({"schema":"PUBLIC_NODE_RESOLUTION_R001","status":"NODE_RESOLUTION_OBSERVED_REVIEW_HOLD","tree":public,"resolution":p,"link":link,"resolution_terminal_sha256":c.digest(proof),"node_image_exact":True,"actual_abi":False,"package_execution":False,"historical_descendants":"UNKNOWN","authority":False})
def validate_public(raw):
    import stock_material_controller as mc
    v=rr.parse(raw,65536,100000);rr.shape(v,("schema","status","tree","resolution","link","resolution_terminal_sha256","node_image_exact","actual_abi","package_execution","historical_descendants","authority"),"RESOLUTION_PUBLIC")
    need(v["schema"]=="PUBLIC_NODE_RESOLUTION_R001" and v["status"]=="NODE_RESOLUTION_OBSERVED_REVIEW_HOLD" and v["node_image_exact"] is True and all(v[k] is False for k in ("actual_abi","package_execution","authority")) and v["historical_descendants"]=="UNKNOWN" and rr.h(v["resolution_terminal_sha256"]),"RESOLUTION_PUBLIC")
    t=mc.validate_public(old.sl.canonical(v["tree"]));p=v["resolution"]
    rr.shape(p,("absence_counts","absence_probes","actual_engine_qualified","actual_no_package_import_verified","actual_process_closure","actual_resolution_qualified","authority","counts","custody_sha256","modeled_lookups","mount_proof_sha256","optional_edges_unqualified","physical_paths","positive_probes","readonly_noexec_mount_roles","required_edges","resolution_receipt_sha256","scope_sha256","status","test_direct_probes","test_scope_sha256","tree_receipt_sha256","positive_categories","absence_categories","load_status_enum","type_status_enum","absence_status_enum"),"RESOLUTION_PUBLIC_PROJECTION")
    need(p["status"]=="RESOLUTION_RECEIPT_SHAPE_REVIEW_HOLD" and p["scope_sha256"]==rr.SCOPE_SHA and all(rr.h(p[k]) for k in ("custody_sha256","resolution_receipt_sha256","test_scope_sha256","tree_receipt_sha256","mount_proof_sha256")) and all(p[k] is False for k in ("actual_engine_qualified","actual_no_package_import_verified","actual_process_closure","actual_resolution_qualified","authority")),"RESOLUTION_PUBLIC_PROJECTION")
    need(all(rr.integer(p[k],v,v) for k,v in (("modeled_lookups",331),("optional_edges_unqualified",85),("physical_paths",225),("required_edges",344),("test_direct_probes",4))),"RESOLUTION_PUBLIC_COUNT")
    rr.shape(p["counts"],("cjs","esm","manifest_cjs","type_status","search_status"),"RESOLUTION_PUBLIC_COUNTS")
    sc=p["counts"]["search_status"];need(type(sc)is dict and set(sc)<={"MATCH","CORE_COLLISION_HOLD"} and all(rr.integer(x,1,354) for x in sc.values()) and sum(sc.values())==354,"RESOLUTION_PUBLIC_COUNTS")
    need(p["tree_receipt_sha256"]==old.sha(old.sl.canonical(t)) and p["positive_probes"]==354 and p["absence_probes"]==77 and p["authority"] is False and p["actual_resolution_qualified"] is False and rr.h(p["mount_proof_sha256"]) and rr.integer(p["readonly_noexec_mount_roles"],3,3) and len(p["positive_categories"])==354 and len(p["absence_categories"])==77,"RESOLUTION_PUBLIC")
    status=sorted(rr.LOAD_STATUSES);types=["NO_DECLARATION_FIELD","DECLARATION_PATH_UNQUALIFIED","DECLARED_FILE_PRESENT"];misses=["MODULE_NOT_FOUND_OBSERVED","UNEXPECTED_RESOLUTION_HOLD","OTHER_LOADER_REFUSAL_HOLD"]
    need(p["load_status_enum"]==status and p["type_status_enum"]==types and p["absence_status_enum"]==misses,"RESOLUTION_PUBLIC_ENUM")
    counts={k:{} for k in ("cjs","esm","manifest_cjs","type_status")};abs_counts={k:{} for k in ("cjs","esm")}
    def bump(m,k,v):m[k][v]=m[k].get(v,0)+1
    for i,r in enumerate(p["positive_categories"]):
        need(type(r)is list and len(r)==5 and rr.integer(r[0],i,i) and all(rr.integer(z,0,len(status)-1) for z in r[1:4]) and rr.integer(r[4],0,len(types)-1),"RESOLUTION_PUBLIC_CATEGORY")
        for k,z in zip(("cjs","esm","manifest_cjs"),r[1:4]):bump(counts,k,status[z])
        bump(counts,"type_status",types[r[4]])
    for i,r in enumerate(p["absence_categories"]):
        need(type(r)is list and len(r)==3 and rr.integer(r[0],i,i) and all(rr.integer(z,0,len(misses)-1) for z in r[1:]),"RESOLUTION_PUBLIC_CATEGORY")
        for k,z in zip(("cjs","esm"),r[1:]):bump(abs_counts,k,misses[z])
    need(all(p["counts"][k]==v for k,v in counts.items()) and p["absence_counts"]==abs_counts,"RESOLUTION_PUBLIC_COUNTS")
    expect=rr.lane_link(p,{"tree_receipt_sha256":p["tree_receipt_sha256"],"plan_sha256":t["plan_sha256"],"inventory_sha256":t["inventory_sha256"],**{k:t[k] for k in ("files","dirs","bytes","original","omitted","historical_descendants","actual_abi","authority")}},v["resolution_terminal_sha256"])
    need(v["link"]==expect,"RESOLUTION_PUBLIC")
    return v
def actual_dispatch(*a,**k):raise ValueError("RESOLUTION_CONTROLLER_UNBOUND")
