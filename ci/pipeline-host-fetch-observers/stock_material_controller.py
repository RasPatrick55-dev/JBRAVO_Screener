"""Prospective actual stock sequential continuation, gated None and not launched."""
import stock_material_operator as op
import stock_material_loader as loader
import stock_stage_bundle as stage
import noexec_controller as c
import inspection_replay_noexec as replay
import outer_controller as old
ACTUAL_CONTINUATION_SEAL="1a24d6c446a48fc0c41a5fcffd6a0d25c8a9e85805ce705241b3bfdb60601cb9"
# Same total outer watchdog. Roles do not restart time or enlarge it.
# Need enough time before writer for two later roles and terminal allowance.
WRITER_WINDOW=300
READER_WINDOW=100
TAIL_RESERVE=270
def need(x,k):
    if not x:raise ValueError(k)
def gate(g,role,current,prior,terms,projection_sha,end,writer=None):
    q={"schema":"STOCK_NOEXEC_MATERIAL_ROLE_GATE_R001","role":role,"source_manifest_sha256":g["material_source_manifest_sha256"],"scope_sha256":g["scope_sha256"],"run_sha256":g["run_sha256"],"claim_sha256":g["claim_sha256"],"nonce":g["nonce"],"phase_end_ns":end,
       "archive_key":list(g["archive_key"]),"result_key":list(g["result_key"]),"authority":False,"transport":current["transport"],"file_keys":current["file_keys"],"prior":prior,"observer_terms":terms,
       "observer_source_sha256":g["source_manifest_sha256"],"current_projection_sha256":projection_sha,"owner_receipt_sha256":g["owner_receipt_sha256"],"review_sha256":g["review_sha256"],
       "dispositions":g["material_dispositions"],"semantic_sha256":c.SEMANTIC,"optional_sha256":c.OPTIONAL}
    if role!="WRITER":q["writer_plan_sha256"]=writer["plan_sha"]
    raw=old.sl.canonical(q);loader.gate(raw,old.sha(raw),role,g["material_source_manifest_sha256"],g["scope_sha256"],g["run_sha256"],g["claim_sha256"],end);return q,raw
def term(proof,g,role,gate_sha):
    need(type(proof)is dict and proof["role"]==role and type(proof["exit"])is int and proof["exit"]==0 and type(proof["pid"])is int and proof["pid"]==0 and all(proof[k] is True for k in ("cli_eof","oci_verified","network_none","readonly_source")) and proof["authority"] is False and proof["historical_descendants"]=="UNKNOWN","TERMINAL")
    need((proof["scope_sha256"],proof["role_gate_sha256"],proof["source_manifest_sha256"],proof["run_sha256"],proof["claim_sha256"])==(g["scope_sha256"],gate_sha,g["material_source_manifest_sha256"],g["run_sha256"],g["claim_sha256"]),"TERMINAL_BIND")
    cl=proof["closure"];need(type(cl)is dict and set(cl)=={"init","conmon","both_pidfd_exited","historical_descendant_closure"} and cl["both_pidfd_exited"] is True and cl["historical_descendant_closure"]=="UNKNOWN" and all(cl[k] in ("SCOPE_ABSENT_HISTORICAL_UNKNOWN","SAME_SCOPE_CURRENT_EMPTY") for k in ("init","conmon")),"CLOSURE")
    need(type(proof["start_ns"])is int and type(proof["end_ns"])is int and 0<=proof["start_ns"]<proof["end_ns"],"TIMING")
    return old.w.d(proof)
def reader_bind(q,writer,role):
    need(q["role"]==role and q["authority"] is False and (q["binding"],q["plan_sha"],q["snapshot_sha"],q["inventory_sha"],q["files"],q["dirs"],q["bytes"],q["omitted"])==tuple(writer[k] for k in ("binding","plan_sha","snapshot_sha","inventory_sha","files","dirs","bytes","omitted")),"READER_BIND")
    return True
def run(g,bundle,port,clock,prepared,current,prior,terms,projection):
    need(ACTUAL_CONTINUATION_SEAL is not None and ACTUAL_CONTINUATION_SEAL==g["bootstrap_policy_sha256"],"CONTINUATION_UNBOUND")
    need(tuple(g["material_dispositions"])==c.DISPOSITIONS,"DISPOSITIONS")
    # Current full two-observer public row must equal historical exact per-placement
    # rows; batch digest/transport/terminal provenance are fresh, not predicted.
    hd=replay.history(bundle["R031.json"],bundle["R032.json"],bundle["SEMANTIC.json"],bundle["OPTIONAL.json"])
    need(projection["rows"]==hd[0]["rows"] and len(terms)==2 and projection["terminal_hashes"]==[x["terminal_sha256"] for x in terms],"HISTORICAL_OBSERVATIONS")
    projection_sha=old.sha(old.sl.canonical(projection));route=prepared["route"];base=prepared["base"]
    g={**g,"archive_key":prepared["archive_key"],"result_key":prepared["result_key"]}
    end_outer=clock.mono_end;clock.guard(end_outer,(WRITER_WINDOW+READER_WINDOW*2+TAIL_RESERVE)*10**9)
    old.mark("MATERIAL_GATE");writer=None;terminal_hashes=[x["terminal_sha256"] for x in terms];role_terms=[];role_proofs=[];writer_gate=None;writer_child=None
    for name,window,reserve in (("WRITER",WRITER_WINDOW,2*READER_WINDOW+TAIL_RESERVE),("READER_1",READER_WINDOW,READER_WINDOW+TAIL_RESERVE),("READER_2",READER_WINDOW,TAIL_RESERVE)):
        now=clock.guard(end_outer,(window+reserve)*10**9);end=min(end_outer-reserve*10**9,now+window*10**9)
        old.mark("MATERIAL_GATE");old.DIAG["material"]={"role":name,"stage":"GATE","effect":"NOT_ADMITTED","wait_exit":None,"closure":None}
        q,raw=gate(g,name,current,prior,terms,projection_sha,end,writer)
        old.mark("MATERIAL_STAGE");pin=old.sha(raw);staged,payload=port.material_stage_exact(name,raw,pin,g,clock)
        path=base+"/review-"+name.lower();stage.validate_stage_receipt(staged,name,path,g["material_source_manifest_sha256"],g["material_loader_sha256"],pin)
        def prelaunch():
            clock.guard(end);port.material_recheck_exact(payload,staged,end);clock.guard(end)
        old.mark("MATERIAL_LAUNCH");old.DIAG["material"]["effect"]="INTENT_RECORDED_EFFECT_UNKNOWN"
        child,proof=op.launch_role(route,path,g["nonce"],name,g["scope_sha256"],pin,g["material_source_manifest_sha256"],g["run_sha256"],g["claim_sha256"],end,clock,prelaunch,g["bootstrap_policy_sha256"])
        t=term(proof,g,name,pin);need(t not in terminal_hashes,"TERMINALS_DISTINCT");terminal_hashes.append(t);role_terms.append(t);role_proofs.append(proof)
        old.mark("MATERIAL_READBACK");old.DIAG["material"]["effect"]="ROLE_RETURNED_VERIFIED"
        if name=="WRITER":
            writer_gate=q;writer_child=child
            writer=port.material_read_writer(child["result_pin"],q,child,end)
            need(type(writer)is dict and set(writer)=={"binding","plan_sha","snapshot_sha","inventory_sha","files","dirs","bytes","omitted","result_pin","authority"} and writer["authority"] is False and writer["binding"]==child["binding"] and writer["plan_sha"]==child["plan_sha"] and writer["result_pin"]==child["result_pin"] and writer["files"]==8084 and writer["omitted"]==2,"WRITER_HOST_BIND")
            prior={**prior,"writer-tree.json":writer["result_pin"]}
        else:reader_bind(child,writer,name)
    clock.guard(end_outer);old.mark("MATERIAL_COMPLETE")
    public={"schema":"PUBLIC_NOEXEC_MATERIALIZATION_R001","status":"NOEXEC_TREE_TWO_RO_READBACKS_OBSERVED_REVIEW_HOLD","prior_r031_sha256":c.R031,"prior_r032_sha256":c.R032,"current_projection_sha256":projection_sha,"plan_sha256":writer["plan_sha"],"inventory_sha256":writer["inventory_sha"],"files":writer["files"],"dirs":writer["dirs"],"bytes":writer["bytes"],"original":8086,"omitted":2,"terminals":role_terms,"historical_descendants":"UNKNOWN","package_execution":False,"actual_abi":False,"authority":False}
    validate_public(old.sl.canonical(public));old.DIAG["material_public"]=public
    import resolution_controller as rc
    return rc.run(g,bundle,port,clock,prepared,writer_gate,writer_child,writer,role_proofs,public)
def validate_public(raw):
    q=loader.strict(raw,4096)
    c.exact(q,("schema","status","prior_r031_sha256","prior_r032_sha256","current_projection_sha256","plan_sha256","inventory_sha256","files","dirs","bytes","original","omitted","terminals","historical_descendants","package_execution","actual_abi","authority"),"PUBLIC")
    need(q["schema"]=="PUBLIC_NOEXEC_MATERIALIZATION_R001" and q["status"]=="NOEXEC_TREE_TWO_RO_READBACKS_OBSERVED_REVIEW_HOLD" and (q["prior_r031_sha256"],q["prior_r032_sha256"])==(c.R031,c.R032) and all(c.h(q[k]) for k in ("current_projection_sha256","plan_sha256","inventory_sha256")) and all(type(q[k])is int for k in ("files","dirs","bytes","original","omitted")) and (q["files"],q["original"],q["omitted"])==(8084,8086,2) and 0<q["dirs"]<=160001 and 0<q["bytes"]<=512*1024*1024 and type(q["terminals"])is list and len(q["terminals"])==3 and len(set(q["terminals"]))==3 and all(c.h(x) for x in q["terminals"]) and q["historical_descendants"]=="UNKNOWN" and all(q[k] is False for k in ("package_execution","actual_abi","authority")),"PUBLIC_BIND")
    return q
def actual_dispatch(*a,**k):raise ValueError("CONTINUATION_UNBOUND")
