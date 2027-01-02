"""Fixed new Node resolver-only role on existing trusted stock Podman route."""
import resolution_oci as oci
import resolution_receipt as rr
import native_static_receipt as nr
import outer_controller as old
import stock_material_operator as stock
import noexec_controller as c
ACTUAL_RESOLUTION_OPERATOR_SEAL="024def13a87ed18f82b9b02c516b0c2cf7b764052aab2a1d1390c341a14347af"
def need(x,k):rr.need(x,k)
def pull_exact(route,end,clock):
    need(ACTUAL_RESOLUTION_OPERATOR_SEAL is not None,"RESOLUTION_OPERATOR_UNBOUND")
    clock.guard(end,5*10**9);old.DIAG["node_image"]="INTENT_RECORDED_EFFECT_UNKNOWN"
    diag={}
    try:route.cmd(["pull","--platform=linux/amd64","--tls-verify=true","--authfile="+str(route.auth),"docker://"+oci.IMAGE],end/10**9,32768,diag)
    finally:
        # Reuse exact finite stock projection, keeping CP312 evidence separately.
        before=old.DIAG["image_route"];old.image_route_snapshot(diag);old.DIAG["node_image_route"]=old.DIAG["image_route"];old.DIAG["image_route"]=before
    clock.guard(end,2*10**9)
    raw=route.cmd(["image","inspect",oci.IMAGE],end/10**9,65536)
    x=rr.parse(raw,65536,10000);need(type(x)is list and len(x)==1,"RESOLUTION_IMAGE")
    y=x[0];need(y["Id"]==oci.CONFIG and y["Digest"]==oci.IMAGE.split("@")[1] and oci.IMAGE in y["RepoDigests"] and y["Os"]=="linux" and y["Architecture"]=="amd64","RESOLUTION_IMAGE")
    clock.guard(end);old.DIAG["node_image"]="RETURNED_VERIFIED"
def launch(route,review,g,receipt,end,clock,prelaunch):
    need(ACTUAL_RESOLUTION_OPERATOR_SEAL==oci.ACTUAL_SEAL==g["bootstrap_policy_sha256"] and old.pc.ACTUAL_SCOPE==g["bootstrap_policy_sha256"],"RESOLUTION_OPERATOR_UNBOUND")
    start=clock.guard(end,50*10**9);d=old.DIAG["resolution"];d["stage"]="CREATE"
    name,args,tail=oci.role_args(str(route.profile),review,g["nonce"],receipt["gate_sha256"])
    raw,_=stock.cmd(route,args,end,clock,32768,prelaunch);cid=old.operator.create_id_receipt(raw,{})
    d["stage"]="INSPECT_BEFORE";x=stock.inspect(route,cid,end,clock);oci.check_before(route,x,cid,name,set(),{})
    d["stage"]="INIT";raw,_=stock.cmd(route,["init",cid],end,clock,32768,prelaunch);need(raw.strip()==cid.encode(),"INIT")
    d["stage"]="OCI";x=stock.inspect(route,cid,end,clock);spec=route.spec(x,cid,end/10**9,{})
    observed={};d["oci"]=observed
    policy=oci.check_spec(route,spec,cid,review,g["nonce"],receipt["gate_sha256"],tail,observed)
    bind=old.pc.binding(cid,x)
    try:
        old.pc.check_live(bind);clock.guard(end,105*10**9);d["stage"]="START"
        def qa_start():
            prelaunch();clock.guard(end,105*10**9)
        raw,_=stock.cmd(route,["start",cid],end,clock,32768,qa_start);need(raw.strip()==cid.encode(),"START")
        d["stage"]="WAIT";raw,_=stock.cmd(route,["wait",cid],end,clock,4096);need(raw in (b"0",b"0\n",b"2",b"2\n"),"WAIT");ec=int(raw);d["wait_exit"]=ec
        d["stage"]="TERMINAL";x=stock.inspect(route,cid,end,clock);st=x["State"];need(old.operator.terminal_state(st)=="EXITED_PID0" and type(st["ExitCode"])is int and st["ExitCode"]==ec and st["OOMKilled"] is False,"TERMINAL")
        d["stage"]="CLOSURE";cl=old.pc.terminal(bind,end/10**9,lambda deadline,reserve:clock.guard(int(deadline*10**9),int(reserve*10**9)))
        d["closure"]={k:cl[k] for k in ("init","conmon","both_pidfd_exited","historical_descendant_closure")}
        d["stage"]="LOGS";raw,t=stock.cmd(route,["logs",cid],end,clock,131072);need(t["stderr_bytes"]==0,"STDERR")
        if ec==2:
            d["child_hold"]=nr.hold_qa(raw,ec);raise ValueError("RESOLUTION_CHILD_HOLD")
        need(ec==0 and len(raw)<=131072 and raw.endswith(b"\n") and raw.count(b"\n")==1,"RESOLUTION_WIRE")
        finished=clock.guard(end);d["stage"]="RETURNED"
        proof=dict(role="RESOLUTION",exit=0,pid=0,receipt_sha256=old.sha(raw),gate_sha256=receipt["gate_sha256"],custody_sha256=receipt["custody_sha256"],tree_receipt_sha256=receipt["tree_receipt_sha256"],run_sha256=g["run_sha256"],claim_sha256=g["claim_sha256"],policy_sha256=policy,closure=cl,start_ns=start,end_ns=finished,cli_eof=True,oci_verified=True,network_none=True,readonly_source=True,historical_descendants="UNKNOWN",authority=False)
        return raw,proof
    finally:old.pc.close(bind)
def actual_dispatch(*a,**k):raise ValueError("RESOLUTION_OPERATOR_UNBOUND")
