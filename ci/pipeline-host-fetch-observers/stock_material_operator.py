"""Fixed prospective stock sequential launch path. Actual gate unset."""
import json,math,re
import outer_controller as old
import stock_material_oci as oci
import stock_material_loader as loader
import noexec_controller as c
ACTUAL_STOCK_OPERATOR_SEAL="024def13a87ed18f82b9b02c516b0c2cf7b764052aab2a1d1390c341a14347af"
def need(x,k):
    if not x:raise ValueError(k)
def cmd(route,args,end,clock,cap=65536,prelaunch=None):
    clock.guard(end,2*10**9);route.recheck({},end/10**9);clock.guard(end,2*10**9)
    if args[0] in ("create","init","start"):
        def launch():
            if prelaunch is not None:prelaunch()
            route.admission_guard(end/10**9,50 if args[0]=="start" else 5)
    else:launch=prelaunch
    raw,t=old.bounded_cli(route.prefix+args,end,cap,clock,prelaunch=launch)
    route.recheck({},end/10**9);clock.guard(end);return raw,t
def inspect(route,cid,end,clock):
    raw,_=cmd(route,["container","inspect",cid],end,clock)
    def pairs(xs):
        d={}
        for k,v in xs:need(k not in d,"INSPECT_DUP");d[k]=v
        return d
    def finite(v):
        n=float(v);need(math.isfinite(n),"INSPECT_NUMBER");return n
    def reject(_):raise ValueError("INSPECT_NUMBER")
    q=json.loads(raw,object_pairs_hook=pairs,parse_float=finite,parse_constant=reject)
    need(type(q)is list and len(q)==1 and q[0]["Id"]==cid,"INSPECT");return q[0]
def receipt(raw,role):
    need(type(raw)is bytes and 0<len(raw)<=2049 and raw.count(b"\n")==1 and raw.endswith(b"\n"),"ROLE_WIRE")
    q=loader.strict(raw[:-1],2048)
    common={"role","binding","plan_sha","files","omitted","authority"}
    keys=common|({"result_pin","original"} if role=="WRITER" else {"snapshot_sha","inventory_sha","dirs","bytes","mount_sha","local_mount_id"})
    need(set(q)==keys and q["role"]==role and q["authority"] is False and all(c.h(q[k]) for k in ("binding","plan_sha")) and type(q["files"])is int and q["files"]==8084 and type(q["omitted"])is int and q["omitted"]==2,"ROLE_RECEIPT")
    if role=="WRITER":
        p=q["result_pin"];need(type(q["original"])is int and q["original"]==8086 and type(p)is dict and set(p)=={"device","inode","size","sha256"} and all(type(p[k])is int and p[k]>0 for k in ("device","inode","size")) and p["size"]<=16*1024*1024+128 and c.h(p["sha256"]),"WRITER_RECEIPT")
    else:need(all(c.h(q[k]) for k in ("snapshot_sha","inventory_sha","mount_sha")) and all(type(q[k])is int and q[k]>0 for k in ("dirs","bytes","local_mount_id")) and q["dirs"]<=160001 and q["bytes"]<=512*1024*1024,"READER_RECEIPT")
    return q
def launch_role(route,review,nonce,role,scope,gate,manifest,run,claim,end,clock,prelaunch,policy_sha):
    need(ACTUAL_STOCK_OPERATOR_SEAL is not None and ACTUAL_STOCK_OPERATOR_SEAL==policy_sha and oci.ACTUAL_SEAL==policy_sha and old.pc.ACTUAL_SCOPE==policy_sha,"STOCK_OPERATOR_UNBOUND")
    def mark(k):old.DIAG["material"]["stage"]=k
    start=clock.guard(end,50*10**9);mark("CREATE")
    name,args,tail=oci.role_args(route.profile,review,nonce,role,scope,gate,manifest,run,claim,end)
    raw,_=cmd(route,args,end,clock,32768,prelaunch);cid=old.operator.create_id_receipt(raw,{})
    mark("INSPECT_BEFORE");x=inspect(route,cid,end,clock);oci.check_before(route,x,cid,name,set(),{})
    mark("INIT");raw,_=cmd(route,["init",cid],end,clock,32768,prelaunch);need(raw.strip()==cid.encode(),"INIT")
    mark("OCI");x=inspect(route,cid,end,clock);spec=route.spec(x,cid,end/10**9,{})
    policy=oci.check_spec(route,spec,cid,review,nonce,role,scope,gate,manifest,run,claim,end,tail,{})
    bind=old.pc.binding(cid,x)
    try:
        old.pc.check_live(bind);clock.guard(end,50*10**9)
        mark("START");raw,_=cmd(route,["start",cid],end,clock,32768,prelaunch);need(raw.strip()==cid.encode(),"START")
        mark("WAIT");raw,_=cmd(route,["wait",cid],end,clock,4096);need(raw in (b"0",b"0\n",b"2",b"2\n"),"WAIT");exitcode=int(raw);old.DIAG["material"]["wait_exit"]=exitcode
        mark("TERMINAL");x=inspect(route,cid,end,clock);st=x["State"];need(old.operator.terminal_state(st)=="EXITED_PID0" and type(st["ExitCode"])is int and st["ExitCode"]==exitcode and st["OOMKilled"] is False,"TERMINAL")
        mark("CLOSURE");cl=old.pc.terminal(bind,end/10**9,lambda deadline,reserve:clock.guard(int(deadline*10**9),int(reserve*10**9)))
        old.DIAG["material"]["closure"]={k:cl[k] for k in ("init","conmon","both_pidfd_exited","historical_descendant_closure")}
        mark("LOGS");raw,t=cmd(route,["logs",cid],end,clock,4096);need(t["stderr_bytes"]==0,"STDERR")
        if exitcode==2:
            if 0<len(raw)<=2049 and raw.endswith(b"\n"):
                try:q=loader.strict(raw[:-1],2048)
                except (ValueError,UnicodeError,RecursionError):q=None
                if type(q)is dict and set(q)=={"authority","status","phase","role_phase","check"} and q["authority"] is False and q["status"]=="NOEXEC_ROLE_HOLD_NO_RETRY" and q["phase"] in ("ENTRY","ADMISSION","CAPTURE","MODULES","ROLE") and (q["role_phase"] is None or q["role_phase"] in loader.ROLE_PHASES) and type(q["check"])is str and q["check"] in loader.HOLD_CODES:
                    old.DIAG["material"]["child_hold"]=q
            raise ValueError("CHILD_HOLD_NO_RETRY")
        need(exitcode==0,"CHILD_HOLD_NO_RETRY")
        mark("RECEIPT");q=receipt(raw,role);finished=clock.guard(end)
        proof={"role":role,"cid_sha256":old.sha(cid.encode()),"start_ns":start,"end_ns":finished,"policy_sha256":policy,"closure":cl,"receipt_sha256":old.sha(raw),"exit":0,"pid":0,"historical_descendants":"UNKNOWN","authority":False,"cli_eof":True,"oci_verified":True,"network_none":True,"readonly_source":True,"scope_sha256":scope,"role_gate_sha256":gate,"source_manifest_sha256":manifest,"run_sha256":run,"claim_sha256":claim}
        mark("RETURNED");return q,proof
    finally:old.pc.close(bind)
def actual_dispatch(*a,**k):raise ValueError("STOCK_OPERATOR_UNBOUND")
