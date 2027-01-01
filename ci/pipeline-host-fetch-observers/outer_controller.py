"""Outer trusted managed lifecycle. Host fetch only; observers network-none.
No actual source/owner/runner gate bound here."""
import os,subprocess,selectors,select,time,hashlib,json,re,math
import observer_oci as oci
import managed_closure as pc
import podman_operator_npm as operator
import source_loader as sl
import host_readback as hr
import stage_bundle as stage
import private_result_lane as result
import inspection_workflow as w
import package_admission as pkg
import archive_inspection as obs
import watchdog_anchor as wa
import batch_inspection as batch
ACTUAL_OUTER_SEAL="b208b34348b64726710f881cfc06bee1f517c03efa4ac2d1e329bcfe20568ceb"
ACTUAL_HOST_EGRESS_POLICY="d20791922d8527d6b5e9a3300c0396dd57493eab44ba3c050c801292115f2b98"
ACTUAL_ROOT_PORT_SEAL="6128fb7d5e5b9b611c0e9c00e8fd5af26517b6d544ed66ba6bd9da7ac62b8703"
PARENT="45fd973f0caa7da91fefa1b9720a4664a8f2b46a"
IMAGE=oci.IMAGE
HOST_EGRESS="TRUSTED_FIXED_APP_HTTPS_ONLY_KERNEL_EGRESS_UNRESTRICTED"
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def sha(b):return hashlib.sha256(b).hexdigest()
def h(s):return type(s)is str and re.fullmatch("[a-f0-9]{64}",s) is not None
def role_receipt(raw,role):
    need(type(raw)is bytes and 0<len(raw)<=1024 and raw.endswith(b"\n") and raw.count(b"\n")==1,"ROLE_WIRE")
    q=sl.strict(raw[:-1],1024)
    expected={"ACQUIRE":"acquire.transport","OBSERVER_1":"observer-1.json","OBSERVER_2":"observer-2.json"}[role]
    need(set(q)=={"name","body_bytes","body_sha256","size","sha256","device","inode","authority"} and q["name"]==expected and q["authority"] is False and all(h(q[k]) for k in ("body_sha256","sha256")) and all(type(q[k])is int and q[k]>0 for k in ("body_bytes","size","device","inode")) and q["body_bytes"]<=result.CAP and q["body_bytes"]<q["size"]<=q["body_bytes"]+128,"ROLE_RECEIPT")
    return q
def receipt_pin(q):return {k:q[k] for k in ("device","inode","size","sha256")}
def host_fetch_argv(base,manifest,role_gate,scope,run_sha,claim_sha,phase_end_ns):
    sl.review_path("ACQUIRE",base)
    need(all(h(x) for x in (manifest,role_gate,scope,run_sha,claim_sha)) and type(phase_end_ns)is int and phase_end_ns>0,"HOST_ARGV")
    return ["/usr/bin/sudo","-n","/usr/bin/env","-i","HOME=/nonexistent","TMPDIR=/nonexistent","PATH=/usr/bin:/bin","LANG=C.UTF-8",
            "/usr/bin/setpriv","--reuid=65532","--regid=65532","--clear-groups","--no-new-privs","--bounding-set=-all","--inh-caps=-all","--ambient-caps=-all",
            "/usr/bin/python3.12","-I","-B","-S",base+"/source_loader.py","ACQUIRE",base,manifest,role_gate,scope,run_sha,claim_sha,str(phase_end_ns)]

class Clock:
    def __init__(self,wall_end_ns,mono_end_ns,anchor):
        need(wa.verify(anchor)==mono_end_ns,"WATCHDOG_ANCHOR")
        self.anchor=anchor;self.group=anchor["group"]
        self.wall_end=wall_end_ns;self.mono_end=mono_end_ns;self.w0=self.last_wall=time.time_ns();self.t0=self.last=time.monotonic_ns()
        need(type(wall_end_ns)is int and type(mono_end_ns)is int and self.w0<wall_end_ns and self.t0<mono_end_ns,"OUTER_CLOCK")
    def guard(self,end_ns,reserve_ns=0):
        wa.require_group(os.getpgrp(),self.group);w0=time.time_ns();t=time.monotonic_ns()
        need(self.last<=t and self.last_wall<=w0 and abs((w0-self.w0)-(t-self.t0))<=2*10**9 and t+reserve_ns<min(end_ns,self.mono_end) and w0+reserve_ns<self.wall_end,"OUTER_CLOCK")
        self.last=t;self.last_wall=w0;return t

def bounded_cli(argv,end_ns,cap,clock,cwd="/",prelaunch=None):
    """Fixed caller-only Popen; stdout/stderr bounded and never echoed.
    Actual process group/kill/reap authority for failure remains external.
    Exact direct client closure on success; timeout unknown burns scope."""
    need(ACTUAL_OUTER_SEAL is not None,"OUTER_CLIENT_UNBOUND")
    clock.guard(end_ns,2*10**9)
    if prelaunch is not None:prelaunch();clock.guard(end_ns,2*10**9)
    p=subprocess.Popen(argv,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,cwd=cwd,
                       env={"PATH":"/usr/bin:/bin","LANG":"C","HOME":"/nonexistent"},start_new_session=False)
    out=[bytearray(),bytearray()];eof=[False,False];pidfd=None
    try:
        wa.require_group(os.getpgid(p.pid),clock.group);pidfd=os.pidfd_open(p.pid,0)
        with selectors.DefaultSelector() as s:
            for i,f in enumerate((p.stdout,p.stderr)):os.set_blocking(f.fileno(),False);s.register(f,selectors.EVENT_READ,i)
            while s.get_map():
                now=clock.guard(end_ns)
                for k,_ in s.select(min(0.1,(end_ns-now)/10**9)):
                    i=k.data;b=os.read(k.fileobj.fileno(),min(4096,cap+1-len(out[i])))
                    if b:out[i].extend(b);need(len(out[i])<=cap,"CLIENT_OUTPUT_CAP")
                    else:eof[i]=True;s.unregister(k.fileobj)
            now=clock.guard(end_ns)
            rc=p.wait(timeout=(end_ns-now)/10**9)
            clock.guard(end_ns);need(rc==0 and all(eof),"CLIENT_EXIT")
            poll=select.poll();poll.register(pidfd,select.POLLIN);events=poll.poll(0);need(len(events)==1 and events[0][0]==pidfd and bool(events[0][1]&select.POLLIN) and not events[0][1]&(select.POLLERR|select.POLLNVAL),"CLIENT_PIDFD")
            return bytes(out[0]),{"exit":0,"stdout_eof":True,"stderr_eof":True,"direct_reaped":True,"direct_pidfd_exited":True,"direct_group_verified":True,"historical_descendants":"UNKNOWN","stdout_bytes":len(out[0]),"stderr_bytes":len(out[1])}
    finally:
        p.stdout.close();p.stderr.close()
        if pidfd is not None:os.close(pidfd)
        # No signal, cleanup or retry from this function. Actual outer
        # watchdog owns separate bounded containment/unknown closure handling.

def host_fetch(base,manifest,role_gate,scope,run_sha,claim_sha,phase_end_ns,clock,tool_receipt_sha,egress_policy_sha,egress_adoption_sha,prelaunch):
    need(ACTUAL_OUTER_SEAL is not None and ACTUAL_HOST_EGRESS_POLICY is not None and ACTUAL_HOST_EGRESS_POLICY==egress_policy_sha and h(egress_adoption_sha) and h(tool_receipt_sha),"HOST_EGRESS_UNBOUND")
    raw,terminal=bounded_cli(host_fetch_argv(base,manifest,role_gate,scope,run_sha,claim_sha,phase_end_ns),phase_end_ns,4096,clock,base,prelaunch)
    q=role_receipt(raw,"ACQUIRE");need(terminal["stderr_bytes"]==0,"HOST_STDERR")
    # Direct setpriv/sudo wrapper exact exit/EOF + trusted acquisition port
    # receipt; historical process tree is not proven; external adoption needed.
    return q,{**terminal,"scope_sha256":scope,"role_gate_sha256":role_gate,"source_manifest_sha256":manifest,"run_sha256":run_sha,"claim_sha256":claim_sha,"tool_receipt_sha256":tool_receipt_sha,"egress_policy_sha256":egress_policy_sha,"egress_adoption_sha256":egress_adoption_sha}

def cmd(route,args,end_ns,clock,cap=65536,prelaunch=None):
    clock.guard(end_ns,2*10**9);route.recheck({},end_ns/10**9);clock.guard(end_ns,2*10**9)
    raw,t=bounded_cli(route.prefix+args,end_ns,cap,clock,prelaunch=prelaunch)
    route.recheck({},end_ns/10**9);clock.guard(end_ns)
    return raw,t
def inspect(route,cid,end,clock):
    raw,t=cmd(route,["container","inspect",cid],end,clock)
    def unique(seq):
        q={}
        for k,v in seq:need(k not in q,"INSPECT_DUP");q[k]=v
        return q
    def finite(v):
        n=float(v);need(math.isfinite(n),"INSPECT_NUMBER");return n
    def bad(_):raise Hold("INSPECT_NUMBER")
    x=json.loads(raw,object_pairs_hook=unique,parse_constant=bad,parse_float=finite)
    need(type(x)is list and len(x)==1 and x[0]["Id"]==cid,"INSPECT");return x[0],t
def observer(route,review,nonce,role,scope,gate,manifest,run_sha,claim_sha,end_ns,clock,prelaunch,bootstrap_policy_sha):
    need(ACTUAL_OUTER_SEAL is not None and pc.ACTUAL_SCOPE==bootstrap_policy_sha and oci.ACTUAL_SEAL==bootstrap_policy_sha and h(bootstrap_policy_sha),"OBSERVER_ADAPTER_UNBOUND")
    start=clock.guard(end_ns,50*10**9)
    name,args,tail=oci.role_args(route.profile,review,nonce,role,scope,gate,manifest,run_sha,claim_sha,end_ns)
    raw,t=cmd(route,args,end_ns,clock,32768,prelaunch);cid=operator.create_id_receipt(raw,{})
    x,_=inspect(route,cid,end_ns,clock);oci.check_before(route,x,cid,name,set())
    raw,_=cmd(route,["init",cid],end_ns,clock,32768,prelaunch);need(raw.strip()==cid.encode(),"INIT")
    x,_=inspect(route,cid,end_ns,clock);spec=route.spec(x,cid,end_ns/10**9,{})
    projection={};policy=oci.check_spec(route,spec,cid,review,nonce,role,scope,gate,manifest,run_sha,claim_sha,end_ns,tail,projection)
    bind=pc.binding(cid,x)
    try:
        pc.check_live(bind);clock.guard(end_ns,50*10**9)
        raw,_=cmd(route,["start",cid],end_ns,clock,32768,prelaunch);need(raw.strip()==cid.encode(),"START")
        raw,_=cmd(route,["wait",cid],end_ns,clock,4096);need(raw in (b"0\n",b"0"),"WAIT")
        x,_=inspect(route,cid,end_ns,clock);st=x["State"]
        need(operator.terminal_state(st)=="EXITED_PID0" and type(st["ExitCode"])is int and st["ExitCode"]==0 and st["OOMKilled"] is False,"TERMINAL")
        closure=pc.terminal(bind,end_ns/10**9,lambda deadline,reserve:clock.guard(int(deadline*10**9),int(reserve*10**9)))
        raw,t=cmd(route,["logs",cid],end_ns,clock,4096)
        need(t["stderr_bytes"]==0,"OBSERVER_STDERR")
        q=role_receipt(raw,role);end=clock.guard(end_ns)
        proof={"role":role,"cid_sha256":sha(cid.encode()),"start_ns":start,"end_ns":end,
               "policy_sha256":policy,"closure":closure,"receipt_sha256":sha(raw),"exit":0,"pid":0,
               "historical_descendants":"UNKNOWN","authority":False,"cli_eof":True,"oci_verified":True,"network_none":True,"readonly_source":True,
               "scope_sha256":scope,"role_gate_sha256":gate,"source_manifest_sha256":manifest,"run_sha256":run_sha,"claim_sha256":claim_sha}
        return q,proof
    finally:pc.close(bind)

def observer_terminal(role,proof,source_sha,transport_sha,custody_sha,batch_sha,root_readback_sha):
    """Shape bridge from exact direct owned OCI route and independent host
    receipt. Authentication/host readback outside this function mandatory."""
    need(type(role)is int and role in (1,2) and proof["role"]==f"OBSERVER_{role}" and proof["exit"]==0 and proof["pid"]==0 and proof["historical_descendants"]=="UNKNOWN" and proof["authority"] is False and all(h(x) for x in (source_sha,transport_sha,custody_sha,batch_sha,root_readback_sha)),"OBSERVER_PROOF")
    need(proof.get("source_manifest_sha256")==source_sha,"OBSERVER_SOURCE_BIND")
    need(type(proof)is dict and set(proof)=={"role","cid_sha256","start_ns","end_ns","policy_sha256","closure","receipt_sha256","exit","pid","historical_descendants","authority","cli_eof","oci_verified","network_none","readonly_source","scope_sha256","role_gate_sha256","source_manifest_sha256","run_sha256","claim_sha256"} and all(proof[k] is True for k in ("cli_eof","oci_verified","network_none","readonly_source")) and all(h(proof[k]) for k in ("cid_sha256","policy_sha256","receipt_sha256","scope_sha256","role_gate_sha256","source_manifest_sha256","run_sha256","claim_sha256")),"OBSERVER_PROOF")
    c=proof["closure"];need(type(c)is dict and set(c)=={"init","conmon","both_pidfd_exited","historical_descendant_closure"} and c["both_pidfd_exited"] is True and c["historical_descendant_closure"]=="UNKNOWN" and all(c[k] in ("SCOPE_ABSENT_HISTORICAL_UNKNOWN","SAME_SCOPE_CURRENT_EMPTY") for k in ("init","conmon")),"OBSERVER_CLOSURE")
    need(type(proof["start_ns"]) is int and type(proof["end_ns"]) is int and 0<=proof["start_ns"]<proof["end_ns"] and proof["end_ns"]-proof["start_ns"]<=450*10**9,"OBSERVER_TIMING")
    return {"role":role,"source_sha256":source_sha,"transport_sha256":transport_sha,"custody_sha256":custody_sha,
            "batch_sha256":batch_sha,"terminal_sha256":w.d(proof),"owned_invocation_sha256":proof["cid_sha256"],
            "root_readback_sha256":root_readback_sha,"started_ns":proof["start_ns"],"finished_ns":proof["end_ns"],
            "exit":0,"pid":0,"owned_reaped":True,"eof":True,"network_none":True,"readonly_source":True,"scope_history":"UNKNOWN"}

def outer_gate(raw,pin,now_unix):
    need(h(pin) and sha(raw)==pin,"OWNER_PIN");g=sl.strict(raw,32768)
    keys={"schema","parent","branch","runner","run_attempt","nonce","source_manifest_sha256","loader_sha256","outer_manifest_sha256","publication_contract_sha256","owner_receipt_sha256","review_sha256","claim_sha256","egress_adoption_sha256","egress_policy_sha256","managed_lifecycle_sha256","quota_proof_sha256","root_port_source_sha256","bootstrap_policy_sha256","receipt_validator_source_sha256","watchdog_policy_sha256","tool_policy_sha256","ca_policy_sha256","ca_expected_sha256","quota_contract_sha256","approved_unix","expiry_unix","host_egress","watchdog_residual","authority"}
    need(set(g)==keys and g["schema"]=="HOST_FETCH_TWO_OBSERVERS_OWNER_SCOPE_R003" and g["parent"]==PARENT and g["branch"]=="refs/heads/codex/pipeline-host-fetch-observers-r001-once-20270101" and g["runner"]=="ubuntu24/20261129.29.1" and type(g["run_attempt"])is int and g["run_attempt"]==1 and g["host_egress"]==HOST_EGRESS and g["watchdog_residual"]=="COOPERATIVE_DEADLINES_CROSS_UID_TERMINATION_AND_PROVIDER_DISPOSAL_UNKNOWN" and g["authority"] is False,"OWNER_SCOPE")
    need(all(h(g[k]) for k in ("nonce","source_manifest_sha256","loader_sha256","outer_manifest_sha256","publication_contract_sha256","owner_receipt_sha256","review_sha256","claim_sha256","egress_adoption_sha256","egress_policy_sha256","managed_lifecycle_sha256","quota_proof_sha256","root_port_source_sha256","bootstrap_policy_sha256","receipt_validator_source_sha256","watchdog_policy_sha256","tool_policy_sha256","ca_policy_sha256","ca_expected_sha256","quota_contract_sha256")),"OWNER_HASH")
    a,e=g["approved_unix"],g["expiry_unix"]
    need(type(a)is int and type(e)is int and type(now_unix)is int and e-a==2700 and a<=now_unix<e and e-now_unix>=2010,"OWNER_RESERVE")
    return g

def role_gate(g,role,archive_key,result_key,phase_end_ns,ca_sha=None,transport=None,keys=None,prior=None):
    base={"schema":"FIXED_HOST_FETCH_ROLE_GATE_R001","role":role,"source_manifest_sha256":g["source_manifest_sha256"],
          "scope_sha256":g["scope_sha256"],"run_sha256":g["run_sha256"],"claim_sha256":g["claim_sha256"],"nonce":g["nonce"],
          "preflight_binding_sha256":g["preflight_binding_sha256"],"phase_end_ns":phase_end_ns,"archive_key":archive_key,"result_key":result_key,"authority":False}
    if role=="ACQUIRE":
        need(h(ca_sha),"CA_PIN");base.update(ca_sha256=ca_sha,reconcile_end_ns=phase_end_ns+60*10**9,termination_consent=None,watchdog_group=g["watchdog_group"])
    else:
        need(role in ("OBSERVER_1","OBSERVER_2") and type(transport)is dict and type(keys)is tuple and type(prior)is dict,"ROLE_INPUT")
        base.update(transport=transport,file_keys=keys,prior=prior)
    raw=sl.canonical(base);sl.validate_gate(raw,sha(raw),role,g["source_manifest_sha256"],g["scope_sha256"],g["run_sha256"],g["claim_sha256"]);return raw

def validate_final_public(raw):
    p=sl.strict(raw,w.PUBLIC_CAP)
    keys={"schema","status","scope_sha256","fetch_sha256","batch_sha256","transport_sha256","terminal_hashes","class_order","hold_order","rows","authority","raw_emitted","independent_review_verified"}
    kinds=sorted(obs.CLASS_DISPOSITIONS)
    holds=["ACCEPT_DEPENDENCIES_REVIEW","BIN_DRIFT","BIN_UNPROJECTED_REVIEW","DECLARATION_DRIFT","INSTALL_BEHAVIOR_REVIEW","OPTIONAL_OVERRIDE_REVIEW","SCRIPT_DIGEST_DRIFT","SCRIPT_PRESENCE_DRIFT","UNEXPECTED_PAYLOAD","UNPROJECTED_METADATA"]
    need(set(p)==keys and p["schema"]=="PUBLIC_ARCHIVE_INSPECTION_DIGESTS_R001" and p["status"]=="REVIEW_HOLD" and p["scope_sha256"]==pkg.SCOPE_SHA and p["fetch_sha256"]==batch.FETCH_SHA and all(h(p[k]) for k in ("batch_sha256","transport_sha256")) and all(p[k] is False for k in ("authority","raw_emitted","independent_review_verified")) and p["class_order"]==kinds and p["hold_order"]==holds,"PUBLIC_SCHEMA")
    t=p["terminal_hashes"];need(type(t)is list and len(t)==2 and all(h(x) for x in t) and t[0]!=t[1],"PUBLIC_TERMINALS")
    rows=p["rows"];need(type(rows)is list and len(rows)==225,"PUBLIC_ROWS")
    for i,r in enumerate(rows):
        need(type(r)is list and len(r)==5 and type(r[0])is int and r[0]==i and h(r[1]) and h(r[2]) and type(r[3])is list and len(r[3])==len(kinds) and all(type(n)is int and 0<=n<=4096 for n in r[3]) and type(r[4])is int and 0<=r[4]<(1<<len(holds)),"PUBLIC_ROW")
    return p

# Immutable policy references are acyclic. No predicted actual run/PID/mount,
# actual observation receipt hash or watchdog terminal in the owner gate.
PREPARED_BINDINGS=("scope_sha256","claim_sha256","owner_receipt_sha256","outer_manifest_sha256","run_sha256","nonce","egress_adoption_sha256","egress_policy_sha256","quota_proof_sha256","managed_lifecycle_sha256","root_port_source_sha256","bootstrap_policy_sha256","receipt_validator_source_sha256")
FRESH_POLICIES={"TOOL":"tool_policy_sha256","CA":"ca_policy_sha256","QUOTA":"quota_contract_sha256","WATCHDOG":"watchdog_policy_sha256"}
def bind_current_run(g,gate_pin,identity,bootstrap):
    """Authenticated provider identity/bootstrap still external; this is exact
    shape and binding, not proof from caller-created strings."""
    need(type(identity)is dict and set(identity)=={"schema","run_id","attempt","ref","commit_sha","tree_sha","parent_sha","source_manifest_sha256","outer_manifest_sha256","publication_contract_sha256","scope_sha256","claim_sha256","nonce","event","created","deleted","authority"} and identity["schema"]=="CURRENT_HOST_FETCH_RUN_R001","RUN_IDENTITY")
    need(type(identity["run_id"])is int and identity["run_id"]>0 and type(identity["attempt"])is int and identity["attempt"]==1 and identity["ref"]==g["branch"] and type(identity["commit_sha"])is str and re.fullmatch("[a-f0-9]{40}",identity["commit_sha"]) and type(identity["tree_sha"])is str and re.fullmatch("[a-f0-9]{40}",identity["tree_sha"]) and identity["parent_sha"]==g["parent"] and identity["event"]=="push" and identity["created"] is True and identity["deleted"] is False and identity["authority"] is False,"RUN_BIND")
    need(identity["scope_sha256"]==gate_pin and all(identity[k]==g[k] for k in ("source_manifest_sha256","outer_manifest_sha256","publication_contract_sha256","claim_sha256","nonce")),"RUN_BIND")
    run_sha=w.d(identity)
    keys={"schema","bootstrap_policy_sha256","owner_gate_sha256","outer_manifest_sha256","publication_contract_sha256","owner_receipt_sha256","review_sha256","run_sha256","claim_sha256","nonce","bootstrap_invocation_sha256","verification_receipt_sha256","publication_readback_sha256","commit_sha","tree_sha","authority"}
    need(type(bootstrap)is dict and set(bootstrap)==keys and bootstrap["schema"]=="EXTERNAL_BOOTSTRAP_BINDING_R001" and bootstrap["owner_gate_sha256"]==gate_pin and bootstrap["run_sha256"]==run_sha and bootstrap["commit_sha"]==identity["commit_sha"] and bootstrap["tree_sha"]==identity["tree_sha"] and bootstrap["authority"] is False,"BOOTSTRAP_BIND")
    need(all(bootstrap[k]==g[k] for k in ("bootstrap_policy_sha256","outer_manifest_sha256","publication_contract_sha256","owner_receipt_sha256","review_sha256","claim_sha256","nonce")) and all(h(bootstrap[k]) for k in ("bootstrap_invocation_sha256","verification_receipt_sha256","publication_readback_sha256")),"BOOTSTRAP_BIND")
    return run_sha

def fresh_observation(kind,pair,g,clock,now):
    """Fresh current observed bytes + distinct validation of those bytes.
    No pre-run digest prediction; source gates/authentication still unbound."""
    need(kind in FRESH_POLICIES and type(pair)is dict and set(pair)=={"observed","validation"},"FRESH_PAIR")
    raw=pair["observed"];verify=pair["validation"]
    o=sl.strict(raw,32768);v=sl.strict(verify,8192);policy=g[FRESH_POLICIES[kind]]
    common=("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")
    keys={"schema","kind","policy_sha256","observation_invocation_sha256","started_ns","finished_ns","facts","authority"}|set(common)
    need(set(o)==keys and o["schema"]=="CURRENT_PREFLIGHT_OBSERVATION_R003" and o["kind"]==kind and o["policy_sha256"]==policy and all(o[k]==g[k] for k in common) and h(o["observation_invocation_sha256"]) and o["authority"] is False,"FRESH_OBSERVATION")
    need(type(o["started_ns"])is int and type(o["finished_ns"])is int and clock.t0<=o["started_ns"]<o["finished_ns"]<=now,"FRESH_TIMING")
    keys={"schema","kind","policy_sha256","observed_sha256","validator_source_sha256","validator_invocation_sha256","terminal_sha256","started_ns","finished_ns","verdict","authority"}|set(common)
    need(set(v)==keys and v["schema"]=="CURRENT_PREFLIGHT_VALIDATION_R003" and v["kind"]==kind and v["policy_sha256"]==policy and all(v[k]==g[k] for k in common) and v["observed_sha256"]==sha(raw) and v["validator_source_sha256"]==g["receipt_validator_source_sha256"] and h(v["validator_invocation_sha256"]) and v["validator_invocation_sha256"]!=o["observation_invocation_sha256"] and h(v["terminal_sha256"]) and v["verdict"]=="CURRENT_VALIDATED_SHAPE" and v["authority"] is False,"FRESH_VALIDATION")
    need(type(v["started_ns"])is int and type(v["finished_ns"])is int and o["finished_ns"]<=v["started_ns"]<v["finished_ns"]<=now,"VALIDATION_TIMING")
    return o["facts"],sha(raw),sha(verify),o["observation_invocation_sha256"],v["validator_invocation_sha256"]

def validate_prepared(prepared,g,clock,*,image_required=True):
    keys={"route","base","archive_key","result_key","image_exact","current_source_exact","host_app_only_adopted","clock_deadline_ns","clock_wall_end_ns","neutral_host_receipt_sha256","fresh_receipts"}|set(PREPARED_BINDINGS)
    need(type(prepared)is dict and set(prepared)==keys and type(image_required)is bool and prepared["image_exact"] is image_required and all(prepared[k] is True for k in ("current_source_exact","host_app_only_adopted")),"PREFLIGHT")
    need(all(h(prepared[k]) and prepared[k]==g[k] for k in PREPARED_BINDINGS),"PREFLIGHT_BIND")
    need(type(prepared["clock_deadline_ns"])is int and prepared["clock_deadline_ns"]==clock.mono_end and type(prepared["clock_wall_end_ns"])is int and prepared["clock_wall_end_ns"]==clock.wall_end and prepared["clock_wall_end_ns"]==g["expiry_unix"]*10**9 and type(clock.t0)is int and 0<clock.mono_end-clock.t0<=1980*10**9,"WATCHDOG_BIND")
    need(h(prepared["neutral_host_receipt_sha256"]),"NEUTRAL_HOST_RECEIPT")
    now=clock.guard(clock.mono_end)
    pairs=prepared["fresh_receipts"];need(type(pairs)is dict and set(pairs)==set(FRESH_POLICIES),"FRESH_SET")
    current={};digests={};origins=set();validators=set()
    for kind,pair in pairs.items():
        facts,observed,validation,origin,validator=fresh_observation(kind,pair,g,clock,now)
        current[kind]=facts;digests[kind]={"observed_sha256":observed,"validation_sha256":validation}
        origins.add(origin);validators.add(validator)
    need(not origins&validators,"FRESH_DISTINCT_INVOCATIONS")
    t=current["TOOL"]
    need(type(t)is dict and set(t)=={"runner","python_version","toolchain_sha256","installed_verified","setpriv_verified"} and t["runner"]==g["runner"] and t["python_version"]=="3.12.3" and h(t["toolchain_sha256"]) and t["installed_verified"] is True and t["setpriv_verified"] is True,"TOOL_FACTS")
    c=current["CA"]
    need(type(c)is dict and set(c)=={"path","content_sha256","bytes","root_owned","nonwritable","hostname_verification","keylog_disabled"} and c["path"]=="/etc/ssl/certs/ca-certificates.crt" and c["content_sha256"]==g["ca_expected_sha256"] and type(c["bytes"])is int and 0<c["bytes"]<=1024*1024 and all(c[k] is True for k in ("root_owned","nonwritable","hostname_verification","keylog_disabled")),"CA_FACTS")
    q=current["QUOTA"]
    need(type(q)is dict and set(q)=={"archive","result","parent_identity","empty","mount_policy"} and q["empty"] is True and q["mount_policy"]=="RW_PRIVATE_NOSUID_NODEV_NOEXEC","QUOTA_FACTS")
    parent=q["parent_identity"];need(type(parent)is list and len(parent)==5 and all(type(x)is int and x>=0 for x in parent) and parent[0]>0 and parent[1]>0 and parent[2:]==[0,0,0o711],"QUOTA_PARENT")
    roots=[]
    for name,size,inodes in (("archive",335544320,4096),("result",671088640,262144)):
        r=q[name];need(type(r)is dict and set(r)=={"device","inode","uid","gid","mode","mount_id","bytes","inodes"} and all(type(x)is int for x in r.values()) and r["device"]>0 and r["inode"]>0 and r["mount_id"]>0 and r["uid"]==r["gid"]==65532 and r["mode"]==0o700 and r["bytes"]==size and r["inodes"]==inodes,"QUOTA_ROOT")
        need(type(prepared[name+"_key"])is tuple and all(type(x)is int for x in prepared[name+"_key"]) and prepared[name+"_key"]==(r["device"],r["inode"]),"QUOTA_KEY")
        roots.append(r)
    need(roots[0]["device"]!=roots[1]["device"] and roots[0]["mount_id"]!=roots[1]["mount_id"],"QUOTA_DISTINCT")
    wd=current["WATCHDOG"]
    need(type(wd)is dict and set(wd)=={"clock_t0_ns","wall_t0_ns","mono_end_ns","wall_end_ns","outer_limit_ns","owned_invocation_sha256","direct_group_membership_verified","runner_timeout_configured","privileged_or_other_uid_absolute_termination","managed_container_external_absolute","coverage","group","anchor_sha256","no_retry"} and all(type(wd[k])is int for k in ("clock_t0_ns","wall_t0_ns","mono_end_ns","wall_end_ns","outer_limit_ns")) and (wd["clock_t0_ns"],wd["wall_t0_ns"],wd["mono_end_ns"],wd["wall_end_ns"],wd["outer_limit_ns"])==(clock.t0,clock.w0,clock.mono_end,clock.wall_end,1980*10**9) and h(wd["owned_invocation_sha256"]) and wd["direct_group_membership_verified"] is True and wd["runner_timeout_configured"] is True and wd["privileged_or_other_uid_absolute_termination"] is False and wd["managed_container_external_absolute"] is False and wd["coverage"]=="RUNNER_TIMEOUT_CONFIGURED_CROSS_UID_TERMINATION_UNKNOWN_MANAGED_SCOPE_UNKNOWN" and type(wd["group"])is int and wd["group"]==clock.group and wd["anchor_sha256"]==w.d(clock.anchor) and wd["no_retry"] is True,"WATCHDOG_FACTS")
    # Fresh computed hashes, never caller pre-predicted in owner gate.
    preflight_hash=w.d({"bindings":{k:g[k] for k in PREPARED_BINDINGS},"policies":{k:g[v] for k,v in FRESH_POLICIES.items()},"fresh_receipt_digests":digests,"neutral_host_receipt_sha256":prepared["neutral_host_receipt_sha256"], "ca_expected_sha256":g["ca_expected_sha256"]})
    return {**prepared,"preflight_binding_sha256":preflight_hash,"fresh_receipt_digests":digests,"tool_receipt_sha256":digests["TOOL"]["observed_sha256"],
            "ca_receipt_sha256":digests["CA"]["observed_sha256"],"ca_sha256":c["content_sha256"],
            "quota_receipt_sha256":digests["QUOTA"]["observed_sha256"],"watchdog_receipt_sha256":digests["WATCHDOG"]["observed_sha256"]}
def staged_path(receipt,role,base,g,gate_pin):
    path=base+"/review-"+role.lower()
    stage.validate_stage_receipt(receipt,role,path,g["source_manifest_sha256"],g["loader_sha256"],gate_pin)
    return path
def stage_launch_guard(root_port,receipt,g,clock,end_ns):
    """Independent current retained parent/review identity + exact file check
    after route checks and immediately before each launch. No atomic rename
    protection against malicious runner: trusted runner remains prerequisite."""
    def check():
        clock.guard(end_ns,2*10**9)
        observed=root_port.recheck_stage_exact(receipt,g,clock,end_ns)
        stage.validate_stage_receipt(observed,receipt["role"],receipt["path"],receipt["source_manifest_sha256"],receipt["loader_sha256"],receipt["gate_sha256"])
        need(observed==receipt,"STAGE_DRIFT")
        clock.guard(end_ns,2*10**9)
    return check

def run_fixed_lane(gate_raw,gate_pin,source_bundle,root_port,clock,run_identity=None,bootstrap=None):
    """Exact prospective orchestration. root_port is still unbound privileged
    fixed stage/quota/readback seam; never a generic command or network port.
    Result raw bytes stay on root's private quota lane and final compare there."""
    need(ACTUAL_OUTER_SEAL is not None,"OUTER_UNBOUND")
    g=outer_gate(gate_raw,gate_pin,int(time.time()));g["scope_sha256"]=gate_pin
    need(ACTUAL_OUTER_SEAL==g["bootstrap_policy_sha256"],"BOOTSTRAP_POLICY_UNBOUND")
    g["run_sha256"]=bind_current_run(g,gate_pin,run_identity,bootstrap)
    need(ACTUAL_HOST_EGRESS_POLICY==g["egress_policy_sha256"],"HOST_EGRESS_UNBOUND")
    need(ACTUAL_ROOT_PORT_SEAL is not None and ACTUAL_ROOT_PORT_SEAL==g["root_port_source_sha256"],"ROOT_PORT_UNBOUND")
    # One exact CP312 image, empty fixed quotas, protected source and tool/CA
    # facts. No Node image, native leaf, or filesystem/package execution.
    prepared=root_port.prepare_exact(g,source_bundle,clock)
    prepared=validate_prepared(prepared,g,clock)
    g["preflight_binding_sha256"]=prepared["preflight_binding_sha256"];g["watchdog_group"]=clock.group
    archive,result_key=prepared["archive_key"],prepared["result_key"];route=prepared["route"];base=prepared["base"]
    # Host-only acquisition gate; no internally granted termination consent.
    end=min(clock.mono_end-60*10**9,clock.guard(clock.mono_end)+422*10**9)
    raw=role_gate(g,"ACQUIRE",archive,result_key,end,ca_sha=prepared["ca_sha256"])
    staged=root_port.stage_exact("ACQUIRE",source_bundle,raw,sha(raw),g,clock)
    path=staged_path(staged,"ACQUIRE",base,g,sha(raw));check=stage_launch_guard(root_port,staged,g,clock,end)
    q,host_terminal=host_fetch(path,g["source_manifest_sha256"],sha(raw),gate_pin,g["run_sha256"],g["claim_sha256"],end,clock,prepared["tool_receipt_sha256"],g["egress_policy_sha256"],g["egress_adoption_sha256"],check)
    current=root_port.host_acquire_exact(receipt_pin(q),host_terminal,g,clock)
    need(type(current)is dict and set(current)=={"transport","file_keys","prior","readback_sha256","archive_rows_sha256"} and all(h(current[k]) for k in ("readback_sha256","archive_rows_sha256")),"HOST_READBACK")
    tr=current["transport"];keys=current["file_keys"];prior=current["prior"]
    need(type(tr)is dict and tr["authority"] is False and tr["fixture_only"] is False and type(keys)is tuple and len(keys)==223 and type(prior)is dict and set(prior)=={"acquire.intent","acquire.transport"},"HOST_READBACK")
    terms=[]
    for number in (1,2):
        role=f"OBSERVER_{number}"
        end=min(clock.mono_end-60*10**9,clock.guard(clock.mono_end)+450*10**9)
        raw=role_gate(g,role,archive,result_key,end,transport=tr,keys=keys,prior=prior)
        staged=root_port.stage_exact(role,source_bundle,raw,sha(raw),g,clock)
        path=staged_path(staged,role,base,g,sha(raw));check=stage_launch_guard(root_port,staged,g,clock,end)
        q,proof=observer(route,path,g["nonce"],role,gate_pin,sha(raw),g["source_manifest_sha256"],g["run_sha256"],g["claim_sha256"],end,clock,check,g["bootstrap_policy_sha256"])
        need((proof["scope_sha256"],proof["role_gate_sha256"],proof["source_manifest_sha256"],proof["run_sha256"],proof["claim_sha256"])==(gate_pin,sha(raw),g["source_manifest_sha256"],g["run_sha256"],g["claim_sha256"]),"OBSERVER_LAUNCH_BIND")
        read=root_port.host_observer_exact(number,receipt_pin(q),prior,current,proof,g,clock)
        need(type(read)is dict and set(read)=={"prior","batch_sha256","root_readback_sha256"} and all(h(read[k]) for k in ("batch_sha256","root_readback_sha256")),"HOST_OBSERVER_READBACK")
        expect={**prior,f"observer-{number}.json":receipt_pin(q)}
        need(read["prior"]==expect,"PRIOR_DRIFT");prior=expect
        term=observer_terminal(number,proof,g["source_manifest_sha256"],tr["transport_sha256"],tr["custody_sha256"],read["batch_sha256"],read["root_readback_sha256"])
        if terms:need(terms[0]["finished_ns"]<=term["started_ns"] and terms[0]["owned_invocation_sha256"]!=term["owned_invocation_sha256"],"ROLE_ORDER")
        terms.append(term)
    # Final compare executes in trusted host private readback, only sanitized
    # bounded projection returned. No raw private receipt to public channel.
    final=root_port.host_final_exact(prior,tuple(terms),current,g,clock)
    need(type(final)is bytes and 0<len(final)<=w.PUBLIC_CAP,"FINAL_CAP")
    projection=validate_final_public(final)
    need(projection["terminal_hashes"]==[t["terminal_sha256"] for t in terms] and projection["batch_sha256"]==terms[0]["batch_sha256"]==terms[1]["batch_sha256"] and projection["transport_sha256"]==tr["transport_sha256"],"FINAL_BIND")
    clock.guard(clock.mono_end);return final

def actual_dispatch(*args,**kwargs):raise Hold("ACTUAL_OWNER_HOST_EGRESS_STORAGE_LOADER_WATCHDOG_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
