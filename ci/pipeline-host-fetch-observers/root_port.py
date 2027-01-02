"""Fixed actual root-port candidate. All live seals none."""
import os,subprocess,selectors,select,time,hashlib,base64,pathlib,re,math
import source_loader as sl
import outer_controller as outer
import podman_route_npm as pod
import archive_fetcher as fetch
import package_admission as pkg
import watchdog_anchor as wa
ACTUAL_ROOT_PORT_POLICY="64bd9767c633359ea17259a528077022341d61ede6e63c35e73ca9dffe8dae91"
class Hold(ValueError):pass
def root_hold_wire(raw,action,context_sha):
    if type(raw)is not bytes or not 0<len(raw)<=1024 or not raw.endswith(b"\n") or raw.count(b"\n")!=1:return None
    try:q=sl.strict(raw[:-1],1024)
    except ValueError:return None
    if set(q)!={"status","phase","action","module_ordinal","context_sha256","check","authority"} or q["status"]!="ROOT_HELPER_HOLD_NO_RETRY" or q["authority"] is not False or q["action"] not in (None,action) or type(q["phase"]) is not str or q["phase"] not in outer.ROOT_PHASES or type(q["check"]) is not str or q["check"] not in outer.DIAG_CODES|{"TIMEOUT_EXCEPTION","OS_EXCEPTION","KEY_EXCEPTION","TYPE_EXCEPTION","IMPORT_EXCEPTION","ASSERTION_EXCEPTION","UNCLASSIFIED_HOLD"}:return None
    if q["phase"] in ("ENTRY","INPUT","CONTEXT"):
        if q["context_sha256"] is not None:return None
    elif q["context_sha256"]!=context_sha or q["action"]!=action:return None
    if q["module_ordinal"] is not None and (q["phase"]!="MODULES" or type(q["module_ordinal"]) is not int or not 0<=q["module_ordinal"]<32):return None
    return q

def need(ok,code):
    if not ok:raise Hold(code)
def b64(x):return base64.b64encode(x).decode("ascii")
def exact_digest(x):return hashlib.sha256(x).hexdigest()

def neutral_host_context(clock,base,phase_end):
    """One fixed local no-network context probe before any archive GET."""
    body='import os,sys,re; assert sys.version_info[:3]==(3,12,3) and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode; assert os.getuid()==os.geteuid()==os.getgid()==os.getegid()==65532 and os.getgroups()==[]; assert dict(os.environ)=={"HOME":"/nonexistent","TMPDIR":"/nonexistent","PATH":"/usr/bin:/bin","LANG":"C.UTF-8"}; q=dict(x.split(b":",1) for x in open("/proc/self/status","rb").read(16385).splitlines() if b":" in x); assert q[b"NoNewPrivs"].strip()==b"1" and all(int(q[k].strip(),16)==0 for k in (b"CapEff",b"CapBnd",b"CapPrm",b"CapAmb",b"CapInh")); print("SET_PRIV_NEUTRAL_CONTEXT_PASS")'
    need(type(clock.group)is int and clock.group>0,"WATCHDOG_GROUP");body=body.replace("; print(\x22SET_PRIV_NEUTRAL_CONTEXT_PASS\x22)","; assert os.getpgrp()=="+str(clock.group)+"; print(\x22SET_PRIV_NEUTRAL_CONTEXT_PASS\x22)")
    argv=["/usr/bin/sudo","-n","/usr/bin/env","-i","HOME=/nonexistent","TMPDIR=/nonexistent","PATH=/usr/bin:/bin","LANG=C.UTF-8","/usr/bin/setpriv","--reuid=65532","--regid=65532","--clear-groups","--no-new-privs","--bounding-set=-all","--inh-caps=-all","--ambient-caps=-all","/usr/bin/python3.12","-I","-B","-S","-c",body]
    end=min(phase_end,clock.guard(phase_end)+30*10**9)
    raw,terminal=outer.bounded_cli(argv,end,1024,clock,base)
    need(raw==b"SET_PRIV_NEUTRAL_CONTEXT_PASS\n" and terminal["stderr_bytes"]==0,"SET_PRIV_NEUTRAL")
    return outer.w.d({"raw_sha256":outer.sha(raw),"terminal":terminal})

def route_guard_adapter(clock,deadline_seconds,reserve_seconds):
    # Convert the existing Route seconds interface conservatively: one float
    # ULP earlier to account for the caller's ns->seconds rounding, integer
    # floor for deadline and integer ceiling for reserve. No deadline reset.
    need(type(deadline_seconds) in (int,float) and math.isfinite(deadline_seconds) and deadline_seconds>0 and type(reserve_seconds)is int and reserve_seconds in (5,50,90),"ROUTE_ADMISSION_ARGUMENTS")
    if type(deadline_seconds)is float:
        a,b=math.nextafter(deadline_seconds,-math.inf).as_integer_ratio();end=a*10**9//b
    else:end=deadline_seconds*10**9
    need(0<end<=clock.mono_end,"ROUTE_ADMISSION_DEADLINE")
    return clock.guard(end,reserve_seconds*10**9)
def bind_route_admission(route,clock):
    need(type(route)is pod.Route and not hasattr(route,"admission_guard"),"ROUTE_ADMISSION_BIND")
    route.admission_guard=lambda deadline,reserve:route_guard_adapter(clock,deadline,reserve)
    return route
class RootPort:
    """Closed fixed action interface; helper source and manifests captured by
    authenticated bootstrap, never generic privileged command input."""
    def __init__(self,bundle,gate,clock,base,watchdog):
        need(ACTUAL_ROOT_PORT_POLICY is not None and ACTUAL_ROOT_PORT_POLICY==gate["bootstrap_policy_sha256"],"ROOT_PORT_UNBOUND")
        self.b=bundle;self.g=gate;self.clock=clock;self.base=base;self.watchdog=watchdog
        self.source_manifest=bundle["SOURCE_MANIFEST.json"];self.loader=bundle["source_loader.py"]
        self.root_manifest=bundle["ROOT_HELPER_MANIFEST.json"];self.root_helper=bundle["root_helper.py"];need(exact_digest(self.root_helper)==gate["receipt_validator_source_sha256"],"VALIDATOR_SOURCE")
        m=sl.strict(self.root_manifest,32768);self.root_files={k:b64(bundle[k]) for k in m["files"]}
        self.role_files={k:b64(bundle[k]) for k in sl.FILES}
        self.scope_raw=bundle["SCOPE.json"];self.fetch_raw=bundle["FIXED_FETCH_SCOPE.json"];self.scope=pkg.strict_json(self.fetch_raw,65536)
        self.staged={};self.quota=None;self.action_end=self.clock.mono_end
    def fixed_call(self,action,payload):
        need(action in ("CREATE_QUOTA","VALIDATE_QUOTA","OBSERVE_TOOL_CA_WATCHDOG","VALIDATE_TOOL_CA_WATCHDOG","STAGE","RECHECK_STAGE","READ_ACQUIRE","READ_OBSERVER","FINAL_COMPARE","MATERIAL_STAGE","MATERIAL_RECHECK_STAGE","MATERIAL_READ_WRITER","RESOLUTION_STAGE","RESOLUTION_RECHECK","RESOLUTION_PROJECT"),"ROOT_ACTION")
        outer.DIAG.update(root_action=action,root_state="PRECHECK",root_phase=None,root_check=None,root_module_ordinal=None)
        context={"policy_sha256":self.g["root_port_source_sha256"],"scope_sha256":self.g["scope_sha256"],"run_sha256":self.g["run_sha256"],"claim_sha256":self.g["claim_sha256"],"nonce":self.g["nonce"],"owner_receipt_sha256":self.g["owner_receipt_sha256"],"watchdog_group":self.clock.group,"mono_end_ns":self.action_end,"wall_end_ns":self.clock.wall_end}
        body=sl.canonical({"schema":"FIXED_ROOT_HELPER_CALL_R001","manifest":b64(self.root_manifest),"files":self.root_files,"action":action,"payload":payload,"context":context})
        need(len(body)<=2*1024*1024,"ROOT_INPUT_CAP")
        self.clock.guard(self.action_end,2*10**9)
        # Fixed captured code, no arbitrary root argv or source path. Existing
        # verified sudo policy and exact interpreter are prerequisites.
        argv=["/usr/bin/sudo","-n","/usr/bin/env","-i","PATH=/usr/bin:/bin","LANG=C","HOME=/nonexistent",
              "/usr/bin/python3.12","-I","-B","-S","-c",self.root_helper.decode("ascii")]
        outer.DIAG["root_state"]="INTENT_RECORDED_EFFECT_UNKNOWN"
        p=subprocess.Popen(argv,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True,cwd="/",env={"PATH":"/usr/bin:/bin","LANG":"C","HOME":"/nonexistent"},start_new_session=False)
        pidfd=None;out=[bytearray(),bytearray()];offset=0;eof=[False,False]
        try:
            wa.require_group(os.getpgid(p.pid),self.clock.group);pidfd=os.pidfd_open(p.pid,0)
            with selectors.DefaultSelector() as sel:
                os.set_blocking(p.stdin.fileno(),False);sel.register(p.stdin,selectors.EVENT_WRITE,2)
                for i,f in enumerate((p.stdout,p.stderr)):os.set_blocking(f.fileno(),False);sel.register(f,selectors.EVENT_READ,i)
                while sel.get_map():
                    now=self.clock.guard(self.action_end)
                    for key,_ in sel.select(min(0.1,(self.action_end-now)/10**9)):
                        i=key.data
                        if i==2:
                            try:n=os.write(key.fileobj.fileno(),body[offset:offset+65536])
                            except BlockingIOError:continue
                            need(type(n)is int and n>0,"ROOT_INPUT");offset+=n
                            if offset==len(body):sel.unregister(key.fileobj);key.fileobj.close()
                        else:
                            try:b=os.read(key.fileobj.fileno(),min(4096,512*1024+1-len(out[i])))
                            except BlockingIOError:continue
                            if b:out[i].extend(b);need(len(out[i])<=512*1024,"ROOT_OUTPUT_CAP")
                            else:eof[i]=True;sel.unregister(key.fileobj)
                now=self.clock.guard(self.action_end);rc=p.wait(timeout=(self.action_end-now)/10**9)
            poll=select.poll();poll.register(pidfd,select.POLLIN);ev=poll.poll(0)
            closed=offset==len(body) and all(eof) and not out[1] and len(ev)==1 and ev[0][0]==pidfd and ev[0][1]&select.POLLIN
            if rc==2 and closed:
                q=root_hold_wire(bytes(out[0]),action,exact_digest(sl.canonical(context)))
                if q is not None:outer.DIAG.update(root_state="TYPED_HOLD_DIRECT_CHILD_CLOSED",root_phase=q["phase"],root_check=q["check"],root_module_ordinal=q["module_ordinal"])
            need(rc==0 and closed,"ROOT_EXIT")
            raw=bytes(out[0]);need(raw.endswith(b"\n") and raw.count(b"\n")==1,"ROOT_WIRE")
            q=sl.strict(raw[:-1],512*1024)
            need(set(q)=={"schema","action","scope_sha256","run_sha256","claim_sha256","nonce","started_ns","finished_ns","pid","result","authority"} and q["schema"]=="FIXED_ROOT_HELPER_RESULT_R001" and q["action"]==action and q["authority"] is False and all(q[k]==context[k] for k in ("scope_sha256","run_sha256","claim_sha256","nonce")),"ROOT_BIND")
            need(type(q["pid"])is int and q["pid"]>0 and type(q["started_ns"])is int and type(q["finished_ns"])is int and self.clock.t0<=q["started_ns"]<q["finished_ns"]<=self.clock.guard(self.action_end),"ROOT_TIMING")
            meta={"invocation_sha256":outer.sha(sl.canonical({"pid":q["pid"],"start":q["started_ns"],"action":action,"run_sha256":q["run_sha256"]})),"terminal_sha256":outer.sha(raw),"started_ns":q["started_ns"],"finished_ns":q["finished_ns"]}
            outer.DIAG["root_state"]="RETURNED_VERIFIED"
            return q["result"],meta
        finally:
            for f in (p.stdin,p.stdout,p.stderr):
                if not f.closed:f.close()
            if pidfd is not None:os.close(pidfd)
            # External bounded watchdog owns unknown closure, no internal retry.
    def policy(self,name,pin):
        raw=self.b[name];need(exact_digest(raw)==pin,"POLICY_PIN");return sl.strict(raw,32768)
    def observation_raw(self,kind,facts,m1):
        g=self.g;policy=g[outer.FRESH_POLICIES[kind]]
        common={k:g[k] for k in ("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")}
        return sl.canonical({"schema":"CURRENT_PREFLIGHT_OBSERVATION_R003","kind":kind,"policy_sha256":policy,"observation_invocation_sha256":m1["invocation_sha256"],"started_ns":m1["started_ns"],"finished_ns":m1["finished_ns"],"facts":facts,"authority":False,**common})
    def validated_pair(self,kind,raw,m2,validated_sha):
        g=self.g;policy=g[outer.FRESH_POLICIES[kind]]
        need(validated_sha==outer.sha(raw),"VALIDATOR_DIGEST")
        common={k:g[k] for k in ("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")}
        v={"schema":"CURRENT_PREFLIGHT_VALIDATION_R003","kind":kind,"policy_sha256":policy,"observed_sha256":validated_sha,"validator_source_sha256":g["receipt_validator_source_sha256"],"validator_invocation_sha256":m2["invocation_sha256"],"terminal_sha256":m2["terminal_sha256"],"started_ns":m2["started_ns"],"finished_ns":m2["finished_ns"],"verdict":"CURRENT_VALIDATED_SHAPE","authority":False,**common}
        return {"observed":raw,"validation":sl.canonical(v)}
    def prepare_exact(self,g,source_bundle,clock):
        need(g==self.g and source_bundle is self.b and clock is self.clock,"ROOT_CONTEXT")
        # Initial stock tool verification/pull uses exact existing route.
        pre0=self.clock.guard(self.clock.mono_end);pre_end=min(self.clock.mono_end,pre0+90*10**9)
        outer.mark("ENGINE_PREFLIGHT");state={}
        try:route=pod.Route(self.base,pre_end/10**9,state,self.b["seccomp-upstream-v0.57.4.json"])
        finally:outer.engine_snapshot(state)
        bind_route_admission(route,clock)
        self.clock.guard(pre_end);self.action_end=pre_end
        outer.mark("POLICY_PINS")
        tool_policy=self.policy("TOOL_POLICY.json",g["tool_policy_sha256"])
        ca_policy=self.policy("CA_POLICY.json",g["ca_policy_sha256"]);need(ca_policy=={"schema":"FIXED_MANAGED_CA_POLICY_R001","path":"/etc/ssl/certs/ca-certificates.crt","expected_sha256":g["ca_expected_sha256"],"hostname_verification":True,"keylog":False},"CA_POLICY")
        quota_policy=self.policy("QUOTA_CONTRACT.json",g["quota_contract_sha256"]);need(quota_policy=={"schema":"FIXED_NOEXEC_ARCHIVE_RESULT_QUOTA_R001","archive":[335544320,4096],"result":[671088640,262144],"uid":65532,"mode":448,"min_memory_bytes":3472*1024*1024,"noexec":True},"QUOTA_POLICY")
        watchdog_policy=self.policy("WATCHDOG_POLICY.json",g["watchdog_policy_sha256"]);need(watchdog_policy=={"schema":"FIXED_OUTER_WATCHDOG_R001","outer_seconds":1980,"owner_max_seconds":2700,"reserve_seconds":2010,"timeout_argv":["/usr/bin/timeout","--signal=TERM","--kill-after=10s","1980s"],"no_retry":True,"anchor":"TIMEOUT_PARENT_START_TICKS_CONSERVATIVE_MONOTONIC","direct_group":"REQUIRED","managed_descendants":"HISTORICAL_UNKNOWN","runner_timeout":"CONFIGURED","privileged_or_other_uid_absolute_termination":False,"failure_termination":"UNKNOWN","provider_disposal":"UNVERIFIED"},"WATCHDOG_POLICY")
        egress=self.policy("EGRESS_POLICY.json",g["egress_policy_sha256"]);need(egress=={"schema":"TRUSTED_HOST_FETCH_ONLY_R001","host_kernel_egress":"UNRESTRICTED","app_fixed_registry":"registry.npmjs.org","count":223,"credentials":False,"redirects":False,"retry":False},"EGRESS_POLICY")
        payload={"tool_policy":tool_policy,"ca_sha256":g["ca_expected_sha256"],"watchdog":self.watchdog}
        outer.mark("TOOL_CA_WATCHDOG_OBSERVE")
        one,m1=self.fixed_call("OBSERVE_TOOL_CA_WATCHDOG",payload)
        tool={"runner":g["runner"],"python_version":"3.12.3","toolchain_sha256":outer.w.d(one["toolchain"]),"installed_verified":True,"setpriv_verified":True}
        raw={k:self.observation_raw(k,v,m1) for k,v in (("TOOL",tool),("CA",one["ca"]),("WATCHDOG",one["watchdog"]))}
        outer.mark("TOOL_CA_WATCHDOG_VALIDATE")
        two,m2=self.fixed_call("VALIDATE_TOOL_CA_WATCHDOG",{**payload,"observed":{k:b64(v) for k,v in raw.items()},"policy_sha":{k:g[outer.FRESH_POLICIES[k]] for k in raw}})
        need(one==two["current"],"CURRENT_TOOL_CA_WATCHDOG_DRIFT")
        # Exact actual stock route toolchain known entries must match independent
        # fresh tool observations; no source/receipt prediction.
        outer.mark("TOOL_ROUTE_MATCH")
        for k in ("podman","crun","conmon","catatonit","sudo"):need(route.facts[k]==one["toolchain"][k],"ROUTE_TOOL_DRIFT")
        mount=one["toolchain"]["mount"];mp={k:mount[k] for k in ("bytes","sha256")}
        outer.mark("QUOTA_CREATE")
        q1,qm1=self.fixed_call("CREATE_QUOTA",{"mount_pin":mp,"expected":None})
        parent=q1["parent"];quota={"archive":q1["roots"]["archive"],"result":q1["roots"]["tree"],"parent_identity":[parent["device"],parent["inode"],parent["uid"],parent["gid"],parent["mode"]],"empty":True,"mount_policy":"RW_PRIVATE_NOSUID_NODEV_NOEXEC"}
        qr=self.observation_raw("QUOTA",quota,qm1)
        outer.mark("QUOTA_VALIDATE")
        vq,qm2=self.fixed_call("VALIDATE_QUOTA",{"mount_pin":mp,"expected":q1,"observed":b64(qr),"policy_sha256":g["quota_contract_sha256"]});q2=vq["quota"]
        need(q1["roots"]==q2["roots"] and q1["parent"]==q2["parent"] and q1["namespace"]==q2["namespace"] and q1["files"]==q2["files"]=={"archive":{},"tree":{}},"QUOTA_DRIFT")
        self.quota=q1
        ar=q1["roots"]["archive"];rr=q1["roots"]["tree"];parent=q1["parent"]
        self.ak=(ar["device"],ar["inode"]);self.rk=(rr["device"],rr["inode"])
        outer.mark("SET_PRIV_NEUTRAL")
        neutral=neutral_host_context(self.clock,self.base,self.action_end);self.clock.guard(self.action_end);self.action_end=self.clock.mono_end
        pairs={k:self.validated_pair(k,v,m2,two["validated_sha256"][k]) for k,v in raw.items()}
        pairs["QUOTA"]=self.validated_pair("QUOTA",qr,qm2,vq["validated_sha256"])
        prepared={"route":route,"base":self.base,"archive_key":self.ak,"result_key":self.rk,"image_exact":False,"current_source_exact":True,"host_app_only_adopted":True,
                  "clock_deadline_ns":clock.mono_end,"clock_wall_end_ns":clock.wall_end,"neutral_host_receipt_sha256":neutral,"fresh_receipts":pairs,**{k:g[k] for k in outer.PREPARED_BINDINGS}}
        # Independently validated current preflight BEFORE any external payload
        # GET; public exact source fetch was the bootstrap exception only.
        outer.mark("PREFLIGHT_VALIDATE")
        outer.validate_prepared(prepared,g,clock,image_required=False)
        pull_end=min(self.clock.mono_end,self.clock.guard(self.clock.mono_end)+420*10**9)
        outer.mark("IMAGE_PULL");self.clock.guard(pull_end);outer.intent("image");pull_diag={}
        try:route.pull(pull_end/10**9,pull_diag)
        finally:outer.image_route_snapshot(pull_diag)
        outer.mark("IMAGE_VERIFY");outer.DIAG["image_verify"]="ATTEMPTED"
        route.verify_image(pull_end/10**9);self.clock.guard(pull_end)
        outer.DIAG["image_verify"]="EXACT_PIN_MATCH";outer.returned("image")
        prepared["image_exact"]=True
        return prepared
    def stage_payload(self,role,raw,gate_pin,receipt):
        return {"parent":self.base,"role":role,"source_files":self.role_files,"manifest":b64(self.source_manifest),"manifest_pin":self.g["source_manifest_sha256"],"gate":b64(raw),"gate_pin":gate_pin,"scope_pin":self.g["scope_sha256"],"loader":b64(self.loader),"loader_pin":self.g["loader_sha256"],"receipt":receipt}
    def stage_exact(self,role,source_bundle,raw,gate_pin,g,clock):
        need(role not in self.staged,"STAGE_ONCE");payload=self.stage_payload(role,raw,gate_pin,None)
        phase=sl.strict(raw,512*1024)["phase_end_ns"];old=self.action_end;self.action_end=min(old,phase)
        try:q,_=self.fixed_call("STAGE",payload)
        finally:self.action_end=old
        self.staged[role]=(raw,gate_pin,q);return q
    def recheck_stage_exact(self,receipt,g,clock,end_ns):
        role=receipt["role"];raw,pin,expected=self.staged[role];need(receipt==expected,"STAGE_PIN")
        old=self.action_end;self.action_end=min(old,end_ns)
        try:q,_=self.fixed_call("RECHECK_STAGE",self.stage_payload(role,raw,pin,receipt))
        finally:self.action_end=old
        return q
    def host_acquire_exact(self,pin,terminal,g,clock):
        need(terminal["direct_reaped"] is True and terminal["direct_pidfd_exited"] is True and terminal["historical_descendants"]=="UNKNOWN" and terminal["scope_sha256"]==g["scope_sha256"] and terminal["run_sha256"]==g["run_sha256"] and terminal["claim_sha256"]==g["claim_sha256"],"HOST_TERMINAL")
        data,_=self.fixed_call("READ_ACQUIRE",{"archive_key":self.ak,"result_key":self.rk,"scope":self.scope,"scope_raw":b64(self.scope_raw),"role_pin":pin,"run_sha":g["run_sha256"],"claim_sha":g["claim_sha256"],"owned_host_closed":True})
        tr=data["transport"];tr["rows"]=tuple(tuple(r) for r in tr["rows"]);ids=tuple(tuple(x) for x in data["file_keys"])
        self.readback=data["readback"];self.current={"transport":tr,"file_keys":ids,"prior":data["prior"],"readback_sha256":outer.w.d(data["readback"]),"archive_rows_sha256":outer.w.d(data["readback"]["rows"])}
        return self.current
    def host_observer_exact(self,role,pin,prior,current,proof,g,clock):
        need(current==self.current and proof["network_none"] is True and proof["readonly_source"] is True and proof["historical_descendants"]=="UNKNOWN","OBSERVER_TERMINAL")
        data,_=self.fixed_call("READ_OBSERVER",{"archive_key":self.ak,"result_key":self.rk,"role":role,"role_pin":pin,"prior":prior,"targets":self.scope["targets"],"expected_archive_rows":self.readback["rows"]})
        return data
    def host_final_exact(self,prior,terms,current,g,clock):
        tr=current["transport"]
        data,_=self.fixed_call("FINAL_COMPARE",{"archive_key":self.ak,"result_key":self.rk,"pins":prior,"term1":terms[0],"term2":terms[1],"source_sha":g["source_manifest_sha256"],"transport_sha":tr["transport_sha256"],"custody_sha":tr["custody_sha256"],"scope_raw":b64(self.scope_raw),"fetch_raw":b64(self.fetch_raw)})
        raw=base64.b64decode(data["public_b64"],validate=True);outer.validate_final_public(raw);return raw
    def material_stage_exact(self,role,raw,pin,g,clock):
        import stock_material_loader as ml
        need(role not in self.staged and role in ml.ROLES,"MATERIAL_STAGE_ONCE")
        mf=self.b["MATERIAL_SOURCE_MANIFEST.json"];ld=self.b["stock_material_loader.py"]
        need(exact_digest(mf)==g["material_source_manifest_sha256"] and exact_digest(ld)==g["material_loader_sha256"],"MATERIAL_SOURCE_PIN")
        payload={"parent":self.base,"role":role,"source_files":{k:b64(self.b[k]) for k in ml.FILES},"manifest":b64(mf),"manifest_pin":g["material_source_manifest_sha256"],"gate":b64(raw),"gate_pin":pin,"scope_pin":g["scope_sha256"],"loader":b64(ld),"loader_pin":g["material_loader_sha256"],"receipt":None}
        phase=ml.strict(raw,ml.CAP)["phase_end_ns"];old=self.action_end;self.action_end=min(old,phase)
        try:q,_=self.fixed_call("MATERIAL_STAGE",payload)
        finally:self.action_end=old
        self.staged[role]=(raw,pin,q);return q,payload
    def material_recheck_exact(self,payload,receipt,end):
        role=payload["role"];need(self.staged[role][2]==receipt,"MATERIAL_STAGE_PIN")
        old=self.action_end;self.action_end=min(old,end)
        try:q,_=self.fixed_call("MATERIAL_RECHECK_STAGE",{**payload,"receipt":receipt})
        finally:self.action_end=old
        need(q==receipt,"MATERIAL_STAGE_DRIFT");return q
    def material_read_writer(self,pin,gate,child,end):
        old=self.action_end;self.action_end=min(old,end)
        try:q,_=self.fixed_call("MATERIAL_READ_WRITER",{"archive_key":self.ak,"result_key":self.rk,"pin":pin,"role_gate":gate,"child":child})
        finally:self.action_end=old
        return q
    @staticmethod
    def b64_exact(raw):return b64(raw)
    def resolution_exact(self,action,payload,end):
        need(action in ("RESOLUTION_STAGE","RESOLUTION_RECHECK","RESOLUTION_PROJECT") and payload["base"]==self.base and tuple(payload["archive_key"])==self.ak and tuple(payload["result_key"])==self.rk and "WRITER" in self.staged and "READER_2" in self.staged,"RESOLUTION_ROOT_ACTION")
        identity=self.staged["WRITER"][2]["parent_identity"]
        need(all(self.staged[k][2]["parent_identity"]==identity for k in ("WRITER","READER_1","READER_2")),"RESOLUTION_PARENT_DRIFT")
        payload={**payload,"expected_parent":identity}
        old=self.action_end;self.action_end=min(old,end)
        try:q,m=self.fixed_call(action,payload)
        finally:self.action_end=old
        self.last_resolution_meta=m;return q


def actual_dispatch(*a,**k):raise Hold("ROOT_PORT_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
