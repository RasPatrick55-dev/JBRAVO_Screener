"""Bounded fixed privileged helper. Actual source seals deliberately unset."""
import os,sys,stat,hashlib,json,base64,re,types,time,subprocess,ssl,select
ACTUAL_HELPER_POLICY="6128fb7d5e5b9b611c0e9c00e8fd5af26517b6d544ed66ba6bd9da7ac62b8703"
ROOT_HELPER_MANIFEST_SHA="fc70569c6dfb69ba93adc4d50eceee27296eeceaf260aa4a6b6cf8ce382dffb7"
MODULES=("watchdog_anchor","materialization","native_elf","package_admission","admission_glue","archive_inspection","batch_inspection","archive_fetcher","held_archive_reader","inspection_workflow","owned_fetch_port","private_result_lane","role_adapters","source_loader","stage_bundle","host_readback","quota_host")
ACTIONS=("CREATE_QUOTA","VALIDATE_QUOTA","OBSERVE_TOOL_CA_WATCHDOG","VALIDATE_TOOL_CA_WATCHDOG","STAGE","RECHECK_STAGE","READ_ACQUIRE","READ_OBSERVER","FINAL_COMPARE")
CAP=2*1024*1024
OUT=512*1024
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)
def sha(x):return hashlib.sha256(x).hexdigest()
def h(x):return type(x)is str and re.fullmatch("[a-f0-9]{64}",x) is not None
def canon(x):return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=True,allow_nan=False).encode("ascii")
def strict(raw,cap=CAP):
    need(type(raw)is bytes and 0<len(raw)<=cap,"JSON_CAP")
    def pairs(seq):
        d={}
        for k,v in seq:need(k not in d,"JSON_DUP");d[k]=v
        return d
    def bad(_):raise Hold("JSON_NUMBER")
    try:x=json.loads(raw.decode("ascii"),object_pairs_hook=pairs,parse_constant=bad)
    except Hold:raise
    except (ValueError,UnicodeError,RecursionError):raise Hold("JSON") from None
    need(type(x)is dict and canon(x)==raw,"JSON_CANONICAL");return x
def decode(x,cap):
    need(type(x)is str and len(x)<=((cap+2)//3)*4,"B64_CAP")
    try:b=base64.b64decode(x,validate=True)
    except ValueError:raise Hold("B64") from None
    need(len(b)<=cap and base64.b64encode(b).decode()==x,"B64");return b
def load_modules(manifest,files,pin):
    need(h(pin) and sha(manifest)==pin,"HELPER_MANIFEST");m=strict(manifest,32768)
    need(set(m)=={"schema","files"} and m["schema"]=="ROOT_HELPER_SOURCE_R001" and type(m["files"])is dict and set(m["files"])=={x+".py" for x in MODULES} and type(files)is dict and set(files)==set(m["files"]),"HELPER_MANIFEST")
    captured={}
    for k,v in m["files"].items():
        need(type(v)is list and len(v)==2 and type(v[0])is int and 0<v[0]<=65536 and h(v[1]),"HELPER_SOURCE")
        b=decode(files[k],v[0]);need(len(b)==v[0] and sha(b)==v[1],"HELPER_PIN");captured[k]=b
    return captured
def activate(captured):
    need(ACTUAL_HELPER_POLICY is not None and ROOT_HELPER_MANIFEST_SHA is not None,"HELPER_UNBOUND")
    for name in MODULES:
        need(name not in sys.modules,"MODULE_PRELOADED")
        m=types.ModuleType(name);m.__file__="<verified-root-helper>/"+name+".py";m.__package__=""
        sys.modules[name]=m;exec(compile(captured[name+".py"],m.__file__,"exec"),m.__dict__)
def source_pin(path,guard,cap=64*1024*1024):
    # Fixed tool path only, root-owned current regular byte readback. No shell.
    need(os.path.realpath(path)==path,"TOOL_PATH");guard()
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        s=os.fstat(fd);need(stat.S_ISREG(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022 and 0<s.st_size<=cap,"TOOL_FILE")
        key=lambda x:(x.st_dev,x.st_ino,x.st_mode,x.st_uid,x.st_gid,x.st_size,x.st_mtime_ns,x.st_ctime_ns)
        need(key(s)==key(os.stat(path,follow_symlinks=False)),"TOOL_ID")
        hash=hashlib.sha256();n=0
        while n<s.st_size:
            guard();b=os.read(fd,min(65536,s.st_size-n));need(bool(b),"TOOL_SHORT");hash.update(b);n+=len(b)
        need(os.read(fd,1)==b"" and key(s)==key(os.fstat(fd))==key(os.stat(path,follow_symlinks=False)),"TOOL_DRIFT");guard()
        return {"bytes":n,"sha256":hash.hexdigest()}
    finally:os.close(fd)
def fixed_cmd(args,guard,end):
    guard();remain=(end-time.monotonic_ns())/10**9;need(remain>0,"TOOL_TIME")
    p=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,cwd="/",env={"PATH":"/usr/bin:/bin","LANG":"C","HOME":"/nonexistent"},timeout=remain,check=False)
    need(p.returncode==0 and len(p.stdout)<=8192 and len(p.stderr)<=8192 and not p.stderr,"TOOL_COMMAND");guard();return p.stdout
def tool_facts(policy,guard,end):
    names={"podman":("/usr/bin/podman","podman"),"crun":("/usr/bin/crun","crun"),"conmon":("/usr/bin/conmon","conmon"),"catatonit":("/usr/bin/catatonit","catatonit"),"sudo":("/usr/bin/sudo","sudo"),"mount":("/usr/bin/mount","mount"),"python":("/usr/bin/python3.12","python3.12-minimal"),"setpriv":("/usr/bin/setpriv","util-linux"),"timeout":("/usr/bin/timeout","coreutils")}
    need(type(policy)is dict and set(policy)=={"schema","known","managed_dynamic"} and policy["schema"]=="FIXED_TOOL_POLICY_R001" and type(policy["known"])is dict and type(policy["managed_dynamic"])is list and set(policy["known"])|set(policy["managed_dynamic"])==set(names) and not set(policy["known"])&set(policy["managed_dynamic"]),"TOOL_POLICY")
    out={}
    for k,(path,deb) in names.items():
        rec=source_pin(path,guard)
        need(fixed_cmd(["/usr/bin/dpkg-query","-S",path],guard,end).decode().strip()==deb+": "+path,"TOOL_OWNER")
        ver=fixed_cmd(["/usr/bin/dpkg-query","-W","-f=${Version}",deb],guard,end).decode().strip();need(re.fullmatch("[A-Za-z0-9.+:~_-]{1,120}",ver),"TOOL_VERSION")
        # Existing sudo full verification from conventional Route is additional.
        # Installed dpkg consistency, not independently signed binary provenance.
        if k!="sudo":need(fixed_cmd(["/usr/bin/dpkg","-V",deb],guard,end)==b"","PACKAGE_VERIFY")
        else:need(k in policy["known"],"SUDO_POLICY")
        full={**rec,"version":ver}
        if k in policy["known"]:
            expected=policy["known"][k];need(type(expected)is dict and set(expected) in ({"bytes","sha256"},{"bytes","sha256","version"}) and all(full[x]==expected[x] for x in expected),"TOOL_KNOWN_PIN")
        out[k]=full
    return out
def ca_facts(expected,guard):
    sl=sys.modules["source_loader"];body=sl.ca_capture(expected,guard)
    ctx=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT);ctx.minimum_version=ssl.TLSVersion.TLSv1_2
    ctx.load_verify_locations(cadata=body.decode("ascii","strict"))
    need(ctx.verify_mode==ssl.CERT_REQUIRED and ctx.check_hostname and ctx.keylog_filename is None and ctx.cert_store_stats()["x509_ca"]>0,"CA_CONTEXT")
    return {"path":"/etc/ssl/certs/ca-certificates.crt","content_sha256":sha(body),"bytes":len(body),"root_owned":True,"nonwritable":True,"hostname_verification":True,"keylog_disabled":True}
def watchdog_facts(x,guard):
    need(type(x)is dict and set(x)=={"pid","bootstrap_pid","argv","clock_t0_ns","wall_t0_ns","mono_end_ns","wall_end_ns","anchor"} and all(type(x[k])is int and x[k]>0 for k in ("pid","bootstrap_pid","clock_t0_ns","wall_t0_ns","mono_end_ns","wall_end_ns")),"WATCHDOG")
    need(type(x["argv"])is list and len(x["argv"])>=7 and x["argv"][:4]==["/usr/bin/timeout","--signal=TERM","--kill-after=10s","1980s"] and all(type(v)is str and len(v)<=4096 for v in x["argv"]),"WATCHDOG_ARGV")
    def proc(pid,leaf,cap):
        with open(f"/proc/{pid}/{leaf}","rb") as f:b=f.read(cap+1)
        need(len(b)<=cap,"PROC_CAP");return b
    wa=sys.modules["watchdog_anchor"];need(x["anchor"]["pid"]==x["pid"] and wa.verify(x["anchor"])==x["mono_end_ns"],"WATCHDOG_ANCHOR")
    guard();pid=x["pid"];pfd=os.pidfd_open(pid,0)
    try:
        poll=select.poll();poll.register(pfd,select.POLLIN);need(not poll.poll(0),"WATCHDOG_EXIT")
        need(proc(pid,"cmdline",65536)==b"\0".join(v.encode("ascii") for v in x["argv"])+b"\0","WATCHDOG_ARGV")
        stat1=proc(pid,"stat",8192);stat2=proc(x["bootstrap_pid"],"stat",8192)
        t=stat2.rsplit(b") ",1)[1].split();need(len(t)>=20 and int(t[1])==pid,"WATCHDOG_PARENT")
        need(stat1.rsplit(b") ",1)[1].split()[19]==proc(pid,"stat",8192).rsplit(b") ",1)[1].split()[19] and not poll.poll(0),"WATCHDOG_DRIFT")
        inv=sha(canon({"pid":pid,"start":stat1.rsplit(b") ",1)[1].split()[19].decode(),"bootstrap_pid":x["bootstrap_pid"],"argv_sha256":sha(proc(pid,"cmdline",65536))}))
    finally:os.close(pfd)
    return {"clock_t0_ns":x["clock_t0_ns"],"wall_t0_ns":x["wall_t0_ns"],"mono_end_ns":x["mono_end_ns"],"wall_end_ns":x["wall_end_ns"],"outer_limit_ns":1980*10**9,"owned_invocation_sha256":inv,"direct_group_membership_verified":True,"runner_timeout_configured":True,"privileged_or_other_uid_absolute_termination":False,"managed_container_external_absolute":False,"coverage":"RUNNER_TIMEOUT_CONFIGURED_CROSS_UID_TERMINATION_UNKNOWN_MANAGED_SCOPE_UNKNOWN","group":x["anchor"]["group"],"anchor_sha256":sha(canon(x["anchor"])),"no_retry":True}

def validate_observed(encoded,kind,facts,context,policy_sha):
    raw=decode(encoded,32768);o=strict(raw,32768)
    common=("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")
    need(set(o)=={"schema","kind","policy_sha256","observation_invocation_sha256","started_ns","finished_ns","facts","authority"}|set(common) and o["schema"]=="CURRENT_PREFLIGHT_OBSERVATION_R003" and o["kind"]==kind and o["policy_sha256"]==policy_sha and all(o[k]==context[k] for k in common) and o["facts"]==facts and o["authority"] is False,"VALIDATOR_OBSERVATION")
    return sha(raw)

def quota_facts(q):
    parent=q["parent"]
    return {"archive":q["roots"]["archive"],"result":q["roots"]["tree"],"parent_identity":[parent["device"],parent["inode"],parent["uid"],parent["gid"],parent["mode"]],"empty":True,"mount_policy":"RW_PRIVATE_NOSUID_NODEV_NOEXEC"}
def fixed_action(action,payload,context,guard):
    need(action in ACTIONS and type(payload)is dict,"ACTION")
    nonce=context["nonce"];end=context["mono_end_ns"];wall=context["wall_end_ns"]
    qh=sys.modules["quota_host"];hr=sys.modules["host_readback"];st=sys.modules["stage_bundle"];rr=sys.modules["private_result_lane"]
    if action in ("CREATE_QUOTA","VALIDATE_QUOTA"):
        need(set(payload)==({"mount_pin","expected"} if action=="CREATE_QUOTA" else {"mount_pin","expected","observed","policy_sha256"}),"QUOTA_INPUT")
        if action=="CREATE_QUOTA":need(qh.available_memory(qh.small("/proc/meminfo",8192))>=3472*1024*1024,"MEMORY_HEADROOM")
        q=qh.observed(nonce,"CREATE" if action=="CREATE_QUOTA" else "HOST_BEFORE_WRITE",payload["expected"],wall,end,payload["mount_pin"])
        if action=="CREATE_QUOTA":return q
        return {"quota":q,"validated_sha256":validate_observed(payload["observed"],"QUOTA",quota_facts(q),context,payload["policy_sha256"])}
    if action in ("OBSERVE_TOOL_CA_WATCHDOG","VALIDATE_TOOL_CA_WATCHDOG"):
        need(set(payload)==({"tool_policy","ca_sha256","watchdog"} if action=="OBSERVE_TOOL_CA_WATCHDOG" else {"tool_policy","ca_sha256","watchdog","observed","policy_sha"}),"PREFLIGHT_INPUT")
        facts=tool_facts(payload["tool_policy"],guard,end)
        current={"toolchain":facts,"ca":ca_facts(payload["ca_sha256"],guard),"watchdog":watchdog_facts(payload["watchdog"],guard)}
        if action=="OBSERVE_TOOL_CA_WATCHDOG":return current
        tool={"runner":"ubuntu24/20261129.29.1","python_version":"3.12.3","toolchain_sha256":sha(canon(facts)),"installed_verified":True,"setpriv_verified":True}
        need(set(payload["observed"])==set(payload["policy_sha"])=={"TOOL","CA","WATCHDOG"},"VALIDATOR_SET")
        validated={k:validate_observed(payload["observed"][k],k,v,context,payload["policy_sha"][k]) for k,v in (("TOOL",tool),("CA",current["ca"]),("WATCHDOG",current["watchdog"]))}
        return {"current":current,"validated_sha256":validated}
    if action in ("STAGE","RECHECK_STAGE"):
        need(set(payload)=={"parent","role","source_files","manifest","manifest_pin","gate","gate_pin","scope_pin","loader","loader_pin","receipt"},"STAGE_INPUT")
        files={k:decode(v,512*1024) for k,v in payload["source_files"].items()};manifest=decode(payload["manifest"],32768);gate=decode(payload["gate"],512*1024);loader=decode(payload["loader"],65536)
        if action=="STAGE":
            need(payload["receipt"] is None,"STAGE_ONCE")
            return st.stage(payload["parent"],payload["role"],files,manifest,payload["manifest_pin"],gate,payload["gate_pin"],payload["scope_pin"],loader,payload["loader_pin"],end)
        return st.recheck(payload["receipt"],files,manifest,gate,loader,guard)
    need(set(payload)>={"archive_key","result_key"},"READBACK_KEYS")
    roots=hr.Roots(nonce,tuple(payload["archive_key"]),tuple(payload["result_key"]),end)
    try:
        if action=="READ_ACQUIRE":
            need(set(payload)=={"archive_key","result_key","scope","scope_raw","role_pin","run_sha","claim_sha","owned_host_closed"},"ACQUIRE_INPUT")
            tr,ids,prior,readback=hr.acquire_readback(roots,payload["scope"],decode(payload["scope_raw"],512*1024),payload["role_pin"],payload["run_sha"],payload["claim_sha"],payload["owned_host_closed"])
            return {"transport":tr,"file_keys":ids,"prior":prior,"readback":readback}
        if action=="READ_OBSERVER":
            need(set(payload)=={"archive_key","result_key","role","role_pin","prior","targets","expected_archive_rows"},"OBSERVER_INPUT")
            acq=rr.strict_private_json(rr.split_frame(roots.read_result("acquire.transport",payload["prior"]["acquire.transport"])))
            prior,batch,root=hr.observer_readback(roots,payload["role"],payload["role_pin"],payload["prior"],payload["targets"],acq["owned_readback"],payload["expected_archive_rows"])
            return {"prior":prior,"batch_sha256":batch,"root_readback_sha256":root}
        need(action=="FINAL_COMPARE" and set(payload)=={"archive_key","result_key","pins","term1","term2","source_sha","transport_sha","custody_sha","scope_raw","fetch_raw"},"FINAL_INPUT")
        # Public projection already finite and sanitized; no raw receipt output.
        raw=hr.final_private_compare(roots,payload["pins"],payload["term1"],payload["term2"],payload["source_sha"],payload["transport_sha"],payload["custody_sha"],decode(payload["scope_raw"],512*1024),decode(payload["fetch_raw"],65536))
        return {"public_b64":base64.b64encode(raw).decode("ascii")}
    finally:roots.close()

def main():
    need(ACTUAL_HELPER_POLICY is not None and ROOT_HELPER_MANIFEST_SHA is not None and os.getuid()==os.geteuid()==0 and os.getgid()==os.getegid()==0 and sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,"ROOT_HELPER_UNBOUND")
    raw=sys.stdin.buffer.read(CAP+1);q=strict(raw)
    need(set(q)=={"schema","manifest","files","action","payload","context"} and q["schema"]=="FIXED_ROOT_HELPER_CALL_R001","CALL")
    ctx=q["context"];need(type(ctx)is dict and set(ctx)=={"policy_sha256","scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256","watchdog_group","mono_end_ns","wall_end_ns"} and ctx["policy_sha256"]==ACTUAL_HELPER_POLICY and all(h(ctx[k]) for k in ("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")),"CONTEXT")
    need(type(ctx["watchdog_group"])is int and ctx["watchdog_group"]>0 and os.getpgrp()==ctx["watchdog_group"],"DETACHED_GROUP")
    t0=last=time.monotonic_ns();w0=time.time_ns();need(type(ctx["mono_end_ns"])is int and type(ctx["wall_end_ns"])is int,"CLOCK")
    def guard():
        nonlocal last
        t=time.monotonic_ns();w=time.time_ns();need(last<=t and w0<=w and abs((t-t0)-(w-w0))<=2*10**9 and t+10**9<ctx["mono_end_ns"] and w+10**9<ctx["wall_end_ns"],"CLOCK");last=t
    guard();activate(load_modules(decode(q["manifest"],32768),q["files"],ROOT_HELPER_MANIFEST_SHA))
    start=time.monotonic_ns();result=fixed_action(q["action"],q["payload"],ctx,guard);guard()
    out=canon({"schema":"FIXED_ROOT_HELPER_RESULT_R001","action":q["action"],"scope_sha256":ctx["scope_sha256"],"run_sha256":ctx["run_sha256"],"claim_sha256":ctx["claim_sha256"],"nonce":ctx["nonce"],"started_ns":start,"finished_ns":time.monotonic_ns(),"pid":os.getpid(),"result":result,"authority":False})
    need(len(out)<=OUT,"RESULT_CAP");sys.stdout.buffer.write(out+b"\n")
if __name__=="__main__":
    try:main()
    except BaseException:sys.stdout.buffer.write(b'{"status":"ROOT_HELPER_HOLD_NO_RETRY","authority":false}\n');raise SystemExit(2)
