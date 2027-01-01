"""Exact acquisition/observer roles and private-frame comparison. Inert."""
import os, time, sys, re, socket
import owned_fetch_port as port
import private_result_lane as result
import inspection_workflow as w
import package_admission as pkg
import archive_fetcher as fetch
import admission_glue as a
ACTUAL_ROLE_SEAL="e4caac8d73c13ec838b50c1428d9a103cb2c718e70953fc9a14e7b702b190be4"
class Hold(ValueError):pass
def need(ok,code):
    if not ok:raise Hold(code)

def role_context(observer,host_review=None,watchdog_group=None):
    # Kernel proc provenance, source custody and actual full OCI role proof
    # remain external prerequisites, not inferred from these local checks.
    need(type(observer)is bool and sys.version_info[:3]==((3,12,16) if observer else (3,12,3)) and sys.platform=="linux" and os.uname().machine=="x86_64","RUNTIME")
    need(os.getuid()==os.geteuid()==os.getgid()==os.getegid()==65532 and set(os.getgroups())<={65532},"UID")
    need(sys.flags.isolated and sys.flags.no_site and sys.flags.dont_write_bytecode,"RUNTIME_FLAGS")
    if observer:need(host_review is None and watchdog_group is None and os.getcwd()=="/review","ROLE_CWD")
    else:need(type(host_review)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}/review-acquire",host_review) and os.getcwd()==host_review and type(watchdog_group)is int and watchdog_group>0 and os.getpgrp()==watchdog_group,"HOST_CWD_GROUP")
    need(dict(os.environ)==({"HOME":"/tmp","TMPDIR":"/tmp","PATH":"/usr/local/bin:/usr/bin:/bin","LANG":"C.UTF-8"} if observer else {"HOME":"/nonexistent","TMPDIR":"/nonexistent","PATH":"/usr/bin:/bin","LANG":"C.UTF-8"}),"ENV")
    if observer:need(not os.path.lexists("/var/run/docker.sock") and not os.path.lexists("/run/podman/podman.sock") and all(os.statvfs(x).f_flag&os.ST_RDONLY for x in ("/","/review")),"ROOT_POLICY")
    else:
        # Host root not RO; only approved protected source and finite quota roots.
        s=os.stat(host_review,follow_symlinks=False);need(s.st_uid==s.st_gid==0 and not s.st_mode&0o022,"HOST_SOURCE")
    raw=port.custody.read_proc("/proc/self/status",16384);fields={}
    for line in raw.splitlines():
        if b":" in line:
            k,v=line.split(b":",1);need(k not in fields,"PROC_STATUS");fields[k]=v.strip()
    need(fields.get(b"NoNewPrivs")==b"1" and (not observer or fields.get(b"Seccomp")==b"2"),"PROC_POLICY")
    for k in (b"CapEff",b"CapBnd",b"CapPrm",b"CapInh",b"CapAmb"):
        v=fields.get(k,b"");need(re.fullmatch(rb"[0-9a-fA-F]+",v) and int(v,16)==0,"CAPS")
    if observer:need({n for _,n in socket.if_nameindex()}=={"lo"},"OBSERVER_NETWORK")
    # Acquisition network admission/egress remains independently unqualified.

def acquisition_role(scope,ca,ca_sha,archive_key,result_key,run_sha,claim_sha,phase_end_ns,reconcile_end_ns,termination_consent=None,nonce=None,host_review=None,watchdog_group=None):
    need(ACTUAL_ROLE_SEAL is not None,"ACQUISITION_ROLE_UNBOUND")
    now=time.monotonic_ns();need(type(phase_end_ns)is int and type(reconcile_end_ns)is int and 0<phase_end_ns-now<=422*10**9 and 0<reconcile_end_ns-phase_end_ns<=60*10**9,"ROLE_DEADLINE")
    role_context(False,host_review,watchdog_group)
    lane=result.ResultLane("ACQUIRE",result_key,archive_key,{},phase_end_ns,nonce)
    journal=None;p=None
    try:
        journal,jkey=lane.open_new("acquire.intent")
        p=port.OwnedPort(scope,ca,ca_sha,archive_key,journal,jkey,run_sha,claim_sha,phase_end_ns,nonce,watchdog_group)
        rows,aggregate=w.schedule_fixed(scope,p,run_sha,claim_sha,phase_end_ns)
        owned_readback=p.finish_role()
        need(time.monotonic_ns()<phase_end_ns,"ROLE_DEADLINE")
        # No host/other-role custody inferred from writer-owned readback.
        data={"schema":"ACQUIRE_OWNED_READBACK_ONLY_R001","rows":rows,"aggregate":aggregate,
              "owned_readback":owned_readback,"intent_bytes":p.journal_bytes,"intent_sha256":p.journal_hash.hexdigest(),"intent_count":len(p.intents),"authority":False,"independent_readback":False}
        x=lane.emit("acquire.transport",data)
        need(time.monotonic_ns()<phase_end_ns,"ROLE_DEADLINE")
        os.close(journal);journal=None;lane.close();return x
    except BaseException:
        if p is not None and p.active and termination_consent is not None and port.ACTUAL_TERMINATION_SEAL is not None and time.monotonic_ns()<reconcile_end_ns:
            try:p.reconcile_owned(reconcile_end_ns,termination_consent)
            except BaseException:pass
        # Known FD closure only. Never unlink partial archive or receipt; actual
        # controller must reconcile externally and mark unknown HOLD.
        if journal is not None:os.close(journal)
        if lane.fd is not None:os.close(lane.fd)
        if p is not None and p.fd is not None:os.close(p.fd)
        raise Hold("ACQUISITION_ROLE_HOLD_NO_RETRY") from None

def observation_role(role,scope_raw,fetch_raw,transport,archive_key,file_keys,result_key,prior,phase_end_ns):
    need(ACTUAL_ROLE_SEAL is not None,"OBSERVATION_ROLE_UNBOUND")
    now=time.monotonic_ns();need(type(role)is int and role in (1,2) and type(phase_end_ns)is int and 0<phase_end_ns-now<=450*10**9,"ROLE")
    role_context(True)
    lane=result.ResultLane(f"OBSERVER_{role}",result_key,archive_key,prior,phase_end_ns)
    try:
        # Strict R002 reader checks same archive root/inodes/size/SRI/SHA and
        # read-only/noexec mount. Own role receipt file only is writable.
        observation=w.observer_role(role,scope_raw,fetch_raw,transport,archive_key,file_keys)
        need(time.monotonic_ns()<phase_end_ns,"ROLE_DEADLINE")
        x=lane.emit(f"observer-{role}.json",observation)
        need(time.monotonic_ns()<phase_end_ns,"ROLE_DEADLINE")
        lane.close();return x
    except BaseException:
        if lane.fd is not None:os.close(lane.fd)
        raise Hold("OBSERVATION_ROLE_HOLD_NO_RETRY") from None

def parse_observation(raw):
    body=result.split_frame(raw);o=result.strict_private_json(body)
    need(o.get("schema")=="BATCH_INSPECTION_R002" and o.get("status")=="OBSERVED_NOT_ACCEPTED_HOLD" and type(o.get("observations"))is list and len(o["observations"])==225,"OBSERVATION_SCHEMA")
    o["observations"]=tuple(o["observations"])
    return o

def compare_private_frames(raw1,raw2,term1,term2,source_sha,transport_sha,custody_sha,scope_raw,fetch_raw):
    """Actual host readback and owned terminal origin unbound. Never emit raw."""
    need(type(raw1)is bytes and type(raw2)is bytes and raw1==raw2,"PRIVATE_OBSERVATION_MISMATCH")
    first=parse_observation(raw1);second=parse_observation(raw2)
    compare=w.compare_observations(first,second,term1,term2,source_sha,transport_sha,custody_sha)
    return w.public_projection(scope_raw,fetch_raw,first,compare)

def actual_dispatch(*args,**kwargs):raise Hold("ACTUAL_OWNER_ROLE_STORAGE_OCI_WATCHDOG_UNBOUND")
if __name__=="__main__":raise SystemExit("HOLD_SOURCE_ONLY")
