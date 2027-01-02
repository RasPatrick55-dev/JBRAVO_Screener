"""Future one-container operator seam, inert until independently accepted scope.
No CLI, no actual invocation or automatic retries. Root gate remains UNSET."""
import json,math,os,re,subprocess,tempfile,time
from podman_route_npm import IMAGE,CONFIG,need,remaining_ns
from podman_start_diag_v007 import one_start,inspect_error
def check_before(route,x,cid,name,expected_mounts):
    h=x["HostConfig"];c=x["Config"];s=x["State"]
    need(x["Id"]==cid and x["Name"]==name and x["Image"]==CONFIG and x["ImageDigest"]==IMAGE.split("@")[1])
    need(x["OCIRuntime"] in ("crun","/usr/bin/crun") and x["RestartCount"]==0)
    need(h["NetworkMode"]=="none" and not h["Privileged"] and h["ReadonlyRootfs"]
         and h["PidMode"]=="private" and h["IpcMode"]=="private" and h["UTSMode"]=="private")
    need(c["User"]=="65532:65532" and not x["EffectiveCaps"] and not x["BoundingCaps"] and not h.get("CapAdd")
         and "no-new-privileges" in " ".join(h["SecurityOpt"])
         and all(v.lower().replace(":","=")!="seccomp=unconfined" for v in h["SecurityOpt"]))
    need(h["PidsLimit"]==32 and h["Memory"]==268435456 and
         (h.get("NanoCpus")==1000000000 or (h.get("CpuQuota")==100000 and h.get("CpuPeriod")==100000)))
    need(not h.get("Devices") and not h.get("PortBindings") and h["RestartPolicy"]["Name"] in ("no",""))
    # Actual OCI spec is checked after init and before application start;
    # do not accept Docker Mounts/schema assumptions as authoritative.
    need(not s["Running"] and s["Status"] in ("configured","created") and s["Pid"]==0)
def check_spec(route,spec,cid,expected_mounts,tail,observed):
    # Every fixed independent predicate gets an outcome, even after another
    # predicate refuses. No path, argv, environment or raw OCI value in receipt.
    verdicts={};observed["predicates"]=verdicts
    def check(name,fn):
        try:ok=fn()
        except (KeyError,TypeError,ValueError,IndexError,AttributeError):verdicts[name]="MALFORMED";return
        except RuntimeError:verdicts[name]="REFUSED";return
        verdicts[name]="PASS" if ok is True else "REFUSED"
    def obj(x):return x if type(x)is dict else {}
    p=obj(spec.get("process"));linux=obj(spec.get("linux"));uid=obj(p.get("user"));root=obj(spec.get("root"))
    rootpath=root.get("path")
    check("ROOT_PATH",lambda:type(rootpath)is str and rootpath.startswith(str(route.graph)+"/overlay/") and rootpath.endswith("/merged") and ".." not in rootpath.split("/"))
    check("ROOT_READONLY",lambda:root["readonly"] is True)
    check("UID_GID",lambda:type(uid["uid"])is int and type(uid["gid"])is int and uid["uid"]==uid["gid"]==65532)
    # Podman v4.9.3 generateSpec always adds explicit group's own GID.
    # Same primary GID grants no additional group authority.
    check("ADDITIONAL_GIDS",lambda:uid.get("additionalGids",[]) in ([],[65532]))
    check("NO_NEW_PRIVILEGES",lambda:p["noNewPrivileges"] is True)
    check("CAPABILITIES",lambda:type(p["capabilities"])is dict and all(not v for v in p["capabilities"].values()))
    check("ARGV",lambda:p["args"] in (["/run/podman-init","--",*tail],["/run/podman-init",*tail]))
    allowed_env={"PATH","HOME","HOSTNAME","TERM","container","LANG","GPG_KEY","PYTHON_VERSION","PYTHON_SHA256","PYTHONUNBUFFERED","PYTHON_GET_PIP_URL","PYTHON_GET_PIP_SHA256","PYTHON_PIP_VERSION"}
    check("ENV_KEYS",lambda:type(p["env"])is list and all(type(e)is str and "=" in e and e.split("=",1)[0] in allowed_env for e in p["env"]))
    ns=linux.get("namespaces")
    namespaces={}
    if type(ns)is list and all(type(x)is dict and type(x.get("type"))is str for x in ns):namespaces={x["type"]:x for x in ns}
    check("NAMESPACE_SET",lambda:type(ns)is list and len(namespaces)==len(ns) and all(k in namespaces for k in ("mount","pid","ipc","uts","network","cgroup")))
    check("NAMESPACE_PRIVATE",lambda:all(not namespaces[k].get("path") for k in ("mount","pid","ipc","uts","cgroup")))
    npath=obj(namespaces.get("network")).get("path")
    check("NETWORK_NAMESPACE",lambda:"network" in namespaces and (not npath or (type(npath)is str and re.fullmatch(r"/(?:var/)?run/netns/netns-[a-f0-9-]+",npath) is not None)))
    sc=obj(linux.get("seccomp"));expected_policy=route.expected_policy
    observed["policy_shape"]={"object":type(linux.get("seccomp"))is dict,"default_match":sc.get("defaultAction")==expected_policy["defaultAction"],"errno_match":sc.get("defaultErrnoRet")==expected_policy["defaultErrnoRet"],"architecture_match":sc.get("architectures")==expected_policy["architectures"],"groups":len(sc["syscalls"]) if type(sc.get("syscalls"))is list and len(sc["syscalls"])<=1000 else None,"groups_exact":sc.get("syscalls")==expected_policy["syscalls"]}
    def policy():
        observed["policy_sha256"]=route.verify_policy(sc)
        return True
    check("SECCOMP_FULL_POLICY",policy)
    r=obj(linux.get("resources"))
    check("PIDS_LIMIT",lambda:r["pids"]["limit"]==32)
    check("MEMORY_LIMIT",lambda:r["memory"]["limit"]==268435456)
    check("CPU_LIMIT",lambda:r["cpu"]["quota"]==r["cpu"]["period"] and r["cpu"]["period"]>0)
    expected={(src,dest) for src,dest in expected_mounts}
    got=set();seen_dest=set();special={"/proc":{"proc"},"/dev":{"tmpfs"},"/dev/pts":{"devpts"},"/dev/shm":{"tmpfs"},"/dev/mqueue":{"mqueue"},"/sys":{"sysfs"},"/sys/fs/cgroup":{"cgroup","cgroup2"},"/tmp":{"tmpfs"},"/work":{"tmpfs"}}
    # Source libpod stores run-generated files under exact private RunDir,
    # passwd/group in StaticDir. Read-only primary path, no arbitrary aliases.
    static=route.static_dir(cid);run=route.run_dir(cid)
    generated={"/etc/hostname":run/"hostname","/etc/resolv.conf":run/"resolv.conf","/run/.containerenv":run/".containerenv","/etc/passwd":static/"passwd","/etc/group":static/"group"}
    roles={"/source":"SOURCE","/wheels":"WHEELS","/review":"REVIEW","/run/podman-init":"INIT","/etc/hostname":"HOSTNAME","/etc/resolv.conf":"RESOLV","/run/.containerenv":"CONTAINERENV","/etc/passwd":"PASSWD","/etc/group":"GROUP","/proc":"PROC","/dev":"DEV","/dev/pts":"DEVPTS","/dev/shm":"SHM","/dev/mqueue":"MQUEUE","/sys":"SYS","/sys/fs/cgroup":"CGROUP","/tmp":"TMP","/work":"WORK"}
    mounts=spec.get("mounts");mount_obs=[]
    observed["mounts"]=mount_obs
    if type(mounts)is list and len(mounts)<=64:
        for m in mounts:
            x=obj(m);dest=x.get("destination");src=x.get("source");typ=x.get("type")
            role=roles.get(dest,"OTHER") if type(dest)is str else "MALFORMED"
            rec={"role":role,"pass":False};mount_obs.append(rec)
            if type(dest)is not str or type(src)is not str or type(typ)is not str or type(x.get("options"))is not list or any(type(v)is not str for v in x["options"]):continue
            opts=set(x["options"]);unique=dest not in seen_dest;seen_dest.add(dest)
            if not unique:continue
            ro="ro" in opts and "rw" not in opts
            private=not ({"shared","rshared","slave","rslave"}&opts)
            if (src,dest) in expected:
                ok=typ=="bind" and ro and private
                if ok:got.add((src,dest))
            elif dest=="/run/podman-init":
                ok=typ=="bind" and src=="/usr/bin/catatonit" and ro and private
            elif dest in generated:
                ok=typ=="bind" and src==str(generated[dest]) and ro and private and {"nosuid","noexec","nodev"}.issubset(opts)
            elif dest=="/dev/shm" and typ=="bind":
                # Private Podman-created bundlePath/shm tmpfs, read-only
                # because the exact CLI disables read-write tmpfs.
                ok=src==str(route.bundle(cid)/"shm") and ro and private and {"nosuid","noexec","nodev"}.issubset(opts)
            else:
                ok=dest in special and typ in special[dest] and typ!="bind"
                if dest in ("/sys","/sys/fs/cgroup"):ok=ok and ro
                if dest in ("/tmp","/work"):
                    sizes={"size=16m","size=16777216","size=16384k"} if dest=="/tmp" else {"size=64m","size=67108864","size=65536k"}
                    modes={"mode=1777","mode=01777"} if dest=="/tmp" else {"mode=0700","mode=700"}
                    ok=ok and private and {"nosuid","nodev","noexec","rw"}.issubset(opts) and not ({"suid","dev","exec","ro"}&opts) and len(sizes&opts)==1 and len(modes&opts)==1
                    if dest=="/work":ok=ok and {"uid=65532","gid=65532"}<=opts
            rec["pass"]=bool(ok)
    check("MOUNT_LIST",lambda:type(mounts)is list and 0<len(mounts)<=64 and len(mount_obs)==len(mounts) and all(x["pass"] for x in mount_obs))
    check("MOUNT_USER_SET",lambda:got==expected and {"/work","/tmp","/proc","/review"}<=seen_dest)
    check("DEVICE_SET",lambda:type(linux.get("devices",[]))is list and all(x.get("path") in ("/dev/null","/dev/zero","/dev/full","/dev/random","/dev/urandom","/dev/tty","/dev/ptmx") for x in linux.get("devices",[])))
    need(bool(verdicts) and all(v=="PASS" for v in verdicts.values()))
    return observed["policy_sha256"]
def terminal_state(s):
    if type(s) is not dict:return "UNKNOWN"
    if s.get("Running") is False and s.get("Restarting") is False and type(s.get("Pid")) is int and s["Pid"]==0:
        if s.get("Status")=="exited":return "EXITED_PID0"
        if s.get("Status")=="created":return "CREATED_PID0_HISTORICAL_UNKNOWN"
    return "UNKNOWN"
def typed_child_receipt(raw,scope_sha,observed_exit):
    if type(raw)is not bytes or not 0<len(raw)<=4096:return "RECEIPT_EMPTY_OR_OVER_CAP",None
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise ValueError()
            d[k]=v
        return d
    def bad(v):raise ValueError()
    try:o=json.loads(raw.decode("ascii"),object_pairs_hook=unique,parse_constant=bad,parse_float=bad)
    except (ValueError,UnicodeError,RecursionError):return "RECEIPT_INVALID_JSON",None
    if type(o)is not dict:return "RECEIPT_INVALID_SCHEMA",None
    markers={'SOURCE': ['ARGV', 'WRITER_SOURCE', 'FIXTURE_SOURCE'], 'CONTEXT': ['PYTHON_VERSION', 'PLATFORM', 'ARCHITECTURE', 'UID', 'GID', 'GROUPS', 'CWD', 'ISOLATED', 'NO_SITE', 'NO_BYTECODE', 'ENV_KEYS', 'HOME', 'TMPDIR', 'PATH', 'LANG', 'PROC_STATUS_READ', 'NO_NEW_PRIVS', 'SECCOMP', 'CAP_EFF', 'CAP_BND', 'CAP_PRM', 'CAP_INH', 'CAP_AMB', 'NETWORK_INTERFACES', 'DOCKER_SOCKET_ABSENT', 'PODMAN_SOCKET_ABSENT', 'ROOT_READONLY', 'REVIEW_READONLY'], 'MOUNT': ['MOUNTINFO_READ', 'PROCFS_IDENTITY', 'MOUNT_NAMESPACE', 'WORK_OPEN', 'WORK_OWNER', 'WORK_MODE', 'WORK_EMPTY', 'WORK_FD_MOUNT', 'WORK_MOUNTINFO', 'WORK_SIZE', 'PARENT_MKDIR', 'PARENT_OPEN', 'PARENT_OWNER_MODE', 'PARENT_FD_MOUNT'], 'FIXTURE': ['FIXTURE_INPUT', 'PARENT_EMPTY', 'EXACT_CONTROLLER', 'INDEPENDENT_READBACK', 'EXCLUSIVE_ROOT', 'DUPLICATE_FILE', 'SYMLINK_ANCESTOR', 'SYMLINK_LEAF', 'EXTRA_FILE', 'PARTIAL_RETAINED', 'FINAL_ROOT_SET'], 'FINAL': ['WORK_ROOT_SET', 'WORK_MOUNTINFO', 'MOUNT_NAMESPACE']}
    if (set(o)=={"status","stage","check","check_status","operational_authority"} and o.get("status")=="HOLD_NO_RETRY" and o.get("operational_authority") is False and type(o.get("stage")) is str and o["stage"] in markers and type(o.get("check")) is str and o["check"] in markers[o["stage"]] and o.get("check_status") in ("REFUSED","ERROR_OR_HOLD") and type(observed_exit)is int and observed_exit==2):return "TYPED_HOLD_OBSERVED",o
    expected={"status":"DIRFD_NEUTRAL_PASS","scope_sha256":scope_sha,"tests":["EXACT_SEALED_READBACK","EXCLUSIVE_ROOT","DUPLICATE_FILE_PARTIAL_RETAINED","SYMLINK_ANCESTOR_EXCLUSIVE_REFUSAL","SYMLINK_LEAF_EXCLUSIVE_REFUSAL","EXTRA_FILE_REFUSAL","PARTIAL_RETAINED_NO_CLEANUP"],"root_count":6,"package_payloads":0,"native_exec":False,"app":False,"scope":"FICTIONAL_NEUTRAL_ONLY","operational_authority":False}
    if o==expected and all(type(o[k])is int for k in ("root_count","package_payloads")) and all(type(o[k])is bool for k in ("native_exec","app","operational_authority")) and type(observed_exit)is int and observed_exit==0:return "TYPED_OBSERVED",o
    return "RECEIPT_INVALID_SCHEMA",None
def create_id_receipt(raw,diag):
    # Same accepted identity as prior exact ASCII strip/64hex check. Bounded
    # output is never returned to receipt as raw text or ID.
    diag["returned_bytes"]=len(raw) if type(raw)is bytes else None
    if type(raw)is not bytes or not 0<len(raw)<=32768:
        diag["id_shape"]="EMPTY_OR_OVER_CAP";raise RuntimeError("CREATE_ID_HOLD")
    try:cid=raw.decode("ascii").strip()
    except UnicodeError:diag["id_shape"]="NON_ASCII";raise RuntimeError("CREATE_ID_HOLD")
    if re.fullmatch(r"[0-9a-f]{64}",cid) is None:
        diag["id_shape"]="OTHER";raise RuntimeError("CREATE_ID_HOLD")
    diag["id_shape"]="EXACT_64_HEX";return cid

def run_one(route,name,source,wheels,review_dir,scope_sha,deadline,state,mode):
    """Only after independently verified immutable image, source, all27
    static+security gate, reviewed runtime and genuine external owner reservation."""
    need(mode=="FUNCTIONAL")
    key="container"
    state[key]={"stage":"CREATE_ADMISSION","created":None,"start_returned":None,
                       "podman_wait_exit":None,"podman_inspect_exit":None,"closure":"UNKNOWN",
                       "child_receipt_status":"NOT_OBSERVED","child":None,"start_cli":None,"init_cli":None,"oci_spec_verified":False,"oci_seccomp_policy_sha256":None,"oci_spec_observation":None,"state_error_categories":["UNKNOWN"],"reconcile_initial_error_categories":None}
    d=state[key]
    need(deadline-time.monotonic()>=109)
    argv,tail=route.create_args(name,source,wheels,review_dir,scope_sha,mode)
    d["stage"]="CREATE"
    d["create_cli"]={};d["create_identity"]={"id_shape":"NOT_OBSERVED"}
    raw=route.cmd(argv,deadline,32768,d["create_cli"])
    cid=create_id_receipt(raw,d["create_identity"])
    d["created"]=True
    expected={(review_dir,"/review")}
    d["stage"]="INSPECT_PRESTART"
    d["inspect_prestart"]={};observed=route.inspect(cid,deadline,d["inspect_prestart"]);d["closure"]=terminal_state(observed["State"])
    d["state_error_categories"]=inspect_error(observed["State"].get("Error"))
    check_before(route,observed,cid,name,expected)
    try:
        d["stage"]="OCI_INIT";d["closure"]="UNKNOWN"
        d["init_timing"]={"remaining_before_ns":remaining_ns(deadline),"recheck":{}};t0=time.monotonic_ns()
        try:
            route.recheck(d["init_timing"]["recheck"],deadline);d["init_cli"]={};c0=time.monotonic_ns()
            try:
                route.admission_guard(deadline,5);one_start(route.prefix,cid,deadline,d["init_cli"],"init")
            finally:d["init_timing"]["cli_elapsed_ns"]=time.monotonic_ns()-c0
        finally:
            d["init_timing"].update(elapsed_ns=time.monotonic_ns()-t0,remaining_after_ns=remaining_ns(deadline))
        d["stage"]="OCI_SPEC_PRESTART"
        d["oci_spec_observation"]={"inspect_after_init":{},"acquisition":{},"evaluation":{}}
        x=route.inspect(cid,deadline,d["oci_spec_observation"]["inspect_after_init"]);spec=route.spec(x,cid,deadline,d["oci_spec_observation"]["acquisition"])
        d["oci_seccomp_policy_sha256"]=check_spec(route,spec,cid,expected,tail,d["oci_spec_observation"]["evaluation"]);d["oci_spec_verified"]=True
        d["stage"]="START"
        d["start_timing"]={"remaining_before_ns":remaining_ns(deadline),"recheck":{}};t0=time.monotonic_ns()
        try:
            route.recheck(d["start_timing"]["recheck"],deadline);d["start_cli"]={};c0=time.monotonic_ns()
            try:
                route.admission_guard(deadline,90);one_start(route.prefix,cid,deadline,d["start_cli"],"start");d["start_returned"]=True
            finally:d["start_timing"]["cli_elapsed_ns"]=time.monotonic_ns()-c0
        finally:
            d["start_timing"].update(elapsed_ns=time.monotonic_ns()-t0,remaining_after_ns=remaining_ns(deadline))
        d["stage"]="WAIT"
        rc=route.cmd(["wait",cid],deadline).decode("ascii").strip()
        if re.fullmatch(r"[0-9]{1,3}",rc) and int(rc)<=255:d["podman_wait_exit"]=int(rc)
        d["stage"]="INSPECT_TERMINAL"
        d["inspect_terminal"]={};x=route.inspect(cid,deadline,d["inspect_terminal"]);s=x["State"];d["closure"]=terminal_state(s)
        d["state_error_categories"]=inspect_error(s.get("Error"))
        if type(s.get("ExitCode")) is int and 0<=s["ExitCode"]<=255:d["podman_inspect_exit"]=s["ExitCode"]
        need(d["closure"]=="EXITED_PID0" and d["podman_wait_exit"] is not None and d["podman_wait_exit"]==d["podman_inspect_exit"])
        # Nonzero is still a known exited terminal. Preserve its typed receipt
        # before refusing success; no extra log fetch for unknown closure.
        d["stage"]="CHILD_RECEIPT"
        d["child_receipt_status"]="UNKNOWN"
        d["child_logs_command"]={}
        raw=route.cmd(["logs",cid],deadline,16384,d["child_logs_command"])
        status,o=typed_child_receipt(raw,scope_sha,d["podman_wait_exit"])
        d["child_receipt_status"]=status
        if o is not None:d["child"]=o
        # Preserve an exact typed HOLD before refusing the terminal.
        # Only the unchanged PASS schema and observed exit0/!OOM can pass.
        need(status=="TYPED_OBSERVED")
        need(d["podman_wait_exit"]==0 and not s["OOMKilled"])
        d["stage"]="TERMINAL_PASS"
        return o
    except Exception:
        # If already observed exited/PID0, preserve exact terminal; do not re-read.
        # Otherwise one bounded existing reconciliation route, only exact known ID.
        if d["closure"]!="EXITED_PID0":
            failure_stage=d["stage"];end=time.monotonic()+10
            try:
                d["inspect_reconcile"]={};s=route.inspect(cid,end,d["inspect_reconcile"])["State"]
                d["reconcile_initial_error_categories"]=inspect_error(s.get("Error"))
                if s["Running"] or (type(s.get("Pid"))is int and s["Pid"]>0):route.cmd(["kill",cid],end)
                d["inspect_reconcile_final"]={};s=route.inspect(cid,end,d["inspect_reconcile_final"])["State"];d["closure"]=terminal_state(s)
                d["state_error_categories"]=inspect_error(s.get("Error"))
                if d["closure"]=="EXITED_PID0" and type(s.get("ExitCode")) is int and 0<=s["ExitCode"]<=255:
                    d["podman_inspect_exit"]=s["ExitCode"]
            except Exception:d["closure"]="UNKNOWN"
            d["stage"]=failure_stage
        raise RuntimeError("CONTAINER_TERMINAL_HOLD" if d["closure"]=="EXITED_PID0" else "CONTAINER_CLOSURE_UNKNOWN")
# No image pull, source acquisition, test launch or reservation by importing.