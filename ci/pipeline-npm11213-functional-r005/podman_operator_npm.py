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
    need(c["User"]=="65534:65534" and not x["EffectiveCaps"] and not x["BoundingCaps"] and not h.get("CapAdd")
         and "no-new-privileges" in " ".join(h["SecurityOpt"])
         and all(v.lower().replace(":","=")!="seccomp=unconfined" for v in h["SecurityOpt"]))
    need(h["PidsLimit"]==64 and h["Memory"]==2147483648 and
         (h.get("NanoCpus")==2000000000 or (h.get("CpuQuota")==200000 and h.get("CpuPeriod")==100000)))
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
    check("UID_GID",lambda:type(uid["uid"])is int and type(uid["gid"])is int and uid["uid"]==uid["gid"]==65534)
    # Podman v4.9.3 generateSpec always adds explicit group's own GID.
    # Same primary GID grants no additional group authority.
    check("ADDITIONAL_GIDS",lambda:uid.get("additionalGids",[]) in ([],[65534]))
    check("NO_NEW_PRIVILEGES",lambda:p["noNewPrivileges"] is True)
    check("CAPABILITIES",lambda:type(p["capabilities"])is dict and all(not v for v in p["capabilities"].values()))
    check("ARGV",lambda:p["args"] in (["/run/podman-init","--",*tail],["/run/podman-init",*tail]))
    allowed_env={"PATH","HOME","HOSTNAME","TERM","container","LANG","NODE_VERSION","YARN_VERSION"}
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
    check("PIDS_LIMIT",lambda:r["pids"]["limit"]==64)
    check("MEMORY_LIMIT",lambda:r["memory"]["limit"]==2147483648)
    check("CPU_LIMIT",lambda:r["cpu"]["quota"]==2*r["cpu"]["period"] and r["cpu"]["period"]>0)
    expected={(src,dest) for src,dest in expected_mounts}
    got=set();seen_dest=set();special={"/proc":{"proc"},"/dev":{"tmpfs"},"/dev/pts":{"devpts"},"/dev/shm":{"tmpfs"},"/dev/mqueue":{"mqueue"},"/sys":{"sysfs"},"/sys/fs/cgroup":{"cgroup","cgroup2"},"/tmp":{"tmpfs"}}
    # Source libpod stores run-generated files under exact private RunDir,
    # passwd/group in StaticDir. Read-only primary path, no arbitrary aliases.
    static=route.static_dir(cid);run=route.run_dir(cid)
    generated={"/etc/hostname":run/"hostname","/etc/resolv.conf":run/"resolv.conf","/run/.containerenv":run/".containerenv","/etc/passwd":static/"passwd","/etc/group":static/"group"}
    roles={"/source":"SOURCE","/wheels":"WHEELS","/review":"REVIEW","/run/podman-init":"INIT","/etc/hostname":"HOSTNAME","/etc/resolv.conf":"RESOLV","/run/.containerenv":"CONTAINERENV","/etc/passwd":"PASSWD","/etc/group":"GROUP","/proc":"PROC","/dev":"DEV","/dev/pts":"DEVPTS","/dev/shm":"SHM","/dev/mqueue":"MQUEUE","/sys":"SYS","/sys/fs/cgroup":"CGROUP","/tmp":"TMP"}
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
                if dest=="/tmp":ok=ok and {"nosuid","nodev","rw"}.issubset(opts) and "noexec" not in opts and bool({"size=1g","size=1073741824","size=1048576k"}&opts)
            rec["pass"]=bool(ok)
    check("MOUNT_LIST",lambda:type(mounts)is list and 0<len(mounts)<=64 and len(mount_obs)==len(mounts) and all(x["pass"] for x in mount_obs))
    check("MOUNT_USER_SET",lambda:got==expected)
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
    """Pure bounded projection. No raw bytes, arbitrary keys or exception text escape."""
    if type(raw)is not bytes or not 0<len(raw)<=16384:
        return "RECEIPT_EMPTY_OR_OVER_CAP",None
    class DuplicateKey(ValueError):pass
    def unique(pairs):
        d={}
        for k,v in pairs:
            if k in d:raise DuplicateKey()
            d[k]=v
        return d
    def invalid_constant(value):raise ValueError()
    def finite_float(value):
        f=float(value)
        if not math.isfinite(f):raise ValueError()
        return f
    try:o=json.loads(raw.decode("utf-8",errors="strict"),object_pairs_hook=unique,
                     parse_constant=invalid_constant,parse_float=finite_float)
    except DuplicateKey:return "RECEIPT_DUPLICATE_KEY",None
    except (ValueError,UnicodeError,RecursionError):return "RECEIPT_INVALID_JSON",None
    if type(o)is not dict:return "RECEIPT_INVALID_SCHEMA",None
    if o.get("status")=="HOLD_NO_RETRY":
        stages=("PRECHECK","SEED","CACHE","OFFLINE_SUCCESS","OFFLINE_NEGATIVE","BUNDLE")
        keys={"status","stage","syscall_attempt_observation","operational_authority"}
        if type(o.get("stage"))is not str or o["stage"] not in stages:
            return "RECEIPT_INVALID_SCHEMA",None
        if o["stage"]=="PRECHECK":
            keys.add("precheck")
        if (set(o)!=keys or o["syscall_attempt_observation"]!="UNKNOWN" or o["operational_authority"] is not False):
            return "RECEIPT_INVALID_SCHEMA",None
        if o["stage"]=="PRECHECK":
            markers=(
            "ARGV_SCOPE","FIXTURE_FILE_TYPE","FIXTURE_JSON","FIXTURE_LINK_COUNT",
            "FIXTURE_LSTAT","FIXTURE_READ","FIXTURE_READ_SIZE","FIXTURE_SIZE_LIMIT",
            "GLOBAL_CONFIG_CREATE","MAKE_FETCH_HAPPEN_MANIFEST_FILE_TYPE","MAKE_FETCH_HAPPEN_MANIFEST_JSON","MAKE_FETCH_HAPPEN_MANIFEST_LINK_COUNT",
            "MAKE_FETCH_HAPPEN_MANIFEST_LSTAT","MAKE_FETCH_HAPPEN_MANIFEST_READ","MAKE_FETCH_HAPPEN_MANIFEST_READ_SIZE","MAKE_FETCH_HAPPEN_MANIFEST_SIZE_LIMIT",
            "MAKE_FETCH_HAPPEN_MANIFEST_VERSION","NODE_ARCH","NODE_EXEC_PATH","NODE_GID",
            "NODE_PLATFORM","NODE_UID","NODE_VERSION","NPM_MANIFEST_FILE_TYPE",
            "NPM_MANIFEST_JSON","NPM_MANIFEST_LINK_COUNT","NPM_MANIFEST_LSTAT","NPM_MANIFEST_READ",
            "NPM_MANIFEST_READ_SIZE","NPM_MANIFEST_SIZE_LIMIT","NPM_MANIFEST_VERSION","NPM_VERSION_CHILD_ERROR",
            "NPM_VERSION_DEADLINE","NPM_VERSION_EXIT","NPM_VERSION_SCRATCH_EMPTY","NPM_VERSION_SCRATCH_READ",
            "NPM_VERSION_SPAWN","NPM_VERSION_STDERR","NPM_VERSION_STREAM_CAP","NPM_VERSION_TERMINAL_UNKNOWN",
            "NPM_VERSION_TIMEOUT","NPM_VERSION_VALUE","NPM_VERSION_WAIT","PACOTE_MANIFEST_FILE_TYPE",
            "PACOTE_MANIFEST_JSON","PACOTE_MANIFEST_LINK_COUNT","PACOTE_MANIFEST_LSTAT","PACOTE_MANIFEST_READ",
            "PACOTE_MANIFEST_READ_SIZE","PACOTE_MANIFEST_SIZE_LIMIT","PACOTE_MANIFEST_VERSION","PROC_CAP_BND",
            "PROC_CAP_EFF","PROC_IPV4_ROUTE","PROC_NO_NEW_PRIVS","PROC_SECCOMP",
            "PROC_STATUS_READ","REGISTRY_FETCH_MANIFEST_FILE_TYPE","REGISTRY_FETCH_MANIFEST_JSON","REGISTRY_FETCH_MANIFEST_LINK_COUNT",
            "REGISTRY_FETCH_MANIFEST_LSTAT","REGISTRY_FETCH_MANIFEST_READ","REGISTRY_FETCH_MANIFEST_READ_SIZE","REGISTRY_FETCH_MANIFEST_SIZE_LIMIT",
            "REGISTRY_FETCH_MANIFEST_VERSION","SCENARIOS_COUNT","SCRATCH_HOME_CREATE","SCRATCH_LOGS_CREATE",
            "SCRATCH_ROOT_CREATE","SCRATCH_TMP_CREATE","SEED_BUNDLE_CREATE","SEED_DIRECTORY_CREATE",
            "SEED_MISSING_OPTIONAL_CREATE","SEED_SUCCESS_CREATE","SYSFS_NETWORK_INTERFACES","USER_CONFIG_CREATE",
            )
            if type(o["precheck"])is not str or o["precheck"] not in markers:
                return "RECEIPT_INVALID_SCHEMA",None
        if type(observed_exit)is not int or observed_exit!=2:return "HOLD_EXIT_MISMATCH",None
        result={"status":"HOLD_NO_RETRY","stage":o["stage"],
                "syscall_attempt_observation":"UNKNOWN","operational_authority":False}
        if o["stage"]=="PRECHECK":result["precheck"]=o["precheck"]
        return "TYPED_HOLD_OBSERVED",result
    fields={"status","metadata_responses","archive_responses","positive_packages","negative","bundle_refusal","seed_unchanged","seed_inventory_sha256","node_sha256","npm_cli_sha256","scope_sha256","syscall_attempt_observation","operational_authority"}
    if (set(o)==fields and o["status"]=="FUNCTIONAL_SYNTHETIC_PASS"
        and type(o["metadata_responses"])is int and o["metadata_responses"]==7
        and type(o["archive_responses"])is int and o["archive_responses"]==0
        and type(o["positive_packages"])is int and o["positive_packages"]==4
        and o["negative"] in ("OPTIONAL_PRUNED_REJECTED","OPTIONAL_CACHE_MISS")
        and o["bundle_refusal"] is True and o["seed_unchanged"] is True
        and o["syscall_attempt_observation"]=="UNKNOWN" and o["operational_authority"] is False
        and o["scope_sha256"]==scope_sha and type(o["seed_inventory_sha256"])is dict
        and set(o["seed_inventory_sha256"])=={"success","missing_optional","bundled"}
        and all(type(v)is str and re.fullmatch(r"[0-9a-f]{64}",v) is not None for v in
                (*o["seed_inventory_sha256"].values(),o["node_sha256"],o["npm_cli_sha256"]))):
        return "TYPED_OBSERVED",o
    return "RECEIPT_INVALID_SCHEMA",None

def run_one(route,name,source,wheels,review_dir,scope_sha,deadline,state,mode):
    """Only after independently verified immutable image, source, all27
    static+security gate, reviewed runtime and genuine external owner reservation."""
    need(mode=="FUNCTIONAL")
    key="container"
    state[key]={"stage":"CREATE_ADMISSION","created":None,"start_returned":None,
                       "podman_wait_exit":None,"podman_inspect_exit":None,"closure":"UNKNOWN",
                       "child_receipt_status":"NOT_OBSERVED","child":None,"start_cli":None,"init_cli":None,"oci_spec_verified":False,"oci_seccomp_policy_sha256":None,"oci_spec_observation":None,"state_error_categories":["UNKNOWN"],"reconcile_initial_error_categories":None}
    d=state[key]
    need(deadline-time.monotonic()>=180)
    argv,tail=route.create_args(name,source,wheels,review_dir,scope_sha,mode)
    d["stage"]="CREATE"
    cid=route.cmd(argv,deadline).decode("ascii").strip()
    need(re.fullmatch(r"[0-9a-f]{64}",cid) is not None)
    d["created"]=True
    expected={(source,"/source"),(wheels,"/wheels"),(review_dir,"/review")}
    d["stage"]="INSPECT_PRESTART"
    d["inspect_prestart"]={};observed=route.inspect(cid,deadline,d["inspect_prestart"]);d["closure"]=terminal_state(observed["State"])
    d["state_error_categories"]=inspect_error(observed["State"].get("Error"))
    check_before(route,observed,cid,name,expected)
    try:
        d["stage"]="OCI_INIT";d["closure"]="UNKNOWN"
        d["init_timing"]={"remaining_before_ns":remaining_ns(deadline),"recheck":{}};t0=time.monotonic_ns()
        try:
            route.recheck(d["init_timing"]["recheck"],deadline);d["init_cli"]={};c0=time.monotonic_ns()
            try:one_start(route.prefix,cid,deadline,d["init_cli"],"init")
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
            try:one_start(route.prefix,cid,deadline,d["start_cli"],"start");d["start_returned"]=True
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