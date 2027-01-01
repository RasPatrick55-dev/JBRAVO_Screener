"""Future one-container operator seam, inert until independently accepted scope.
No CLI, no actual invocation or automatic retries. Root gate remains UNSET."""
import json,os,re,subprocess,tempfile,time
from podman_route_v011 import IMAGE,CONFIG,need
from podman_start_diag_v007 import one_start,inspect_error
PASS={"status":"PUBLIC_12_CASES_PASSED","collected":12,"passed":12,"skipped":0,"failed":0,"production_parity":False}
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
def check_spec(route,spec,cid,expected_mounts,tail):
    p=spec["process"];linux=spec["linux"];uid=p["user"]
    rootpath=spec["root"]["path"]
    need(type(rootpath)is str and rootpath.startswith(str(route.graph)+"/overlay/") and rootpath.endswith("/merged") and ".." not in rootpath.split("/"))
    need(spec["root"]["readonly"] is True and uid["uid"]==65534 and uid["gid"]==65534 and not uid.get("additionalGids"))
    need(p["noNewPrivileges"] is True and all(not v for v in p["capabilities"].values()))
    need(p["args"] in (["/run/podman-init","--",*tail],["/run/podman-init",*tail]))
    allowed_env={"PATH","HOME","HOSTNAME","TERM","container","LANG","GPG_KEY","PYTHON_VERSION","PYTHON_SHA256","PYTHONUNBUFFERED","PYTHON_GET_PIP_URL","PYTHON_GET_PIP_SHA256","PYTHON_PIP_VERSION"}
    need(all(e.split("=",1)[0] in allowed_env for e in p["env"]))
    namespaces={x["type"]:x for x in linux["namespaces"]}
    need(all(k in namespaces for k in ("mount","pid","ipc","uts","network","cgroup")))
    need(all(not namespaces[k].get("path") for k in ("mount","pid","ipc","uts","cgroup")))
    # none plus actual neutral loopback check; if Podman names a private netns,
    # only exact runtime-generated path shape permitted, never host ns path.
    npath=namespaces["network"].get("path")
    need(not npath or re.fullmatch(r"/(?:var/)?run/netns/netns-[a-f0-9-]+",npath) is not None)
    need(type(linux.get("seccomp"))is dict and linux["seccomp"]["defaultAction"]=="SCMP_ACT_ERRNO")
    policy_sha=route.verify_policy(linux["seccomp"])
    r=linux["resources"]
    need(r["pids"]["limit"]==64 and r["memory"]["limit"]==2147483648 and r["cpu"]["quota"]==2*r["cpu"]["period"] and r["cpu"]["period"]>0)
    # Only actual three read-only user bind mounts; no host/private bind source.
    expected={(src,dest) for src,dest in expected_mounts}
    got=set();seen_dest=set();special={"/proc":{"proc"},"/dev":{"tmpfs"},"/dev/pts":{"devpts"},"/dev/shm":{"tmpfs"},"/dev/mqueue":{"mqueue"},"/sys":{"sysfs"},"/sys/fs/cgroup":{"cgroup","cgroup2"},"/tmp":{"tmpfs"}}
    generated={"/etc/hostname","/etc/resolv.conf","/run/.containerenv","/etc/passwd","/etc/group"}
    for m in spec["mounts"]:
        dest=m["destination"];src=m["source"];typ=m["type"];opts=set(m.get("options",[]))
        need(dest not in seen_dest);seen_dest.add(dest)
        if (src,dest) in expected:
            need(typ=="bind" and "ro" in opts and "rw" not in opts and not ({"shared","rshared","slave","rslave"}&opts));got.add((src,dest))
        elif dest=="/run/podman-init":
            need(typ=="bind" and src=="/usr/bin/catatonit" and "ro" in opts and "rw" not in opts)
        elif dest in generated:
            expected_prefix=str(route.graph/"overlay-containers"/cid/"userdata")+"/"
            need(typ=="bind" and src.startswith(expected_prefix) and "/" not in src[len(expected_prefix):] and "ro" in opts and "rw" not in opts)
        else:
            need(dest in special and typ in special[dest] and not typ=="bind")
            if dest in ("/sys","/sys/fs/cgroup"):need("ro" in opts and "rw" not in opts)
            if dest=="/tmp":need({"nosuid","nodev","rw"}.issubset(opts) and "noexec" not in opts and bool({"size=1g","size=1073741824","size=1048576k"}&opts))
    need(got==expected)
    need(all(x.get("path") in ("/dev/null","/dev/zero","/dev/full","/dev/random","/dev/urandom","/dev/tty","/dev/ptmx") for x in linux.get("devices",[])))
    return policy_sha
STAGES={"SCOPE","PREFLIGHT","SOURCE_READBACK","WHEEL_READBACK","PIP_INSTALL","INSTALLED_EXPECTED",
        "INSTALLED_READBACK","DISTRO_READBACK","PYTEST_CHILD","PYTEST_CHILD_PREFLIGHT","PYTEST_IMPORT","PYTEST_EXECUTION","TERMINAL_PASS"}
REASONS={"CONTAINED_HOLD","SCOPE_MISMATCH","PREFLIGHT_MISMATCH","SOURCE_MISMATCH","WHEEL_MISMATCH",
         "PIP_TIMEOUT","PIP_NONZERO","WHEEL_PATH_INVALID","DATA_RELOCATION_UNSUPPORTED","EXECUTABLE_PTH",
         "EXPECTED_DUPLICATE","WHEEL_MEMBER_SIZE_MISMATCH","INSTALLED_SYMLINK","INSTALLED_UNEXPECTED_PATH",
         "INSTALLED_SHA_OR_SIZE_MISMATCH","INSTALLED_MISSING_FILE","DISTRO_IDENTITY_MISMATCH",
         "PYTEST_CHILD_TIMEOUT","PYTEST_CHILD_RECEIPT_UNKNOWN","PYTEST_COUNT_OR_EXIT_MISMATCH","UNCLASSIFIED"}
FIELDS={"child_stage","child_reason","source_files_verified","wheel_files_verified","expected_installed_files",
        "verified_installed_files","distribution_count","pip_exit","pytest_exit","collected","passed","skipped","failed"}
def typed_child(raw):
    if type(raw)is not bytes or not 0<len(raw)<=4096:return None
    try:o=json.loads(raw)
    except Exception:return None
    if type(o)is not dict or set(o)!=FIELDS|{"status","production_parity"}:return None
    if o["status"] not in ("HOLD_CONTAINED","PUBLIC_12_CASES_PASSED") or o["production_parity"] is not False:return None
    if type(o["child_stage"])is not str or o["child_stage"] not in STAGES:return None
    if o["child_reason"] is not None and (type(o["child_reason"])is not str or o["child_reason"] not in REASONS):return None
    for k in FIELDS-{"child_stage","child_reason"}:
        v=o[k]
        if v is not None and not (type(v)is int and (-(2**31)<=v<=2**31-1 if k.endswith("_exit") else 0<=v<=100000)):return None
    return o
def terminal_state(s):
    if type(s) is not dict:return "UNKNOWN"
    if s.get("Running") is False and s.get("Restarting") is False and type(s.get("Pid")) is int and s["Pid"]==0:
        if s.get("Status")=="exited":return "EXITED_PID0"
        if s.get("Status")=="created":return "CREATED_PID0_HISTORICAL_UNKNOWN"
    return "UNKNOWN"
def run_one(route,name,source,wheels,review_dir,scope_sha,deadline,state,mode):
    """Only after independently verified immutable image, source, all27
    static+security gate, reviewed runtime and genuine external owner reservation."""
    need(mode in ("NEUTRAL","APPLICATION"))
    key="neutral_container" if mode=="NEUTRAL" else "container"
    state[key]={"stage":"CREATE_ADMISSION","created":None,"start_returned":None,
                       "podman_wait_exit":None,"podman_inspect_exit":None,"closure":"UNKNOWN",
                       "child_receipt_status":"NOT_OBSERVED","child":None,"start_cli":None,"init_cli":None,"oci_spec_verified":False,"oci_seccomp_policy_sha256":None,"state_error_categories":["UNKNOWN"],"reconcile_initial_error_categories":None}
    d=state[key]
    need(deadline-time.monotonic()>=(15 if mode=="NEUTRAL" else 435))
    argv,tail=route.create_args(name,source,wheels,review_dir,scope_sha,mode)
    d["stage"]="CREATE"
    cid=route.cmd(argv,deadline).decode("ascii").strip()
    need(re.fullmatch(r"[0-9a-f]{64}",cid) is not None)
    d["created"]=True
    expected={(source,"/source"),(wheels,"/wheels"),(review_dir,"/review")}
    d["stage"]="INSPECT_PRESTART"
    observed=route.inspect(cid,deadline);d["closure"]=terminal_state(observed["State"])
    d["state_error_categories"]=inspect_error(observed["State"].get("Error"))
    check_before(route,observed,cid,name,expected)
    try:
        d["stage"]="OCI_INIT";d["closure"]="UNKNOWN"
        route.recheck();d["init_cli"]={};one_start(route.prefix,cid,deadline,d["init_cli"],"init")
        d["stage"]="OCI_SPEC_PRESTART"
        x=route.inspect(cid,deadline);d["oci_seccomp_policy_sha256"]=check_spec(route,route.spec(x,cid,deadline),cid,expected,tail);d["oci_spec_verified"]=True
        d["stage"]="START"
        route.recheck();d["start_cli"]={};one_start(route.prefix,cid,deadline,d["start_cli"],"start");d["start_returned"]=True
        d["stage"]="WAIT"
        rc=route.cmd(["wait",cid],deadline).decode("ascii").strip()
        if re.fullmatch(r"[0-9]{1,3}",rc) and int(rc)<=255:d["podman_wait_exit"]=int(rc)
        d["stage"]="INSPECT_TERMINAL"
        x=route.inspect(cid,deadline);s=x["State"];d["closure"]=terminal_state(s)
        d["state_error_categories"]=inspect_error(s.get("Error"))
        if type(s.get("ExitCode")) is int and 0<=s["ExitCode"]<=255:d["podman_inspect_exit"]=s["ExitCode"]
        need(d["closure"]=="EXITED_PID0" and d["podman_wait_exit"] is not None and d["podman_wait_exit"]==d["podman_inspect_exit"])
        # Nonzero is still a known exited terminal. Preserve its typed receipt
        # before refusing success; no extra log fetch for unknown closure.
        d["stage"]="CHILD_RECEIPT"
        d["child_receipt_status"]="UNKNOWN"
        raw=route.cmd(["logs","--tail","4",cid],deadline,4096)
        if mode=="NEUTRAL":
            try:o=json.loads(raw)
            except Exception:o=None
            if not (type(o)is dict and set(o)=={"status","stage","checks"} and o["status"] in ("NEUTRAL_START_PASS","NEUTRAL_START_HOLD") and o["stage"] in ("SCOPE","IDENTITY","CAP_SECCOMP","NETWORK","MOUNTS","SECRETLESS","TMPFS","TERMINAL") and type(o["checks"])is int and 0<=o["checks"]<=7):o=None
        else:o=typed_child(raw)
        if o is not None:d["child_receipt_status"]="TYPED_OBSERVED";d["child"]=o
        if mode=="NEUTRAL":
            need(d["podman_wait_exit"]==0 and not s["OOMKilled"] and o=={"status":"NEUTRAL_START_PASS","stage":"TERMINAL","checks":7})
            d["stage"]="TERMINAL_PASS"
            return {"status":"NEUTRAL_START_PASS","podman_observed_exit":0,"podman_observed_pid_zero":True}
        need(d["podman_wait_exit"]==0 and not s["OOMKilled"] and o is not None
             and o["status"]=="PUBLIC_12_CASES_PASSED" and o["child_stage"]=="TERMINAL_PASS"
             and o["child_reason"] is None and o["source_files_verified"]==37 and o["wheel_files_verified"]==27
             and o["expected_installed_files"]==o["verified_installed_files"] and o["distribution_count"]==26
             and o["pip_exit"]==0 and o["pytest_exit"]==0
             and o["collected"]==12 and o["passed"]==12 and o["skipped"]==0 and o["failed"]==0)
        d["stage"]="TERMINAL_PASS"
        return {**PASS,"container_id_sha256":__import__("hashlib").sha256(cid.encode()).hexdigest(),
                "podman_observed_exit":0,"podman_observed_pid_zero":True,"scope":"public_isolated_dev_only"}
    except Exception:
        # If already observed exited/PID0, preserve exact terminal; do not re-read.
        # Otherwise one bounded existing reconciliation route, only exact known ID.
        if d["closure"]!="EXITED_PID0":
            failure_stage=d["stage"];end=time.monotonic()+10
            try:
                s=route.inspect(cid,end)["State"]
                d["reconcile_initial_error_categories"]=inspect_error(s.get("Error"))
                if s["Running"] or (type(s.get("Pid"))is int and s["Pid"]>0):route.cmd(["kill",cid],end)
                s=route.inspect(cid,end)["State"];d["closure"]=terminal_state(s)
                d["state_error_categories"]=inspect_error(s.get("Error"))
                if d["closure"]=="EXITED_PID0" and type(s.get("ExitCode")) is int and 0<=s["ExitCode"]<=255:
                    d["podman_inspect_exit"]=s["ExitCode"]
            except Exception:d["closure"]="UNKNOWN"
            d["stage"]=failure_stage
        raise RuntimeError("CONTAINER_TERMINAL_HOLD" if d["closure"]=="EXITED_PID0" else "CONTAINER_CLOSURE_UNKNOWN")
# No image pull, source acquisition, test launch or reservation by importing.