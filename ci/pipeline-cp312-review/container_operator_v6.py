"""Future one-container operator seam, inert until independently accepted scope.
No CLI, no actual invocation or automatic retries. Root gate remains UNSET."""
import json,os,re,subprocess,tempfile,time
from ci_execution_seam_v3 import docker_create_argv,IMAGE,need
from container_start_diag_v006 import one_start,inspect_error
CONFIG="sha256:979e616872f487315bfcbf0363702aec93e81d3caa74ffd134082fa0e0631c68"
PASS={"status":"PUBLIC_12_CASES_PASSED","collected":12,"passed":12,"skipped":0,"failed":0,"production_parity":False}
def command(args,deadline,cap=32768):
    remain=deadline-time.monotonic();need(remain>0)
    # Docker bounded small command output files not raw workflow logs. No secrets
    # from child env; inherited local daemon capability only on disposable runner.
    with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
        p=subprocess.run(args,stdout=out,stderr=err,timeout=remain,check=False)
        need(out.tell()<=cap and err.tell()<=cap and p.returncode==0)
        out.seek(0);return out.read(cap+1)
def inspect(cid,deadline):
    x=json.loads(command(["docker","inspect",cid],deadline,65536))
    need(type(x)is list and len(x)==1 and x[0]["Id"]==cid)
    return x[0]
def check_before(x,cid,name,expected_mounts):
    h=x["HostConfig"];c=x["Config"];s=x["State"]
    need(x["Id"]==cid and x["Name"]=="/"+name and x["Image"]==CONFIG)
    need(h["NetworkMode"]=="none" and not h["Privileged"] and h["ReadonlyRootfs"]
         and h["PidMode"] not in ("host",) and h["IpcMode"]=="private")
    need(c["User"]=="65534:65534" and h["CapDrop"]==["ALL"] and not h.get("CapAdd")
         and "no-new-privileges" in " ".join(h["SecurityOpt"])
         and all(v.lower().replace(":","=")!="seccomp=unconfined" for v in h["SecurityOpt"])
         and h["PidsLimit"]==64 and h["Memory"]==2147483648 and h["NanoCpus"]==2000000000)
    need(not h.get("Devices") and not h.get("DeviceRequests") and not h.get("PortBindings"))
    need(h.get("Tmpfs")=={"/tmp":"rw,nosuid,nodev,exec,size=1g,mode=1777"})
    need(all(m["Type"]=="bind" or (m["Type"]=="tmpfs" and m["Destination"]=="/tmp") for m in x["Mounts"]))
    mounts={(m["Source"],m["Destination"],m["RW"],m["Type"]) for m in x["Mounts"] if m["Type"]=="bind"}
    need(mounts=={(s,d,False,"bind") for s,d in expected_mounts})
    need(not s["Running"] and s["Status"]=="created" and s["Pid"]==0)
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
def run_one(name,source,wheels,review_dir,scope_sha,deadline,state,mode):
    """Only after independently verified immutable image, source, all27
    static+security gate, reviewed runtime and genuine external owner reservation."""
    need(mode in ("NEUTRAL","APPLICATION"))
    key="neutral_container" if mode=="NEUTRAL" else "container"
    state[key]={"stage":"CREATE_ADMISSION","created":None,"start_returned":None,
                       "docker_wait_exit":None,"docker_inspect_exit":None,"closure":"UNKNOWN",
                       "child_receipt_status":"NOT_OBSERVED","child":None,"start_cli":None,"state_error_categories":["UNKNOWN"],"reconcile_initial_error_categories":None}
    d=state[key]
    need(deadline-time.monotonic()>=(15 if mode=="NEUTRAL" else 435))
    argv=docker_create_argv(name,source,wheels,review_dir,scope_sha)
    argv[2:2]=["--log-driver","local","--log-opt","max-size=1m","--log-opt","max-file=1"]
    d["stage"]="CREATE"
    cid=command(argv,deadline).decode("ascii").strip()
    need(re.fullmatch(r"[0-9a-f]{64}",cid) is not None)
    d["created"]=True
    expected={(source,"/source"),(wheels,"/wheels"),(review_dir,"/review")}
    d["stage"]="INSPECT_PRESTART"
    observed=inspect(cid,deadline);d["closure"]=terminal_state(observed["State"])
    d["state_error_categories"]=inspect_error(observed["State"].get("Error"))
    check_before(observed,cid,name,expected)
    try:
        d["stage"]="START";d["closure"]="UNKNOWN"
        d["start_cli"]={};one_start(cid,deadline,d["start_cli"]);d["start_returned"]=True
        d["stage"]="WAIT"
        rc=command(["docker","wait",cid],deadline).decode("ascii").strip()
        if re.fullmatch(r"[0-9]{1,3}",rc) and int(rc)<=255:d["docker_wait_exit"]=int(rc)
        d["stage"]="INSPECT_TERMINAL"
        x=inspect(cid,deadline);s=x["State"];d["closure"]=terminal_state(s)
        d["state_error_categories"]=inspect_error(s.get("Error"))
        if type(s.get("ExitCode")) is int and 0<=s["ExitCode"]<=255:d["docker_inspect_exit"]=s["ExitCode"]
        need(d["closure"]=="EXITED_PID0" and d["docker_wait_exit"] is not None and d["docker_wait_exit"]==d["docker_inspect_exit"])
        # Nonzero is still a known exited terminal. Preserve its typed receipt
        # before refusing success; no extra log fetch for unknown closure.
        d["stage"]="CHILD_RECEIPT"
        d["child_receipt_status"]="UNKNOWN"
        raw=command(["docker","logs","--tail","4",cid],deadline,4096)
        if mode=="NEUTRAL":
            try:o=json.loads(raw)
            except Exception:o=None
            if not (type(o)is dict and set(o)=={"status","stage","checks"} and o["status"] in ("NEUTRAL_START_PASS","NEUTRAL_START_HOLD") and o["stage"] in ("SCOPE","IDENTITY","CAP_SECCOMP","NETWORK","MOUNTS","SECRETLESS","TMPFS","TERMINAL") and type(o["checks"])is int and 0<=o["checks"]<=7):o=None
        else:o=typed_child(raw)
        if o is not None:d["child_receipt_status"]="TYPED_OBSERVED";d["child"]=o
        if mode=="NEUTRAL":
            need(d["docker_wait_exit"]==0 and not s["OOMKilled"] and o=={"status":"NEUTRAL_START_PASS","stage":"TERMINAL","checks":7})
            d["stage"]="TERMINAL_PASS"
            return {"status":"NEUTRAL_START_PASS","docker_observed_exit":0,"docker_observed_pid_zero":True}
        need(d["docker_wait_exit"]==0 and not s["OOMKilled"] and o is not None
             and o["status"]=="PUBLIC_12_CASES_PASSED" and o["child_stage"]=="TERMINAL_PASS"
             and o["child_reason"] is None and o["source_files_verified"]==37 and o["wheel_files_verified"]==27
             and o["expected_installed_files"]==o["verified_installed_files"] and o["distribution_count"]==26
             and o["pip_exit"]==0 and o["pytest_exit"]==0
             and o["collected"]==12 and o["passed"]==12 and o["skipped"]==0 and o["failed"]==0)
        d["stage"]="TERMINAL_PASS"
        return {**PASS,"container_id_sha256":__import__("hashlib").sha256(cid.encode()).hexdigest(),
                "docker_observed_exit":0,"docker_observed_pid_zero":True,"scope":"public_isolated_dev_only"}
    except Exception:
        # If already observed exited/PID0, preserve exact terminal; do not re-read.
        # Otherwise one bounded existing reconciliation route, only exact known ID.
        if d["closure"]!="EXITED_PID0":
            failure_stage=d["stage"];end=time.monotonic()+10
            try:
                s=inspect(cid,end)["State"]
                d["reconcile_initial_error_categories"]=inspect_error(s.get("Error"))
                if s["Running"]:command(["docker","kill",cid],end)
                s=inspect(cid,end)["State"];d["closure"]=terminal_state(s)
                d["state_error_categories"]=inspect_error(s.get("Error"))
                if d["closure"]=="EXITED_PID0" and type(s.get("ExitCode")) is int and 0<=s["ExitCode"]<=255:
                    d["docker_inspect_exit"]=s["ExitCode"]
            except Exception:d["closure"]="UNKNOWN"
            d["stage"]=failure_stage
        raise RuntimeError("CONTAINER_TERMINAL_HOLD" if d["closure"]=="EXITED_PID0" else "CONTAINER_CLOSURE_UNKNOWN")
# No image pull, source acquisition, test launch or reservation by importing.