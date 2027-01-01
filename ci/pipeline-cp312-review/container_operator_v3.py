"""Future one-container operator seam, inert until independently accepted scope.
No CLI, no actual invocation or automatic retries. Root gate remains UNSET."""
import json,os,re,subprocess,tempfile,time
from ci_execution_seam_v3 import docker_create_argv,IMAGE,need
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
def run_one(name,source,wheels,review_dir,scope_sha,deadline):
    """Only after independently verified immutable image, source, all27
    static+security gate, reviewed runtime and genuine external owner reservation.
    Future actual whole-job watchdog external to this code required."""
    need(deadline-time.monotonic()>=435)
    argv=docker_create_argv(name,source,wheels,review_dir,scope_sha)
    # Small retained log driver cap, no unbounded live stream to public output.
    argv[2:2]=["--log-driver","local","--log-opt","max-size=1m","--log-opt","max-file=1"]
    cid=command(argv,deadline).decode("ascii").strip()
    need(re.fullmatch(r"[0-9a-f]{64}",cid) is not None)
    expected={(source,"/source"),(wheels,"/wheels"),(review_dir,"/review")}
    check_before(inspect(cid,deadline),cid,name,expected)
    started=False
    try:
        command(["docker","start",cid],deadline);started=True
        rc=command(["docker","wait",cid],deadline).decode("ascii").strip()
        x=inspect(cid,deadline);s=x["State"]
        need(rc=="0" and s["ExitCode"]==0 and not s["Running"] and not s["Restarting"]
             and s["Pid"]==0 and s["Status"]=="exited" and not s["OOMKilled"])
        raw=command(["docker","logs","--tail","4",cid],deadline,4096)
        need(json.loads(raw)==PASS)
        return {**PASS,"container_id_sha256":__import__("hashlib").sha256(cid.encode()).hexdigest(),
                "docker_observed_exit":0,"docker_observed_pid_zero":True,"scope":"public_isolated_dev_only"}
    except Exception:
        # Bounded terminal reconciliation ONLY for exact known created container.
        # If timeout/start ambiguity occurs, inspect and kill once only if this exact
        # container is running; no retry of test or cleanup of unknown residue.
        end=time.monotonic()+10
        try:
            s=inspect(cid,end)["State"]
            if s["Running"]:command(["docker","kill",cid],end)
            s=inspect(cid,end)["State"]
            terminal=(not s["Running"] and not s["Restarting"] and s["Pid"]==0)
        except Exception:terminal=False
        raise RuntimeError("CONTAINER_TERMINAL_HOLD" if terminal else "CONTAINER_CLOSURE_UNKNOWN")
# No image pull, source acquisition, test launch or reservation by importing.