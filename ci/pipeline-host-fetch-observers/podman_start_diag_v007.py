"""V006 inert Docker START diagnostic seam. No CLI; actual call requires separately approved future exact gate."""
import re,subprocess,tempfile,time
ERROR_CAP=4096
# Fixed allowlisted categories only. Matching a term is a reported symptom,
# not independently established root cause. Never emit raw text/path/exception.
PATTERNS=(
 ("CONMON_REPORTED",rb"conmon"),
 ("CRUN_REPORTED",rb"crun"),
 ("OCI_RUNTIME_CREATE",rb"oci runtime create failed|oci runtime error|runc create failed"),
 ("SHIM_TASK_CREATE",rb"failed to create (?:shim )?task|failed to start shim"),
 ("PERMISSION_DENIED",rb"permission denied"),
 ("OPERATION_NOT_PERMITTED",rb"operation not permitted"),
 ("READ_ONLY_FILESYSTEM",rb"read-only file system|read only file system"),
 ("MOUNT_REPORTED",rb"mount(?:ing)? .*?(?:failed|denied)|error mounting|invalid mount|mount source path"),
 ("MISSING_PATH_OR_EXECUTABLE",rb"no such file or directory|executable file not found"),
 ("EXEC_FORMAT",rb"exec format error"),
 ("CGROUP_REPORTED",rb"cgroup"),
 ("SECCOMP_REPORTED",rb"seccomp"),
 ("NAMESPACE_REPORTED",rb"(?:create|set|enter|join|unshare).*namespace|namespace.*(?:failed|denied)"),
 ("INIT_REPORTED",rb"docker-init|tini|init process"),
 ("RESOURCE_REPORTED",rb"resource temporarily unavailable|cannot allocate memory|no space left on device|too many open files"),
 ("DAEMON_CONNECT_REPORTED",rb"cannot connect to the docker daemon|error during connect|connection refused"),
 ("DAEMON_RESPONSE_REPORTED",rb"error response from daemon"),
 ("INVALID_ARGUMENT_REPORTED",rb"invalid argument|invalid option"),
 ("TMPFS_OPTION_REPORTED",rb"(?:invalid|unknown|unsupported) (?:tmpfs|mount) (?:option|flag)|tmpfs[^\r\n]{0,120}(?:invalid|unsupported|not supported)"),
 ("CONTAINER_STATE_REPORTED",rb"container .*?(?:is not running|already running|cannot be started)"))
def classify(raw):
    """Bounded bytes only. No substring/raw text leaves process."""
    if type(raw)is not bytes:return ["UNKNOWN"]
    if len(raw)>ERROR_CAP:return ["OVER_CAP"]
    if not raw:return ["EMPTY"]
    text=raw.lower()
    hits=[name for name,pattern in PATTERNS if re.search(pattern,text,flags=re.DOTALL)]
    return hits or ["UNCLASSIFIED_NONEMPTY"]
def inspect_error(value):
    """Exact independently observed State.Error field only; no new Docker read."""
    if type(value)is not str:return ["UNKNOWN"]
    try:return classify(value.encode("utf-8",errors="strict"))
    except UnicodeError:return ["UNKNOWN"]
def one_start(prefix,cid,deadline,diag,verb):
    """Replacement only for exact docker start of already observed created ID.
    Dict is bounded typed evidence, caller keeps original closure reconciliation.
    Caller acceptance remains rc0 and original <=32768 stdout/stderr cap."""
    if verb not in ("init","start"):raise RuntimeError("START_ADMISSION_HOLD")
    if type(cid)is not str or re.fullmatch(r"[0-9a-f]{64}",cid) is None:raise RuntimeError("START_ADMISSION_HOLD")
    remain=deadline-time.monotonic()
    diag.update(result="NOT_RETURNED",returncode=None,stdout_bytes=None,stderr_bytes=None,stderr_categories=["UNKNOWN"],output_cap_ok=None)
    if remain<=0:diag["result"]="DEADLINE_BEFORE_START";raise RuntimeError("START_DIAGNOSTIC_HOLD")
    with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
        try:
            p=subprocess.run(prefix+[verb,cid],stdout=out,stderr=err,timeout=remain,check=False)
            diag["returncode"]=p.returncode if type(p.returncode)is int and -(2**31)<=p.returncode<=2**31-1 else None
            diag["result"]="RETURNED_ZERO" if p.returncode==0 else "RETURNED_NONZERO"
        except subprocess.TimeoutExpired:diag["result"]="CLIENT_TIMEOUT"
        except OSError:diag["result"]="CLIENT_OS_ERROR"
        except Exception:diag["result"]="CLIENT_UNCLASSIFIED"
        finally:
            diag["stdout_bytes"]=out.tell();diag["stderr_bytes"]=err.tell()
            if diag["stderr_bytes"]>ERROR_CAP:diag["stderr_categories"]=["OVER_CAP"]
            else:
                err.seek(0);diag["stderr_categories"]=classify(err.read(ERROR_CAP+1))
        diag["output_cap_ok"]=diag["stdout_bytes"]<=32768 and diag["stderr_bytes"]<=32768
        if diag["result"]!="RETURNED_ZERO" or not diag["output_cap_ok"]:raise RuntimeError("START_DIAGNOSTIC_HOLD")
    return True
# No execution on import. No Docker invocation from this source-only task.