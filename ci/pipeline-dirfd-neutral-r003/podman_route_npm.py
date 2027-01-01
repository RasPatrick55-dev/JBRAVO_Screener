"""Podman4.9.3 rootful local disposable-runner adapter. Inert source only."""
import hashlib,json,math,os,pathlib,re,stat,subprocess,tempfile,time
from sudo_verify_v010 import verify_sudo
from podman_start_diag_v007 import classify,ERROR_CAP
from seccomp_upstream_v015 import stage,readback,verify_spec,PROFILE_COMMIT,EXPECTED_POLICY_SHA
IMAGE="docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
CONFIG="979e616872f487315bfcbf0363702aec93e81d3caa74ffd134082fa0e0631c68"
STOCK_PROFILE="/usr/share/containers/seccomp.json" # not relied on, no fallback
BINARIES=(("/usr/bin/podman","podman"),("/usr/bin/crun","crun"),("/usr/bin/conmon","conmon"),("/usr/bin/catatonit","catatonit"),("/usr/bin/sudo","sudo"))
def need(v):
    if not v:raise RuntimeError("PODMAN_QUALIFICATION_HOLD")
def remaining_ns(deadline):
    return int((deadline-time.monotonic())*1_000_000_000)
def command(args,deadline,cap=32768,diag=None):
    remain=deadline-time.monotonic()
    if diag is None:
        # Original behavior for other unchanged call sites.
        need(remain>0)
        with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
            p=subprocess.run(args,stdout=out,stderr=err,timeout=remain,check=False)
            need(out.tell()<=cap and err.tell()<=cap and p.returncode==0)
            out.seek(0);return out.read(cap+1)
    diag.update(result="NOT_RETURNED",returncode=None,stdout_bytes=None,stderr_bytes=None,
                stderr_categories=["UNKNOWN"],output_cap=cap,output_cap_ok=None,
                remaining_before_ns=int(remain*1_000_000_000),elapsed_ns=None,remaining_after_ns=None)
    origin=time.monotonic_ns()
    try:
        if remain<=0:
            diag["result"]="DEADLINE_BEFORE_COMMAND";raise RuntimeError("PODMAN_COMMAND_HOLD")
        diag["result"]="TEMPFILE_SETUP"
        with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
            diag["result"]="SUBPROCESS_ATTEMPTED"
            try:
                p=subprocess.run(args,stdout=out,stderr=err,timeout=remain,check=False)
                diag["returncode"]=p.returncode if type(p.returncode)is int and -(2**31)<=p.returncode<=2**31-1 else None
                diag["result"]="RETURNED_ZERO" if p.returncode==0 else "RETURNED_NONZERO"
            except subprocess.TimeoutExpired:diag["result"]="CLIENT_TIMEOUT"
            except OSError:diag["result"]="CLIENT_OS_ERROR"
            except Exception:diag["result"]="CLIENT_UNCLASSIFIED"
            finally:
                diag["stdout_bytes"]=out.tell();diag["stderr_bytes"]=err.tell()
                diag["output_cap_ok"]=diag["stdout_bytes"]<=cap and diag["stderr_bytes"]<=cap
                if diag["stderr_bytes"]>ERROR_CAP:diag["stderr_categories"]=["OVER_CAP"]
                else:
                    err.seek(0);diag["stderr_categories"]=classify(err.read(ERROR_CAP+1))
            need(diag["result"]=="RETURNED_ZERO" and diag["output_cap_ok"] is True)
            out.seek(0);return out.read(cap+1)
    finally:
        diag["elapsed_ns"]=time.monotonic_ns()-origin
        diag["remaining_after_ns"]=remaining_ns(deadline)
def pin(path,cap=64*1024*1024):
    need(os.path.realpath(path)==path)
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        s=os.fstat(fd)
        need(stat.S_ISREG(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022 and 0<s.st_size<=cap)
        h=hashlib.sha256();n=0
        while True:
            b=os.read(fd,65536)
            if not b:break
            n+=len(b);need(n<=cap);h.update(b)
        t=os.fstat(fd);need((s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns)==(t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns) and n==s.st_size)
        return {"bytes":n,"sha256":h.hexdigest()}
    finally:os.close(fd)
class Route:
    """Construct only within actual current owner-approved fresh public Ubuntu VM."""
    def __init__(self,wd,deadline,state,profile_raw):
        def mark(step,tool=None):state["podman_preflight_step"]={"step":step,"tool":tool}
        mark("RUNNER_IDENTITY")
        need(os.geteuid()!=0 and os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux")
        mark("ISOLATED_ENGINE_ROOT")
        self.root=pathlib.Path(wd)/"podman-private"
        need(not self.root.exists());self.root.mkdir(mode=0o700)
        # Stock public runner trust explicitly adopted externally. Dpkg verification
        # is installed-image consistency, not independent signed binary provenance.
        facts={};state["podman_toolchain"]=facts
        for path,pkg in BINARIES:
            mark("TOOL_BINARY_PIN",pkg)
            rec=pin(path)
            mark("TOOL_PACKAGE_OWNER",pkg)
            need(command(["/usr/bin/dpkg-query","-S",path],deadline,4096).decode().strip()==pkg+": "+path)
            mark("TOOL_PACKAGE_VERSION",pkg)
            ver=command(["/usr/bin/dpkg-query","-W","-f=${Version}",pkg],deadline,4096).decode().strip()
            need(re.fullmatch(r"[A-Za-z0-9.+:~_-]{1,120}",ver) is not None)
            mark("TOOL_PACKAGE_VERIFY",pkg)
            if pkg=="sudo":verify_sudo(deadline,state,rec)
            else:need(command(["/usr/bin/dpkg","-V",pkg],deadline,8192)==b"")
            facts[pkg]={**rec,"version":ver}
        mark("SECCOMP_UPSTREAM_PROFILE_STAGE","seccomp_profile")
        # Disjoint private sibling, not an ancestor of runroot used by
        # Podman makeAccessible; no privileged profile write.
        profile_root=pathlib.Path(wd)/"seccomp-profile-private"
        need(not profile_root.exists());profile_root.mkdir(mode=0o700)
        self.profile,self.profile_identity,rec,self.expected_policy=stage(profile_root,profile_raw)
        facts["seccomp_profile"]={**rec,"source_commit":PROFILE_COMMIT,"scope":"EXPLICIT_UPSTREAM_FIXED","expected_oci_policy_sha256":EXPECTED_POLICY_SHA}
        state["podman_toolchain"]=facts;self.facts=facts
        mark("ISOLATED_STORAGE_SETUP")
        self.home=self.root/"home";self.graph=self.root/"graph";self.runroot=self.root/"run"
        self.tmp=self.root/"tmp";self.hooks=self.root/"hooks";self.volumes=self.root/"volumes"
        self.auth=self.root/"auth.json";self.auth.write_bytes(b'{"auths":{}}');self.auth.chmod(0o400)
        self.sudo=["/usr/bin/sudo","-n","/usr/bin/env","-i","PATH=/usr/bin:/bin","LANG=C","HOME="+str(self.home),"TMPDIR="+str(self.tmp),"REGISTRY_AUTH_FILE="+str(self.auth)]
        command(self.sudo+["/usr/bin/install","-d","-m","0700",*[str(p) for p in (self.home,self.graph,self.runroot,self.tmp,self.hooks,self.volumes)]],deadline)
        # Local daemonless rootful route only, no socket, no host config override,
        # no default storage or hooks, no alternate OCI runtime.
        self.prefix=self.sudo+["/usr/bin/podman","--remote=false","--runtime=/usr/bin/crun","--conmon=/usr/bin/conmon",
              "--cgroup-manager=systemd","--storage-driver=overlay","--root="+str(self.graph),"--runroot="+str(self.runroot),
              "--tmpdir="+str(self.tmp),"--volumepath="+str(self.volumes),"--hooks-dir="+str(self.hooks)]
        mark("PODMAN_INFO_COMMAND")
        # Fixed command only. Reuse existing typed command/recheck seam.
        # No raw stdout/stderr, path, exception or arbitrary host info in receipt.
        d={"invocation":{},"json_status":"NOT_ATTEMPTED"}
        state["podman_info_diagnostic"]=d
        raw=self.cmd(["info","--format","json"],deadline,65536,d["invocation"])
        mark("PODMAN_INFO_JSON_PARSE")
        d["json_status"]="ATTEMPTED"
        class DuplicateKey(ValueError):pass
        def unique(pairs):
            out={}
            for k,v in pairs:
                if k in out:raise DuplicateKey()
                out[k]=v
            return out
        def invalid_constant(value):raise ValueError()
        def finite_float(value):
            result=float(value)
            if not math.isfinite(result):raise ValueError()
            return result
        try:o=json.loads(raw,object_pairs_hook=unique,parse_constant=invalid_constant,parse_float=finite_float)
        except DuplicateKey:
            d["json_status"]="DUPLICATE_KEY";raise RuntimeError("PODMAN_INFO_JSON_HOLD")
        except (ValueError,UnicodeError,RecursionError):
            d["json_status"]="INVALID_JSON";raise RuntimeError("PODMAN_INFO_JSON_HOLD")
        if type(o)is not dict or any(type(o.get(k))is not dict for k in ("host","store","version")):
            d["json_status"]="INVALID_REQUIRED_OBJECTS";raise RuntimeError("PODMAN_INFO_JSON_HOLD")
        d["json_status"]="REQUIRED_OBJECTS_PRESENT"
        h=o["host"];s=o["store"]
        mark("PODMAN_INFO_VERSION_OS")
        need(o["version"]["Version"]=="4.9.3" and h["os"]=="linux" and h["arch"]=="amd64")
        mark("PODMAN_INFO_LOCAL_ROOTFUL")
        need(h["security"]["rootless"] is False and h["serviceIsRemote"] is False)
        mark("PODMAN_INFO_SECCOMP")
        need(h["security"]["seccompEnabled"] is True)
        # The engine default path is not the independently explicit override.
        mark("PODMAN_INFO_CGROUP")
        need(h["cgroupManager"]=="systemd" and h["cgroupVersion"]=="v2")
        mark("PODMAN_INFO_OCI_RUNTIME")
        # Podman v4.9.3 runtime.go absolute runtime path is passed as both
        # name and sole path; RuntimeInfo reports the stored values.
        # Unknown/absent info (including upstream RuntimeInfo error) HOLDs.
        def field(v,expected,alternate=None):
            if v is None:return "MISSING"
            if type(v)is not str:return "INVALID_TYPE"
            if v==expected:return "EXPECTED"
            if alternate is not None and v==alternate:return "LEGACY_BARE_NAME"
            return "OTHER"
        runtime=h.get("ociRuntime");conmon=h.get("conmon")
        info={"oci_runtime_object":type(runtime)is dict,"conmon_object":type(conmon)is dict}
        state["podman_info_observations"]=info
        runtime=runtime if type(runtime)is dict else {}
        conmon=conmon if type(conmon)is dict else {}
        info["runtime_name"]=field(runtime.get("name"),"/usr/bin/crun","crun")
        info["runtime_path"]=field(runtime.get("path"),"/usr/bin/crun","crun")
        info["conmon_path"]=field(conmon.get("path"),"/usr/bin/conmon")
        info["store_graph_root"]=field(s.get("graphRoot"),str(self.graph))
        info["store_run_root"]=field(s.get("runRoot"),str(self.runroot))
        info["store_driver"]=field(s.get("graphDriverName"),"overlay")
        need(info["runtime_name"]==info["runtime_path"]=="EXPECTED")
        mark("PODMAN_INFO_CONMON")
        need(info["conmon_path"]=="EXPECTED")
        mark("PODMAN_INFO_STORE")
        need(info["store_graph_root"]==info["store_run_root"]==info["store_driver"]=="EXPECTED")
        info["transient_store"]=s.get("transientStore") if type(s.get("transientStore"))is bool else None
        need(type(info["transient_store"])is bool)
        self.transient_store=info["transient_store"]
        mark("PREFLIGHT_COMPLETE")
        state["podman_preflight"]="LOCAL_ROOTFUL_CRUN_CONMON_SECCOMP_CGROUPV2"
    def recheck(self,diag=None,deadline=None):
        def verify(role,fn):
            if diag is None:
                need(fn());return
            obs={"result":"ATTEMPTED","remaining_before_ns":remaining_ns(deadline)}
            diag[role]=obs;start=time.monotonic_ns()
            try:
                ok=fn()
                obs["result"]="PASS" if ok else "HASH_OR_SIZE_MISMATCH"
                need(ok)
            except OSError as e:
                obs["result"]="PIN_OS_ERROR";obs["errno"]=e.errno if type(e.errno)is int and 0<=e.errno<=4096 else None
                raise
            except RuntimeError:
                if obs["result"]=="ATTEMPTED":obs["result"]="PIN_REFUSED"
                raise
            except Exception:
                obs["result"]="PIN_UNCLASSIFIED";raise
            finally:
                obs["elapsed_ns"]=time.monotonic_ns()-start
                obs["remaining_after_ns"]=remaining_ns(deadline)
        for path,pkg in BINARIES:
            verify(pkg,lambda:pin(path)=={k:self.facts[pkg][k] for k in ("bytes","sha256")})
        def profile():
            detail=None
            if diag is not None:
                detail={};diag["seccomp_profile"]["readback"]=detail
            _,profile_pin=readback(self.profile,self.profile_identity,detail)
            return profile_pin=={k:self.facts["seccomp_profile"][k] for k in ("bytes","sha256")}
        verify("seccomp_profile",profile)
    def cmd(self,args,deadline,cap=32768,diag=None):
        if diag is None:
            self.recheck()
            if args[0] in ("pull","create"):self.admission_guard(deadline,5)
            return command(self.prefix+args,deadline,cap)
        diag["stage"]="RECHECK";diag["recheck"]={}
        self.recheck(diag["recheck"],deadline)
        if args[0] in ("pull","create"):
            diag["stage"]="ADMISSION_RECHECK";diag["admission"]="ATTEMPTED"
            try:self.admission_guard(deadline,5)
            except RuntimeError:diag["admission"]="REFUSED";raise
            except Exception:diag["admission"]="UNCLASSIFIED";raise
            diag["admission"]="PASS"
        diag["stage"]="COMMAND";diag["command"]={}
        result=command(self.prefix+args,deadline,cap,diag["command"])
        diag["stage"]="RETURNED"
        return result
    def pull(self,deadline,diag):
        self.cmd(["pull","--platform=linux/amd64","--tls-verify=true","--authfile="+str(self.auth),"docker://"+IMAGE],deadline,32768,diag)
    def verify_image(self,deadline):
        v=json.loads(self.cmd(["image","inspect",IMAGE],deadline,65536))
        need(type(v)is list and len(v)==1)
        x=v[0]
        need(x["Id"]==CONFIG and x["Digest"]==IMAGE.split("@")[1] and IMAGE in x["RepoDigests"] and x["Os"]=="linux" and x["Architecture"]=="amd64")
    def create_args(self,name,source,wheels,review_dir,scope_sha,mode):
        need(mode=="FUNCTIONAL" and re.fullmatch(r"jbravo-npm-neutral-[a-f0-9]{32}",name) is not None and re.fullmatch(r"[a-f0-9]{64}",scope_sha) is not None)
        p=pathlib.PurePosixPath(review_dir);need(p.is_absolute() and "," not in str(p) and ".." not in p.parts)
        tail=["/usr/bin/env","-i","HOME=/tmp","TMPDIR=/tmp","PATH=/usr/local/bin:/usr/bin:/bin","LANG=C",
              "/usr/local/bin/python","-I","-B","-S","/review/neutral_entry.py",scope_sha]
        args=["create","--name",name,"--pull=never","--platform=linux/amd64","--network=none",
              "--user=65532:65532","--userns=host","--cap-drop=ALL","--security-opt=no-new-privileges",
              "--security-opt=seccomp="+self.profile,"--read-only","--read-only-tmpfs=false",
              "--pids-limit=32","--memory=256m","--cpus=1","--ipc=private","--pid=private","--uts=private",
              "--cgroupns=private","--cgroups=enabled","--init","--init-path=/usr/bin/catatonit",
              "--http-proxy=false","--env-host=false","--systemd=false","--sdnotify=ignore","--image-volume=ignore",
              "--no-hosts","--no-healthcheck","--restart=no","--log-driver=k8s-file","--log-opt=max-size=1mb",
              "--timeout=90","--tmpfs=/work:rw,nosuid,nodev,noexec,size=64m,mode=0700,uid=65532,gid=65532",
              "--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=16m,mode=1777","--workdir=/review",
              "--mount",f"type=bind,src={p},dst=/review,ro=true,bind-propagation=private"]
        return args+["--entrypoint","/usr/bin/env",IMAGE,*tail[1:]],tail
    def inspect(self,cid,deadline,diag=None):
        if diag is None:
            x=json.loads(self.cmd(["container","inspect",cid],deadline,65536))
            need(type(x)is list and len(x)==1 and x[0]["Id"]==cid);return x[0]
        diag.update(stage="ENTERED",remaining_before_ns=remaining_ns(deadline),remaining_after_ns=None)
        origin=time.monotonic_ns()
        try:
            diag["invocation"]={}
            raw=self.cmd(["container","inspect",cid],deadline,65536,diag["invocation"])
            diag["stage"]="JSON_PARSE";diag["bytes"]=len(raw);diag["sha256"]=hashlib.sha256(raw).hexdigest()
            try:x=json.loads(raw)
            except (ValueError,UnicodeError):
                diag["stage"]="JSON_REFUSED";raise
            diag["stage"]="CARDINALITY"
            diag["shape"]="SINGLE_OBJECT" if type(x)is list and len(x)==1 and type(x[0])is dict else "OTHER"
            need(diag["shape"]=="SINGLE_OBJECT")
            diag["stage"]="IDENTITY"
            diag["id_match"]=x[0].get("Id")==cid
            need(diag["id_match"])
            diag["stage"]="COMPLETE"
            return x[0]
        finally:
            diag["elapsed_ns"]=time.monotonic_ns()-origin
            diag["remaining_after_ns"]=remaining_ns(deadline)
    def verify_policy(self,actual):
        return verify_spec(actual,self.expected_policy)
    def static_dir(self,cid):
        need(re.fullmatch(r"[0-9a-f]{64}",cid) is not None)
        return self.graph/"overlay-containers"/cid/"userdata"
    def run_dir(self,cid):
        need(re.fullmatch(r"[0-9a-f]{64}",cid) is not None)
        return self.runroot/"overlay-containers"/cid/"userdata"
    def bundle(self,cid):
        return self.run_dir(cid) if self.transient_store else self.static_dir(cid)
    def spec(self,x,cid,deadline,observation):
        # Exact source-derived config path, graph or runroot according to
        # verified current Podman store.transientStore; no arbitrary read.
        observation["entry"]="ENTERED";observation["bundle_resolution"]="ATTEMPTED"
        p=str(self.bundle(cid)/"config.json")
        observation["bundle_resolution"]="RESOLVED"
        v=x.get("OCIConfigPath")
        observation["path"]="EXPECTED" if v==p else ("MISSING" if v is None else "OTHER")
        observation["bundle"]="RUNROOT" if self.transient_store else "GRAPHROOT"
        need(v==p)
        observation["read"]="ATTEMPTED"
        code="import os,stat,sys;p=sys.argv[1];assert os.path.realpath(p)==p;fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW);s=os.fstat(fd);assert stat.S_ISREG(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022 and 0<s.st_size<=131072;f=os.fdopen(fd,'rb');b=f.read(131073);t=os.fstat(f.fileno());n=os.lstat(p);identity=lambda z:(z.st_dev,z.st_ino,z.st_uid,z.st_mode,z.st_size,z.st_mtime_ns,z.st_ctime_ns);assert len(b)==s.st_size and identity(s)==identity(t)==identity(n);sys.stdout.buffer.write(b)"
        observation["read_command"]={}
        raw=command(self.sudo+["/usr/bin/python3","-I","-B","-S","-c",code,p],deadline,131072,observation["read_command"])
        observation["read"]="RETURNED"
        observation["bytes"]=len(raw)
        observation["sha256"]=hashlib.sha256(raw).hexdigest()
        def unique(pairs):
            o={}
            for k,v in pairs:
                need(k not in o);o[k]=v
            return o
        observation["parse"]="ATTEMPTED"
        try:o=json.loads(raw,object_pairs_hook=unique)
        except (ValueError,UnicodeError):observation["parse"]="JSON_REFUSED";raise
        except RuntimeError:observation["parse"]="DUPLICATE_KEY";raise
        observation["parse"]="OBJECT" if type(o)is dict else "OTHER"
        need(type(o)is dict)
        return o
