"""Podman4.9.3 rootful local disposable-runner adapter. Inert source only."""
import hashlib,json,math,os,pathlib,re,stat,subprocess,tempfile,time
from root_command import command
from native_host_bound import preflight as host_preflight
from root_preflight import owned_read,manifest_parse
from seccomp_upstream_v015 import project,readback,verify_spec,PROFILE_COMMIT,EXPECTED_POLICY_SHA
IMAGE="docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
CONFIG="979e616872f487315bfcbf0363702aec93e81d3caa74ffd134082fa0e0631c68"
STOCK_PROFILE="/usr/share/containers/seccomp.json" # not relied on, no fallback
BINARIES=(("/usr/bin/podman","podman"),("/usr/bin/crun","crun"),("/usr/bin/conmon","conmon"),("/usr/bin/catatonit","catatonit"))
def need(v):
    if not v:raise RuntimeError("PODMAN_QUALIFICATION_HOLD")
def remaining_ns(deadline):
    return int((deadline-time.monotonic())*1_000_000_000)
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
def private_rel(wd,path):
    root=pathlib.PurePosixPath(wd);p=pathlib.PurePosixPath(path)
    need(re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}",str(root)) and str(root)==str(wd) and str(p)==str(path) and p.is_relative_to(root))
    rel=p.relative_to(root).parts
    need(rel and all(re.fullmatch(r"[A-Za-z0-9_.-]+",x) and x not in (".","..") for x in rel))
    return rel
def private_read(wd,root_identity,path,cap):
    rel=private_rel(wd,path);need(os.path.realpath(wd)==str(wd))
    t=os.lstat("/tmp");need(stat.S_ISDIR(t.st_mode) and t.st_uid==t.st_gid==0 and stat.S_IMODE(t.st_mode)==0o1777)
    flags=os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC
    fd=os.open(wd,flags)
    def dkey(z):return (z.st_dev,z.st_ino,z.st_uid,z.st_gid)
    def fkey(z):return (z.st_dev,z.st_ino,z.st_uid,z.st_gid,z.st_mode,z.st_nlink,z.st_size,z.st_mtime_ns,z.st_ctime_ns)
    try:
        r=os.fstat(fd);need(dkey(r)==root_identity==dkey(os.lstat(wd)) and stat.S_IMODE(r.st_mode) in (0o700,0o711))
        for name in rel[:-1]:
            n=os.open(name,flags,dir_fd=fd)
            try:
                x=os.fstat(n);need(stat.S_ISDIR(x.st_mode) and x.st_uid==0 and not x.st_mode&0o022 and dkey(x)==dkey(os.stat(name,dir_fd=fd,follow_symlinks=False)))
            except BaseException:os.close(n);raise
            os.close(fd);fd=n
        a=os.stat(rel[-1],dir_fd=fd,follow_symlinks=False);need(stat.S_ISREG(a.st_mode) and a.st_uid==0 and not a.st_mode&0o022 and a.st_nlink==1 and 0<a.st_size<=cap)
        readfd=os.open(rel[-1],os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=fd)
        try:
            b=os.fstat(readfd);need(fkey(a)==fkey(b));out=bytearray()
            while True:
                x=os.read(readfd,min(4096,cap-len(out)+1))
                if not x:break
                out.extend(x);need(len(out)<=cap)
            need(len(out)==a.st_size and fkey(a)==fkey(os.fstat(readfd))==fkey(os.stat(rel[-1],dir_fd=fd,follow_symlinks=False)) and dkey(os.lstat(wd))==root_identity)
            return bytes(out)
        finally:os.close(readfd)
    finally:os.close(fd)
def stage_profile(root,raw,guard):
    expected=project(raw);path=root/"seccomp-upstream-v0.57.4.json"
    guard("PROFILE_FILE_CREATE");fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o400)
    try:
        guard("PROFILE_FILE_CREATE_POST");off=0
        while off<len(raw):
            guard("PROFILE_FILE_WRITE");n=os.write(fd,raw[off:]);need(0<n<=len(raw)-off);off+=n;guard("PROFILE_FILE_WRITE_POST")
        guard("PROFILE_FILE_CHMOD");os.fchmod(fd,0o400);guard("PROFILE_FILE_CHMOD_POST")
        guard("PROFILE_FILE_FSYNC");os.fsync(fd);guard("PROFILE_FILE_FSYNC_POST")
    finally:os.close(fd)
    guard("PROFILE_READBACK");identity,pin=readback(path);guard("PROFILE_READBACK_POST")
    return str(path),identity,pin,expected
ACTUAL_SEAL=None
class RootRoute:
    """Construct only within actual current owner-approved fresh public Ubuntu VM."""
    def __init__(self,wd,deadline,state,profile_raw,scope,expected_namespace,observer_guard,observer):
        def mark(step,tool=None):state["podman_preflight_step"]={"step":step,"tool":tool}
        mark("RUNNER_IDENTITY")
        need(ACTUAL_SEAL is not None and scope==ACTUAL_SEAL and os.geteuid()==0 and os.getegid()==0)
        self.scope=scope;self.expected_namespace=expected_namespace;self.observer=observer;host_preflight(scope,expected_namespace)
        deadline_ns=int(deadline*10**9)
        def stage_guard(step):
            observer_guard(step,deadline_ns,10**9);need(time.monotonic_ns()+10**9<=deadline_ns)
        need(re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}",str(wd)) is not None and os.path.realpath(wd)==str(wd))
        st=os.lstat(wd);need(stat.S_ISDIR(st.st_mode) and st.st_uid==st.st_gid==0 and stat.S_IMODE(st.st_mode)==0o700)
        self.wd=wd;self.wd_identity=(st.st_dev,st.st_ino,st.st_uid,st.st_gid)
        self.observer.bind_engine(str(wd),scope,deadline_ns)
        mark("ISOLATED_ENGINE_ROOT")
        self.root=pathlib.Path(wd)/"podman-private"
        need(not self.root.exists());stage_guard("ENGINE_ROOT_MKDIR");self.root.mkdir(mode=0o700);stage_guard("ENGINE_ROOT_MKDIR_POST")
        # Stock public runner trust explicitly adopted externally. Dpkg verification
        # is installed-image consistency, not independent signed binary provenance.
        facts={};state["podman_toolchain"]=facts
        for path,pkg in BINARIES:
            mark("TOOL_BINARY_PIN",pkg);stage_guard("ENGINE_TOOL_PIN")
            rec=pin(path)
            raw=owned_read(path,64*1024*1024,True);need(hashlib.sha256(raw).hexdigest()==rec["sha256"])
            manifest=owned_read("/var/lib/dpkg/info/"+pkg+".md5sums",131072)
            rows=manifest_parse(manifest);need(path in rows and hashlib.md5(raw,usedforsecurity=False).hexdigest()==rows[path])
            need(self.observer.command(["/usr/bin/dpkg-query","--no-pager","--control-show",pkg,"md5sums"],deadline,131072)==manifest)
            mark("TOOL_PACKAGE_OWNER",pkg)
            need(self.observer.command(["/usr/bin/dpkg-query","-S",path],deadline,4096).decode().strip()==pkg+": "+path)
            mark("TOOL_PACKAGE_VERSION",pkg)
            ver=self.observer.command(["/usr/bin/dpkg-query","-W","-f=${Version}",pkg],deadline,4096).decode().strip()
            need(re.fullmatch(r"[A-Za-z0-9.+:~_-]{1,120}",ver) is not None)
            mark("TOOL_PACKAGE_VERIFY",pkg)
            need(self.observer.command(["/usr/bin/dpkg","-V",pkg],deadline,8192)==b"")
            facts[pkg]={**rec,"version":ver,"manifest_sha256":hashlib.sha256(manifest).hexdigest()};stage_guard("ENGINE_TOOL_VERIFIED_POST")
        mark("SECCOMP_UPSTREAM_PROFILE_STAGE","seccomp_profile")
        # Disjoint private sibling, not an ancestor of runroot used by
        # Podman makeAccessible; no privileged profile write.
        profile_root=pathlib.Path(wd)/"seccomp-profile-private"
        need(not profile_root.exists());stage_guard("PROFILE_ROOT_MKDIR");profile_root.mkdir(mode=0o700);stage_guard("PROFILE_ROOT_MKDIR_POST")
        self.profile,self.profile_identity,rec,self.expected_policy=stage_profile(profile_root,profile_raw,stage_guard)
        facts["seccomp_profile"]={**rec,"source_commit":PROFILE_COMMIT,"scope":"EXPLICIT_UPSTREAM_FIXED","expected_oci_policy_sha256":EXPECTED_POLICY_SHA}
        state["podman_toolchain"]=facts;self.facts=facts
        mark("ISOLATED_STORAGE_SETUP")
        self.home=self.root/"home";self.graph=self.root/"graph";self.runroot=self.root/"run"
        self.tmp=self.root/"tmp";self.hooks=self.root/"hooks";self.volumes=self.root/"volumes"
        self.auth=self.root/"auth.json"
        stage_guard("AUTH_CREATE");fd=os.open(self.auth,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o400)
        try:
            stage_guard("AUTH_CREATE_POST");stage_guard("AUTH_WRITE");need(os.write(fd,b'{"auths":{}}')==12);stage_guard("AUTH_WRITE_POST")
            stage_guard("AUTH_CHMOD");os.fchmod(fd,0o400);stage_guard("AUTH_CHMOD_POST")
            stage_guard("AUTH_FSYNC");os.fsync(fd);stage_guard("AUTH_FSYNC_POST")
        finally:os.close(fd)
        stage_guard("AUTH_READBACK");need(private_read(self.wd,self.wd_identity,self.auth,64)==b'{"auths":{}}');stage_guard("AUTH_READBACK_POST")
        self.clean_env=["/usr/bin/env","-i","PATH=/usr/bin:/bin","LANG=C","HOME="+str(self.home),"TMPDIR="+str(self.tmp),"REGISTRY_AUTH_FILE="+str(self.auth)]
        for p in (self.home,self.graph,self.runroot,self.tmp,self.hooks,self.volumes):
            stage_guard("ENGINE_PRIVATE_MKDIR");p.mkdir(mode=0o700);stage_guard("ENGINE_PRIVATE_MKDIR_POST")
        # Local daemonless rootful route only, no socket, no host config override,
        # no default storage or hooks, no alternate OCI runtime.
        self.prefix=self.clean_env+["/usr/bin/podman","--remote=false","--runtime=/usr/bin/crun","--conmon=/usr/bin/conmon",
              "--cgroup-manager=cgroupfs","--storage-driver=overlay","--root="+str(self.graph),"--runroot="+str(self.runroot),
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
        need(h["cgroupManager"]=="cgroupfs" and h["cgroupVersion"]=="v2")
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
        host_preflight(self.scope,self.expected_namespace)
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
            verify(pkg,lambda:pin(path)=={k:self.facts[pkg][k] for k in ("bytes","sha256")} and hashlib.sha256(owned_read("/var/lib/dpkg/info/"+pkg+".md5sums",131072)).hexdigest()==self.facts[pkg]["manifest_sha256"])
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
            return self.observer.command(self.prefix+args,deadline,cap)
        diag["stage"]="RECHECK";diag["recheck"]={}
        self.recheck(diag["recheck"],deadline)
        if args[0] in ("pull","create"):
            diag["stage"]="ADMISSION_RECHECK";diag["admission"]="ATTEMPTED"
            try:self.admission_guard(deadline,5)
            except RuntimeError:diag["admission"]="REFUSED";raise
            except Exception:diag["admission"]="UNCLASSIFIED";raise
            diag["admission"]="PASS"
        diag["stage"]="COMMAND";diag["command"]={}
        result=self.observer.command(self.prefix+args,deadline,cap,diag["command"])
        diag["stage"]="RETURNED"
        return result
    def pull(self,deadline,diag):
        self.cmd(["pull","--platform=linux/amd64","--tls-verify=true","--authfile="+str(self.auth),"docker://"+IMAGE],deadline,32768,diag)
    def verify_image(self,deadline):
        v=json.loads(self.cmd(["image","inspect",IMAGE],deadline,65536))
        need(type(v)is list and len(v)==1)
        x=v[0]
        need(x["Id"]==CONFIG and x["Digest"]==IMAGE.split("@")[1] and IMAGE in x["RepoDigests"] and x["Os"]=="linux" and x["Architecture"]=="amd64")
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
        raw=private_read(self.wd,self.wd_identity,p,131072)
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
