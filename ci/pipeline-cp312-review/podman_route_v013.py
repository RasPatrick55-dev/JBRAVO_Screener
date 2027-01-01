"""Podman4.9.3 rootful local disposable-runner adapter. Inert source only."""
import hashlib,json,os,pathlib,re,stat,subprocess,tempfile,time
from sudo_verify_v010 import verify_sudo
from seccomp_upstream_v011 import stage,readback,verify_spec,PROFILE_COMMIT,EXPECTED_POLICY_SHA
IMAGE="docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
CONFIG="979e616872f487315bfcbf0363702aec93e81d3caa74ffd134082fa0e0631c68"
STOCK_PROFILE="/usr/share/containers/seccomp.json" # not relied on, no fallback
BINARIES=(("/usr/bin/podman","podman"),("/usr/bin/crun","crun"),("/usr/bin/conmon","conmon"),("/usr/bin/catatonit","catatonit"),("/usr/bin/sudo","sudo"))
def need(v):
    if not v:raise RuntimeError("PODMAN_QUALIFICATION_HOLD")
def command(args,deadline,cap=32768):
    remain=deadline-time.monotonic();need(remain>0)
    with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
        p=subprocess.run(args,stdout=out,stderr=err,timeout=remain,check=False)
        need(out.tell()<=cap and err.tell()<=cap and p.returncode==0)
        out.seek(0);return out.read(cap+1)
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
        self.profile,self.profile_identity,rec,self.expected_policy=stage(self.root,profile_raw)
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
        o=json.loads(self.cmd(["info","--format","json"],deadline,65536));h=o["host"];s=o["store"]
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
    def recheck(self):
        for path,pkg in BINARIES:
            need(pin(path)=={k:self.facts[pkg][k] for k in ("bytes","sha256")})
        _,profile_pin=readback(self.profile,self.profile_identity)
        need(profile_pin=={k:self.facts["seccomp_profile"][k] for k in ("bytes","sha256")})
    def cmd(self,args,deadline,cap=32768):
        self.recheck();return command(self.prefix+args,deadline,cap)
    def pull(self,deadline):
        self.cmd(["pull","--platform=linux/amd64","--tls-verify=true","--authfile="+str(self.auth),"docker://"+IMAGE],deadline,32768)
    def verify_image(self,deadline):
        v=json.loads(self.cmd(["image","inspect",IMAGE],deadline,65536))
        need(type(v)is list and len(v)==1)
        x=v[0]
        need(x["Id"]==CONFIG and x["Digest"]==IMAGE.split("@")[1] and IMAGE in x["RepoDigests"] and x["Os"]=="linux" and x["Architecture"]=="amd64")
    def create_args(self,name,source,wheels,review_dir,scope_sha,mode):
        need(re.fullmatch(r"jbravo-cp312-[a-f0-9]{32}",name) is not None and re.fullmatch(r"[a-f0-9]{64}",scope_sha) is not None)
        paths=[pathlib.PurePosixPath(x) for x in (source,wheels,review_dir)]
        need(all(x.is_absolute() and "," not in str(x) and ".." not in x.parts for x in paths))
        need(all(a!=b and a not in b.parents and b not in a.parents for i,a in enumerate(paths) for b in paths[i+1:]))
        tail=["/usr/bin/env","-i","HOME=/tmp","TMPDIR=/tmp","PATH=/usr/local/bin:/usr/bin:/bin",
              "PYTHONHASHSEED=0","PYTEST_DISABLE_PLUGIN_AUTOLOAD=1","OPENBLAS_NUM_THREADS=1","OMP_NUM_THREADS=1",
              "/usr/local/bin/python","-I","-B","-S","/review/container_entry.py",scope_sha]
        args=["create","--name",name,"--pull=never","--platform=linux/amd64","--network=none",
              "--user=65534:65534","--userns=host","--cap-drop=ALL","--security-opt=no-new-privileges",
              "--security-opt=seccomp="+self.profile,"--read-only","--read-only-tmpfs=false",
              "--pids-limit=64","--memory=2g","--cpus=2","--ipc=private","--pid=private","--uts=private",
              "--cgroupns=private","--cgroups=enabled","--init","--init-path=/usr/bin/catatonit",
              "--http-proxy=false","--env-host=false","--systemd=false","--sdnotify=ignore","--image-volume=ignore",
              "--no-hosts","--no-healthcheck","--restart=no","--log-driver=k8s-file","--log-opt=max-size=1mb",
              "--timeout="+("20" if mode=="NEUTRAL" else "435"),
              "--tmpfs=/tmp:rw,nosuid,nodev,exec,size=1g,mode=1777","--workdir=/source"]
        for p,d in zip(paths,("/source","/wheels","/review")):
            args+=["--mount",f"type=bind,src={p},dst={d},ro=true,bind-propagation=private"]
        return args+["--entrypoint","/usr/bin/env",IMAGE,*tail[1:]],tail
    def inspect(self,cid,deadline):
        x=json.loads(self.cmd(["container","inspect",cid],deadline,65536))
        need(type(x)is list and len(x)==1 and x[0]["Id"]==cid);return x[0]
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
        p=str(self.bundle(cid)/"config.json")
        v=x.get("OCIConfigPath")
        observation["path"]="EXPECTED" if v==p else ("MISSING" if v is None else "OTHER")
        observation["bundle"]="RUNROOT" if self.transient_store else "GRAPHROOT"
        need(v==p)
        observation["read"]="ATTEMPTED"
        code="import os,stat,sys;p=sys.argv[1];assert os.path.realpath(p)==p;fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW);s=os.fstat(fd);assert stat.S_ISREG(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022 and 0<s.st_size<=131072;f=os.fdopen(fd,'rb');b=f.read(131073);t=os.fstat(f.fileno());n=os.lstat(p);identity=lambda z:(z.st_dev,z.st_ino,z.st_uid,z.st_mode,z.st_size,z.st_mtime_ns,z.st_ctime_ns);assert len(b)==s.st_size and identity(s)==identity(t)==identity(n);sys.stdout.buffer.write(b)"
        raw=command(self.sudo+["/usr/bin/python3","-I","-B","-S","-c",code,p],deadline,131072)
        observation["read"]="RETURNED"
        observation["bytes"]=len(raw)
        observation["sha256"]=hashlib.sha256(raw).hexdigest()
        def unique(pairs):
            o={}
            for k,v in pairs:
                need(k not in o);o[k]=v
            return o
        observation["parse"]="ATTEMPTED"
        o=json.loads(raw,object_pairs_hook=unique)
        need(type(o)is dict)
        observation["parse"]="OBJECT"
        return o
