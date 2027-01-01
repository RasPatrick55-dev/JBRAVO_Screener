"""Inert pure two-role OCI projection; no launcher, filesystem or provider access.
R005 actual policy base; all new native/host integration still unqualified.
"""
import re,pathlib,json,hashlib
from handoff_contract import view,need
ACTUAL_SEAL=None
IMAGE="docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
CONFIG="979e616872f487315bfcbf0363702aec93e81d3caa74ffd134082fa0e0631c68"
def handoff_path(nonce):
    need(type(nonce)is str and re.fullmatch(r"[a-f0-9]{64}",nonce) is not None)
    return "/dev/shm/jbravo-handoff-"+nonce
def cgroup_parent(nonce):
    need(type(nonce)is str and re.fullmatch(r"[a-f0-9]{64}",nonce) is not None)
    return "machine.slice"
def cgroup_path_ok(path,nonce,cid):
    need(type(cid)is str and re.fullmatch(r"[a-f0-9]{64}",cid) is not None)
    parent=cgroup_parent(nonce)
    return type(path)is str and path==parent+":libpod:"+cid
def review_path(path):
    need(type(path)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}/review",path) is not None)
    return path
def role_tail(role,scope_sha,child_gate_sha):
    need(role in ("WRITER","READER") and type(scope_sha)is str and re.fullmatch(r"[a-f0-9]{64}",scope_sha) is not None)
    need(type(child_gate_sha)is str and re.fullmatch(r"[a-f0-9]{64}",child_gate_sha) is not None and child_gate_sha!=scope_sha)
    return ["/usr/bin/env","-i","HOME=/tmp","TMPDIR=/tmp","PATH=/usr/local/bin:/usr/bin:/bin","LANG=C.UTF-8","/usr/local/bin/python","-I","-B","-S","/review/child_loader.py",role,scope_sha,child_gate_sha]
def role_args(profile,review_dir,nonce,role,scope_sha,child_gate_sha):
    # Pure argv projection only. Host path must be independently retained,
    # mounted and identity-checked by external controller; no arbitrary paths.
    source=handoff_path(nonce);review=review_path(review_dir);tail=role_tail(role,scope_sha,child_gate_sha)
    need(type(profile)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}/seccomp-profile-private/seccomp-upstream-v0[.]57[.]4[.]json",profile) is not None)
    need(profile.split("/")[2]==review.split("/")[2])
    name="jbravo-handoff-"+role.lower()+"-"+nonce[:32]
    mode="rw=true" if role=="WRITER" else "ro=true"
    args=["create","--name",name,"--pull=never","--platform=linux/amd64","--network=none",
          "--user=65532:65532","--userns=host","--cap-drop=ALL","--security-opt=no-new-privileges",
          "--security-opt=seccomp="+profile,"--read-only","--read-only-tmpfs=false",
          "--pids-limit=32","--memory=256m","--cpus=1","--ipc=private","--pid=private","--uts=private",
          "--cgroupns=private","--cgroups=enabled","--cgroup-parent="+cgroup_parent(nonce),"--init","--init-path=/usr/bin/catatonit",
          "--http-proxy=false","--env-host=false","--systemd=false","--sdnotify=ignore","--image-volume=ignore",
          "--no-hosts","--no-healthcheck","--restart=no","--log-driver=k8s-file","--log-opt=max-size=1mb",
          "--timeout=45","--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=16m,mode=1777","--workdir=/review",
          "--mount",f"type=bind,src={review},dst=/review,ro=true,bind-propagation=private",
          "--mount",f"type=bind,src={source},dst=/handoff,{mode},nosuid,nodev,noexec,bind-propagation=rprivate,bind-nonrecursive"]
    return name,args+["--entrypoint","/usr/bin/env",IMAGE,*tail[1:]],tail

def handoff_bind_ok(m,source,role):
    if type(m)is not dict or role not in ("WRITER","READER"):return False
    if m.get("type")!="bind" or m.get("source")!=source or m.get("destination")!="/handoff":return False
    if m.get("uidMappings") not in (None,[]) or m.get("gidMappings") not in (None,[]):return False
    o=m.get("options");mode="rw" if role=="WRITER" else "ro"
    # Nonrecursive bind and exact private propagation. No U/chown/relabel/idmap,
    # no propagation downgrade, contradictory flags or arbitrary extra options.
    return type(o)is list and all(type(x)is str for x in o) and len(o)==len(set(o)) and set(o)=={mode,"bind","rprivate","nosuid","nodev","noexec"}

def parse_child(raw,scope_sha,role,observed_exit):
    # Canonical local host-only receipt; never log raw numeric inode/mount IDs.
    need(type(raw)is bytes and 0<len(raw)<=4096 and raw.endswith(b"\n") and raw.isascii() and type(observed_exit)is int and observed_exit==0)
    def unique(pairs):
        d={}
        for k,v in pairs:need(k not in d);d[k]=v
        return d
    def bad(v):raise ValueError("HOLD")
    o=json.loads(raw,object_pairs_hook=unique,parse_constant=bad,parse_float=bad)
    need(type(o)is dict and set(o)=={"scope_sha256","view","status","authority"} and o["status"]=="FICTIONAL_NATIVE_ROLE_PASS" and o["authority"] is False and o["scope_sha256"]==scope_sha)
    need(type(scope_sha)is str and re.fullmatch(r"[a-f0-9]{64}",scope_sha) is not None and role in ("WRITER","READER"))
    need(raw==(json.dumps(o,sort_keys=True,separators=(",",":"))+"\n").encode("ascii"))
    v=o["view"];need(type(v)is dict and type(v.get("namespace"))is list and len(v["namespace"])==2 and "receipt_sha256" not in v)
    v=dict(v,namespace=tuple(v["namespace"]),receipt_sha256=hashlib.sha256(raw).hexdigest());view(v,role)
    return v

def dispatch(*args,**kwargs):raise RuntimeError("HOLD_NATIVE_HANDOFF_ACTUAL_SCOPE_UNBOUND")

def check_before(route,x,cid,name,expected_mounts):
    h=x["HostConfig"];c=x["Config"];s=x["State"]
    need(x["Id"]==cid and x["Name"]==name and x["Image"]==CONFIG and x["ImageDigest"]==IMAGE.split("@")[1])
    need(x["OCIRuntime"] in ("crun","/usr/bin/crun") and x["RestartCount"]==0)
    need(h["NetworkMode"]=="none" and not h["Privileged"] and h["ReadonlyRootfs"]
         and h["PidMode"]=="private" and h["IpcMode"]=="private" and h["UTSMode"]=="private")
    need(c["User"]=="65532:65532" and not x["EffectiveCaps"] and not x["BoundingCaps"] and not h.get("CapAdd")
         and "no-new-privileges" in " ".join(h["SecurityOpt"])
         and all(v.lower().replace(":","=")!="seccomp=unconfined" for v in h["SecurityOpt"]))
    need(h.get("Cgroups")=="default")
    need(h["PidsLimit"]==32 and h["Memory"]==268435456 and
         (h.get("NanoCpus")==1000000000 or (h.get("CpuQuota")==100000 and h.get("CpuPeriod")==100000)))
    need(not h.get("Devices") and not h.get("PortBindings") and h["RestartPolicy"]["Name"] in ("no",""))
    # Actual OCI spec is checked after init and before application start;
    # do not accept Docker Mounts/schema assumptions as authoritative.
    need(not s["Running"] and s["Status"] in ("configured","created") and s["Pid"]==0)
def check_spec(route,spec,cid,review_dir,nonce,role,scope_sha,child_gate_sha,tail,observed):
    # No container launch from this pure check. Expected paths and argument
    # tokens derive from fixed role/nonce under external host mount controller.
    source=handoff_path(nonce);review=review_path(review_dir)
    need(role in ("WRITER","READER") and tail==role_tail(role,scope_sha,child_gate_sha))
    expected_mounts={(review,"/review"),(source,"/handoff")}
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
    check("CGROUP_PATH",lambda:cgroup_path_ok(linux.get("cgroupsPath"),nonce,cid))
    check("CGROUP_SUBGROUP",lambda:type(spec.get("annotations",{}))is dict and spec.get("annotations",{}).get("run.oci.systemd.subgroup","container")=="container")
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
    got=set();seen_dest=set();special={"/proc":{"proc"},"/dev":{"tmpfs"},"/dev/pts":{"devpts"},"/dev/shm":{"tmpfs"},"/dev/mqueue":{"mqueue"},"/sys":{"sysfs"},"/sys/fs/cgroup":{"cgroup","cgroup2"},"/tmp":{"tmpfs"}}
    # Source libpod stores run-generated files under exact private RunDir,
    # passwd/group in StaticDir. Read-only primary path, no arbitrary aliases.
    static=route.static_dir(cid);run=route.run_dir(cid)
    generated={"/etc/hostname":run/"hostname","/etc/resolv.conf":run/"resolv.conf","/run/.containerenv":run/".containerenv","/etc/passwd":static/"passwd","/etc/group":static/"group"}
    roles={"/source":"SOURCE","/wheels":"WHEELS","/review":"REVIEW","/run/podman-init":"INIT","/etc/hostname":"HOSTNAME","/etc/resolv.conf":"RESOLV","/run/.containerenv":"CONTAINERENV","/etc/passwd":"PASSWD","/etc/group":"GROUP","/proc":"PROC","/dev":"DEV","/dev/pts":"DEVPTS","/dev/shm":"SHM","/dev/mqueue":"MQUEUE","/sys":"SYS","/sys/fs/cgroup":"CGROUP","/tmp":"TMP","/handoff":"HANDOFF"}
    mounts=spec.get("mounts");mount_obs=[]
    observed["mounts"]=mount_obs
    if type(mounts)is list and len(mounts)<=64:
        for m in mounts:
            x=obj(m);dest=x.get("destination");src=x.get("source");typ=x.get("type")
            mount_role=roles.get(dest,"OTHER") if type(dest)is str else "MALFORMED"
            rec={"role":mount_role,"pass":False};mount_obs.append(rec)
            if type(dest)is not str or type(src)is not str or type(typ)is not str or type(x.get("options"))is not list or any(type(v)is not str for v in x["options"]):continue
            opts=set(x["options"]);unique=dest not in seen_dest;seen_dest.add(dest)
            if not unique:continue
            ro="ro" in opts and "rw" not in opts
            private=not ({"shared","rshared","slave","rslave"}&opts)
            if (src,dest) in expected:
                if dest=="/handoff":ok=handoff_bind_ok(x,source,role)
                else:ok=typ=="bind" and ro and private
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
                if dest=="/tmp":
                    sizes={"size=16m","size=16777216","size=16384k"};modes={"mode=1777","mode=01777"}
                    ok=ok and private and {"nosuid","nodev","noexec","rw"}.issubset(opts) and not ({"suid","dev","exec","ro"}&opts) and len(sizes&opts)==1 and len(modes&opts)==1
            rec["pass"]=bool(ok)
    check("MOUNT_LIST",lambda:type(mounts)is list and 0<len(mounts)<=64 and len(mount_obs)==len(mounts) and all(x["pass"] for x in mount_obs))
    check("MOUNT_USER_SET",lambda:got==expected and {"/review","/handoff","/tmp","/sys","/proc","/dev","/dev/pts","/dev/mqueue","/run/podman-init","/etc/hostname","/dev/shm","/etc/passwd","/etc/group","/run/.containerenv","/sys/fs/cgroup"}==seen_dest)
    check("DEVICE_SET",lambda:type(linux.get("devices",[]))is list and all(x.get("path") in ("/dev/null","/dev/zero","/dev/full","/dev/random","/dev/urandom","/dev/tty","/dev/ptmx") for x in linux.get("devices",[])))
    need(bool(verdicts) and all(v=="PASS" for v in verdicts.values()))
    return observed["policy_sha256"]
