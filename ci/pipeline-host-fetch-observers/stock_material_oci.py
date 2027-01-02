"""Inert pure two network-none observer OCI projection; no launcher, filesystem or provider access.
R005 actual policy base; all new native/host integration still unqualified.
"""
import re,pathlib,json,hashlib
from handoff_contract import view,need
ACTUAL_SEAL="b25cee600484414fc566fe444680c49cfabacb7e7655e71fd7adc24e9a96b51a"
IMAGE="docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
CONFIG="979e616872f487315bfcbf0363702aec93e81d3caa74ffd134082fa0e0631c68"
def handoff_path(nonce):
    need(type(nonce)is str and re.fullmatch(r"[a-f0-9]{64}",nonce) is not None)
    return "/run/jbravo-native-"+nonce
def cgroup_parent(nonce):
    need(type(nonce)is str and re.fullmatch(r"[a-f0-9]{64}",nonce) is not None)
    return "machine.slice"
def cgroup_path_ok(path,nonce,cid):
    need(type(cid)is str and re.fullmatch(r"[a-f0-9]{64}",cid) is not None)
    parent=cgroup_parent(nonce)
    return type(path)is str and path==parent+":libpod:"+cid
def review_path(path):
    need(type(path)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}/review-(?:writer|reader_[12])",path) is not None)
    return path
def role_tail(role,scope_sha,child_gate_sha,manifest_sha,run_sha,claim_sha,deadline_ns):
    need(role in ("WRITER","READER_1","READER_2") and type(scope_sha)is str and re.fullmatch(r"[a-f0-9]{64}",scope_sha) is not None)
    need(type(child_gate_sha)is str and re.fullmatch(r"[a-f0-9]{64}",child_gate_sha) is not None and child_gate_sha!=scope_sha)
    need(type(manifest_sha)is str and re.fullmatch("[a-f0-9]{64}",manifest_sha) and all(type(x)is str and re.fullmatch("[a-f0-9]{64}",x) for x in (run_sha,claim_sha)) and type(deadline_ns)is int and deadline_ns>0)
    return ["/usr/bin/env","-i","HOME=/tmp","TMPDIR=/tmp","PATH=/usr/local/bin:/usr/bin:/bin","LANG=C.UTF-8","/usr/local/bin/python","-I","-B","-S","/review/stock_material_loader.py",role,"/review",manifest_sha,child_gate_sha,scope_sha,run_sha,claim_sha,str(deadline_ns)]
def role_args(profile,review_dir,nonce,role,scope_sha,child_gate_sha,manifest_sha,run_sha,claim_sha,deadline_ns):
    # Pure argv projection only. Host path must be independently retained,
    # mounted and identity-checked by external controller; no arbitrary paths.
    source=handoff_path(nonce);review=review_path(review_dir);tail=role_tail(role,scope_sha,child_gate_sha,manifest_sha,run_sha,claim_sha,deadline_ns)
    need(type(profile)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}/seccomp-profile-private/seccomp-upstream-v0[.]57[.]4[.]json",profile) is not None)
    need(profile.split("/")[2]==review.split("/")[2])
    name="jbravo-noexec-"+role.lower()+"-"+nonce[:32]
    need(review.endswith("/review-"+role.lower()))
    args=["create","--name",name,"--pull=never","--platform=linux/amd64","--network=none",
          "--user=65532:65532","--userns=host","--cap-drop=ALL","--security-opt=no-new-privileges",
          "--security-opt=seccomp="+profile,"--read-only","--read-only-tmpfs=false",
          "--pids-limit=32","--memory=2g","--cpus=1","--ipc=private","--pid=private","--uts=private",
          "--cgroupns=private","--cgroups=enabled","--cgroup-parent="+cgroup_parent(nonce),"--init","--init-path=/usr/bin/catatonit",
          "--http-proxy=false","--env-host=false","--systemd=false","--sdnotify=ignore","--image-volume=ignore",
          "--no-hosts","--no-healthcheck","--restart=no","--log-driver=k8s-file","--log-opt=max-size=1mb",
          "--timeout=450","--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=16m,mode=1777","--workdir=/review",
          "--mount",f"type=bind,src={review},dst=/review,ro=true,bind-propagation=private"]
    if role=="WRITER":args+=["--mount",f"type=bind,src={source}/archive,dst=/archive,ro=true,nosuid,nodev,noexec,bind-propagation=rprivate,bind-nonrecursive"]
    rw="rw=true" if role=="WRITER" else "ro=true"
    args+=["--mount",f"type=bind,src={source}/tree,dst=/work,{rw},nosuid,nodev,noexec,bind-propagation=rprivate,bind-nonrecursive"]
    return name,args+["--entrypoint","/usr/bin/env",IMAGE,*tail[1:]],tail

def expected_binds(source,review,role):
    need(role in ("WRITER","READER_1","READER_2"))
    return {(review,"/review"),(source+"/tree","/work")}|({(source+"/archive","/archive")} if role=="WRITER" else set())
def fixed_bind_ok(m,source,role):
    if type(m)is not dict or role not in ("WRITER","READER_1","READER_2"):return False
    dest=m.get("destination")
    if dest=="/archive" and role=="WRITER":suffix,mode="/archive","ro"
    elif dest=="/work":suffix,mode="/tree","rw" if role=="WRITER" else "ro"
    else:return False
    if m.get("type")!="bind" or m.get("source")!=source+suffix:return False
    if m.get("uidMappings") not in (None,[]) or m.get("gidMappings") not in (None,[]):return False
    o=m.get("options")
    return type(o)is list and all(type(k)is str for k in o) and len(o)==len(set(o)) and set(o)=={mode,"bind","rprivate","nosuid","nodev","noexec"}
def dispatch(*args,**kwargs):raise RuntimeError("HOLD_NATIVE_HANDOFF_ACTUAL_SCOPE_UNBOUND")

def check_before(route,x,cid,name,expected_mounts,observed=None):
    if observed is None:observed={}
    def check(label,fn):
        try:value=fn()
        except (KeyError,TypeError,ValueError,IndexError,AttributeError):
            observed[label]="MALFORMED";raise
        observed[label]="PASS" if bool(value) else "REFUSED"
        need(value)
    h=x["HostConfig"];c=x["Config"];s=x["State"]
    check("IDENTITY_IMAGE",lambda:x["Id"]==cid and x["Name"]==name and x["Image"]==CONFIG and x["ImageDigest"]==IMAGE.split("@")[1])
    check("RUNTIME_RESTART",lambda:x["OCIRuntime"] in ("crun","/usr/bin/crun") and x["RestartCount"]==0)
    check("NETWORK_ROOT_NAMESPACE",lambda:h["NetworkMode"]=="none" and not h["Privileged"] and h["ReadonlyRootfs"]
         and h["PidMode"]=="private" and h["IpcMode"]=="private" and h["UTSMode"]=="private")
    check("USER_CAPABILITIES_SECURITY",lambda:c["User"]=="65532:65532" and not x["EffectiveCaps"] and not x["BoundingCaps"] and not h.get("CapAdd")
         and "no-new-privileges" in " ".join(h["SecurityOpt"])
         and all(v.lower().replace(":","=")!="seccomp=unconfined" for v in h["SecurityOpt"]))
    check("CGROUPS",lambda:h.get("Cgroups")=="default")
    check("RESOURCE_LIMITS",lambda:h["PidsLimit"]==32 and h["Memory"]==2147483648 and
         (h.get("NanoCpus")==1000000000 or (h.get("CpuQuota")==100000 and h.get("CpuPeriod")==100000)))
    check("DEVICES_PORTS_RESTART",lambda:not h.get("Devices") and not h.get("PortBindings") and h["RestartPolicy"]["Name"] in ("no",""))
    # Actual OCI spec is checked after init and before application start;
    # do not accept Docker Mounts/schema assumptions as authoritative.
    check("NOT_RUNNING_PID0",lambda:not s["Running"] and s["Status"] in ("configured","created") and s["Pid"]==0)
SHM_OPTIONS=("bind","rprivate","ro","nosuid","noexec","nodev")
def own_shm_bind(m,expected_source,unique):
    # Podman v4.9.3 libpod/container_internal_common.go 360-374:
    # its own ShmDir receives protective flags twice with read-only root and
    # ReadWriteTmpfs=false. Only the full exact repeated triplet is accepted.
    # Source-derived expected path and exact private bind remain mandatory.
    o=m.get("options")
    bounded=type(o)is list and 0<len(o)<=9 and all(type(v)is str for v in o)
    counts={k:o.count(k) if bounded else None for k in SHM_OPTIONS}
    unknown=sum(v not in SHM_OPTIONS for v in o) if bounded else None
    exact_single=bounded and unknown==0 and all(counts[k]==1 for k in SHM_OPTIONS)
    exact_double=bounded and unknown==0 and all(counts[k]==1 for k in ("bind","rprivate","ro")) and all(counts[k]==2 for k in ("nosuid","noexec","nodev"))
    q={"destination_unique":unique is True,"type_bind":m.get("type")=="bind",
       "source_exact":type(m.get("source"))is str and m["source"]==expected_source,
       "mappings_absent":m.get("uidMappings") in (None,[]) and m.get("gidMappings") in (None,[]),
       "options_bounded":bounded,"option_count":len(o) if bounded else None,"counts":counts,"unknown_count":unknown,
       "shape":"EXACT_SINGLE" if exact_single else ("EXACT_GENERATED_PROTECTIVE_DOUBLE" if exact_double else "REFUSED"),
       "readonly":bounded and counts["ro"]==1 and "rw" not in o,
       "private":bounded and counts["rprivate"]==1 and not any(k in o for k in ("shared","rshared","slave","rslave","private")),
       "nosuid":bounded and counts["nosuid"] in (1,2) and "suid" not in o,
       "noexec":bounded and counts["noexec"] in (1,2) and "exec" not in o,
       "nodev":bounded and counts["nodev"] in (1,2) and "dev" not in o}
    ok=all(q[k] is True for k in ("destination_unique","type_bind","source_exact","mappings_absent","options_bounded","readonly","private","nosuid","noexec","nodev")) and (exact_single or exact_double)
    return bool(ok),q

def check_spec(route,spec,cid,review_dir,nonce,role,scope_sha,child_gate_sha,manifest_sha,run_sha,claim_sha,deadline_ns,tail,observed):
    # No container launch from this pure check. Expected paths and argument
    # tokens derive from fixed role/nonce under external host mount controller.
    source=handoff_path(nonce);review=review_path(review_dir)
    need(role in ("WRITER","READER_1","READER_2") and tail==role_tail(role,scope_sha,child_gate_sha,manifest_sha,run_sha,claim_sha,deadline_ns))
    expected_mounts=expected_binds(source,review,role)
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
    check("MEMORY_LIMIT",lambda:r["memory"]["limit"]==2147483648)
    check("CPU_LIMIT",lambda:r["cpu"]["quota"]==r["cpu"]["period"] and r["cpu"]["period"]>0)
    expected={(src,dest) for src,dest in expected_mounts}
    got=set();seen_dest=set();special={"/proc":{"proc"},"/dev":{"tmpfs"},"/dev/pts":{"devpts"},"/dev/shm":{"tmpfs"},"/dev/mqueue":{"mqueue"},"/sys":{"sysfs"},"/sys/fs/cgroup":{"cgroup","cgroup2"},"/tmp":{"tmpfs"}}
    # Source libpod stores run-generated files under exact private RunDir,
    # passwd/group in StaticDir. Read-only primary path, no arbitrary aliases.
    static=route.static_dir(cid);run=route.run_dir(cid)
    generated={"/etc/hostname":run/"hostname","/etc/resolv.conf":run/"resolv.conf","/run/.containerenv":run/".containerenv","/etc/passwd":static/"passwd","/etc/group":static/"group"}
    roles={"/source":"SOURCE","/wheels":"WHEELS","/review":"REVIEW","/run/podman-init":"INIT","/etc/hostname":"HOSTNAME","/etc/resolv.conf":"RESOLV","/run/.containerenv":"CONTAINERENV","/etc/passwd":"PASSWD","/etc/group":"GROUP","/proc":"PROC","/dev":"DEV","/dev/pts":"DEVPTS","/dev/shm":"SHM","/dev/mqueue":"MQUEUE","/sys":"SYS","/sys/fs/cgroup":"CGROUP","/tmp":"TMP","/archive":"ARCHIVE","/work":"WORK"}
    mounts=spec.get("mounts");mount_obs=[]
    observed["mounts"]=mount_obs
    if type(mounts)is list and len(mounts)<=64:
        for m in mounts:
            x=obj(m);dest=x.get("destination");src=x.get("source");typ=x.get("type")
            mount_role=roles.get(dest,"OTHER") if type(dest)is str else "MALFORMED"
            rec={"role":mount_role,"pass":False};mount_obs.append(rec)
            if dest=="/dev/shm":
                unique=dest not in seen_dest;seen_dest.add(dest)
                ok,detail=own_shm_bind(x,str(route.bundle(cid)/"shm"),unique)
                observed["shm"]=detail;rec["pass"]=ok
                continue
            if type(dest)is not str or type(src)is not str or type(typ)is not str or type(x.get("options"))is not list or any(type(v)is not str for v in x["options"]):continue
            opts=set(x["options"]);unique=dest not in seen_dest;seen_dest.add(dest)
            if not unique or len(opts)!=len(x["options"]):continue
            ro="ro" in opts and "rw" not in opts
            private=not ({"shared","rshared","slave","rslave"}&opts)
            if (src,dest) in expected:
                if dest in ("/archive","/work"):ok=fixed_bind_ok(x,source,role)
                else:ok=typ=="bind" and ro and private
                if ok:got.add((src,dest))
            elif dest=="/run/podman-init":
                ok=typ=="bind" and src=="/usr/bin/catatonit" and ro and private
            elif dest in generated:
                ok=typ=="bind" and src==str(generated[dest]) and ro and private and {"nosuid","noexec","nodev"}.issubset(opts)
            else:
                ok=dest in special and typ in special[dest] and typ!="bind"
                if dest in ("/sys","/sys/fs/cgroup"):ok=ok and ro
                if dest=="/tmp":
                    sizes={"size=16m","size=16777216","size=16384k"};modes={"mode=1777","mode=01777"}
                    ok=ok and private and {"nosuid","nodev","noexec","rw"}.issubset(opts) and not ({"suid","dev","exec","ro"}&opts) and len(sizes&opts)==1 and len(modes&opts)==1
            rec["pass"]=bool(ok)
    check("MOUNT_LIST",lambda:type(mounts)is list and 0<len(mounts)<=64 and len(mount_obs)==len(mounts) and all(x["pass"] for x in mount_obs))
    check("MOUNT_USER_SET",lambda:got==expected and ({"/review","/work","/tmp","/sys","/proc","/dev","/dev/pts","/dev/mqueue","/run/podman-init","/etc/hostname","/dev/shm","/etc/passwd","/etc/group","/run/.containerenv","/sys/fs/cgroup"}|({"/archive"} if role=="WRITER" else set()))==seen_dest)
    check("NO_LEAF_BINDS",lambda:all(not x.startswith(("/archive/","/work/")) for x in seen_dest))
    check("DEVICE_SET",lambda:type(linux.get("devices",[]))is list and all(x.get("path") in ("/dev/null","/dev/zero","/dev/full","/dev/random","/dev/urandom","/dev/tty","/dev/ptmx") for x in linux.get("devices",[])))
    need(bool(verdicts) and all(v=="PASS" for v in verdicts.values()))
    return observed["policy_sha256"]
