"""Inert pure two network-none observer OCI projection; no launcher, filesystem or provider access.
R005 actual policy base; all new native/host integration still unqualified.
"""
import re,pathlib,json,hashlib
from handoff_contract import view,need
ACTUAL_SEAL="6098a294dc88aae96366f0363084622e16bf8b434b7440ef45e8f31b83f5f949"
IMAGE="docker.io/library/node@sha256:4efb752c7d33702f7c9411ee09342c53b41dacc97fa06620593b20c33521bc7c"
CONFIG="7df5359c70915aa7be1b0e979c65bc453c7e1377e1151462ffd1ab02ab066104"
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
    need(type(path)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}/review-resolution",path) is not None)
    return path
def role_tail(nonce,gate):
    need(type(nonce)is str and re.fullmatch("[a-f0-9]{64}",nonce) and type(gate)is str and re.fullmatch("[a-f0-9]{64}",gate))
    scratch="/tmp/jbravo-qa-"+nonce
    return ["/usr/bin/env","-i","HOME="+scratch,"TMPDIR="+scratch,"PATH=/usr/local/bin:/usr/bin:/bin","LANG=C.UTF-8","CI=1","NODE_DISABLE_COMPILE_CACHE=1","ESBUILD_BINARY_PATH=/project/frontend/node_modules/@esbuild/linux-x64/bin/esbuild","/usr/local/bin/node","--no-global-search-paths","/review/resolve-only.mjs",gate]
def sources(review,nonce):
    base=review_path(review).rsplit("/",1)[0];source=handoff_path(nonce)
    native=source+"/tree/native-copy-"+nonce[32:]
    return {(review,"/review"),(base+"/resolution-source","/project/frontend"),(source+"/tree/jbravo-qa-"+nonce[:32]+"/node_modules","/project/frontend/node_modules"),(native+"/esbuild","/project/frontend/node_modules/@esbuild/linux-x64/bin/esbuild"),(native+"/rollup.node","/project/frontend/node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node")}
def role_args(profile,review_dir,nonce,gate):
    review=review_path(review_dir);tail=role_tail(nonce,gate)
    need(type(profile)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}/seccomp-profile-private/seccomp-upstream-v0[.]57[.]4[.]json",profile) and profile.split("/")[2]==review.split("/")[2])
    name="jbravo-resolution-"+nonce[:32]
    args=["create","--name",name,"--pull=never","--platform=linux/amd64","--network=none","--user=65532:65532","--userns=host","--cap-drop=ALL","--security-opt=no-new-privileges","--security-opt=seccomp="+profile,"--read-only","--read-only-tmpfs=false","--pids-limit=32","--memory=2g","--cpus=1","--ipc=private","--pid=private","--uts=private","--cgroupns=private","--cgroups=enabled","--cgroup-parent="+cgroup_parent(nonce),"--init","--init-path=/usr/bin/catatonit","--http-proxy=false","--env-host=false","--systemd=false","--sdnotify=ignore","--image-volume=ignore","--no-hosts","--no-healthcheck","--restart=no","--log-driver=k8s-file","--log-opt=max-size=1mb","--timeout=120","--tmpfs=/tmp:rw,nosuid,nodev,noexec,size=64m,mode=1777","--workdir=/project/frontend"]
    for src,dst in sorted(sources(review,nonce),key=lambda x:(x[1].count("/"),x[1])):
        flag="exec" if dst in ("/project/frontend/node_modules/@esbuild/linux-x64/bin/esbuild","/project/frontend/node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node") else "noexec"
        args+=["--mount",f"type=bind,src={src},dst={dst},ro=true,nosuid,nodev,{flag},bind-propagation=rprivate,bind-nonrecursive"]
    return name,args+["--entrypoint","/usr/bin/env",IMAGE,*tail[1:]],tail
def fixed_bind_ok(m):
    opts=m.get("options")
    return m.get("type")=="bind" and m.get("uidMappings") in (None,[]) and m.get("gidMappings") in (None,[]) and type(opts)is list and len(opts)==len(set(opts)) and set(opts)=={"ro","bind","rprivate","nosuid","nodev",("exec" if m.get("destination") in ("/project/frontend/node_modules/@esbuild/linux-x64/bin/esbuild","/project/frontend/node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node") else "noexec")}
def dispatch(*args,**kwargs):raise RuntimeError("RESOLUTION_OCI_UNBOUND")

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
    check("STDIN_TTY",lambda:c.get("OpenStdin") is False and c.get("Tty") is False and c.get("AttachStdin") in (None,False))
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

def check_spec(route,spec,cid,review_dir,nonce,gate,tail,observed):
    # No container launch from this pure check. Expected paths and argument
    # tokens derive from fixed role/nonce under external host mount controller.
    source=handoff_path(nonce);review=review_path(review_dir)
    need(tail==role_tail(nonce,gate))
    expected_mounts=sources(review,nonce)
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
    allowed_env={"PATH","HOME","HOSTNAME","TERM","container","LANG","NODE_VERSION","YARN_VERSION"}
    check("CWD",lambda:p.get("cwd")=="/project/frontend" and p.get("terminal",False) is False)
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
    roles={"/source":"SOURCE","/wheels":"WHEELS","/review":"REVIEW","/run/podman-init":"INIT","/etc/hostname":"HOSTNAME","/etc/resolv.conf":"RESOLV","/run/.containerenv":"CONTAINERENV","/etc/passwd":"PASSWD","/etc/group":"GROUP","/proc":"PROC","/dev":"DEV","/dev/pts":"DEVPTS","/dev/shm":"SHM","/dev/mqueue":"MQUEUE","/sys":"SYS","/sys/fs/cgroup":"CGROUP","/tmp":"TMP","/project/frontend":"FRONTEND","/project/frontend/node_modules":"PACKAGES","/project/frontend/node_modules/@esbuild/linux-x64/bin/esbuild":"ESBUILD_EXEC_LEAF","/project/frontend/node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node":"ROLLUP_EXEC_LEAF"}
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
                ok=fixed_bind_ok(x)
                if ok:got.add((src,dest))
            elif dest=="/run/podman-init":
                ok=typ=="bind" and src=="/usr/bin/catatonit" and ro and private
            elif dest in generated:
                ok=typ=="bind" and src==str(generated[dest]) and ro and private and {"nosuid","noexec","nodev"}.issubset(opts)
            else:
                ok=dest in special and typ in special[dest] and typ!="bind"
                if dest in ("/sys","/sys/fs/cgroup"):ok=ok and ro
                if dest=="/tmp":
                    sizes={"size=64m","size=67108864","size=65536k"};modes={"mode=1777","mode=01777"}
                    ok=ok and private and {"nosuid","nodev","noexec","rw"}.issubset(opts) and not ({"suid","dev","exec","ro"}&opts) and len(sizes&opts)==1 and len(modes&opts)==1
            rec["pass"]=bool(ok)
    check("MOUNT_LIST",lambda:type(mounts)is list and 0<len(mounts)<=64 and len(mount_obs)==len(mounts) and all(x["pass"] for x in mount_obs))
    check("MOUNT_USER_SET",lambda:got==expected and ({"/review","/project/frontend","/project/frontend/node_modules","/project/frontend/node_modules/@esbuild/linux-x64/bin/esbuild","/project/frontend/node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node","/tmp","/sys","/proc","/dev","/dev/pts","/dev/mqueue","/run/podman-init","/etc/hostname","/dev/shm","/etc/passwd","/etc/group","/run/.containerenv","/sys/fs/cgroup"})==seen_dest)
    check("NO_OTHER_NESTED_BINDS",lambda:all(not x.startswith(("/project","/review/","/archive","/work","/review-native/")) or x in ("/project/frontend","/project/frontend/node_modules","/project/frontend/node_modules/@esbuild/linux-x64/bin/esbuild","/project/frontend/node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node") for x in seen_dest))
    check("LEAF_BIND_AFTER_PARENT",lambda:all([m["destination"] for m in mounts].index("/project/frontend/node_modules")<[m["destination"] for m in mounts].index(n) for n in ("/project/frontend/node_modules/@esbuild/linux-x64/bin/esbuild","/project/frontend/node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node")))
    check("DEVICE_SET",lambda:type(linux.get("devices",[]))is list and all(x.get("path") in ("/dev/null","/dev/zero","/dev/full","/dev/random","/dev/urandom","/dev/tty","/dev/ptmx") for x in linux.get("devices",[])))
    need(bool(verdicts) and all(v=="PASS" for v in verdicts.values()))
    return observed["policy_sha256"]
