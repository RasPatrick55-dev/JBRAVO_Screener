"""Exact typed CLI projection, no raw caller argv travels over IPC."""
import re
from handoff_contract import need
from oci_roles import role_args
from mount_controller import mount_args,umount_args
IMAGE="docker.io/library/python@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7"
TOOLS=(("podman","/usr/bin/podman"),("crun","/usr/bin/crun"),("conmon","/usr/bin/conmon"),("catatonit","/usr/bin/catatonit"))
def paths(wd):
    need(type(wd)is str and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}",wd))
    root=wd+"/podman-private";return root,root+"/graph",root+"/run",root+"/tmp",root+"/volumes",root+"/hooks",root+"/home",root+"/auth.json"
def prefix(wd):
    root,graph,run,tmp,vol,hooks,home,auth=paths(wd)
    return ["/usr/bin/env","-i","PATH=/usr/bin:/bin","LANG=C","HOME="+home,"TMPDIR="+tmp,"REGISTRY_AUTH_FILE="+auth,"/usr/bin/podman","--remote=false","--runtime=/usr/bin/crun","--conmon=/usr/bin/conmon","--cgroup-manager=cgroupfs","--storage-driver=overlay","--root="+graph,"--runroot="+run,"--tmpdir="+tmp,"--volumepath="+vol,"--hooks-dir="+hooks]
def cli(kind,wd,nonce,scope,child_sha=None,role=None,cid=None,tool=None):
    pref=prefix(wd);_,_,_,_,_,_,_,auth=paths(wd)
    if kind.startswith("PACKAGE_"):
        m=dict(TOOLS);need(tool in m)
        choices={"PACKAGE_MANIFEST":(["/usr/bin/dpkg-query","--no-pager","--control-show",tool,"md5sums"],131072),"PACKAGE_OWNER":(["/usr/bin/dpkg-query","-S",m[tool]],4096),"PACKAGE_VERSION":(["/usr/bin/dpkg-query","-W","-f=${Version}",tool],4096),"PACKAGE_VERIFY":(["/usr/bin/dpkg","-V",tool],8192)}
        need(kind in choices);return choices[kind]
    if kind=="INFO":return pref+["info","--format","json"],65536
    if kind=="PULL":return pref+["pull","--platform=linux/amd64","--tls-verify=true","--authfile="+auth,"docker://"+IMAGE],32768
    if kind=="IMAGE_INSPECT":return pref+["image","inspect",IMAGE],65536
    if kind=="MOUNT":return list(mount_args(nonce)),4096
    if kind=="UMOUNT":return list(umount_args(nonce)),4096
    need(role in ("WRITER","READER"))
    if kind=="CREATE":
        profile=wd+"/seccomp-profile-private/seccomp-upstream-v0.57.4.json"
        return pref+role_args(profile,wd+"/review",nonce,role,scope,child_sha)[1],32768
    need(type(cid)is str and re.fullmatch(r"[a-f0-9]{64}",cid))
    choices={"INSPECT":(["container","inspect",cid],65536),"INIT":(["init",cid],32768),"START":(["start",cid],32768),"WAIT":(["wait",cid],32),"LOGS":(["logs",cid],8192)}
    need(kind in choices);a,c=choices[kind];return pref+a,c
def identify(args,cap,wd,nonce,scope,child_sha):
    candidates=[]
    for tool,_ in TOOLS:
        for kind in ("PACKAGE_MANIFEST","PACKAGE_OWNER","PACKAGE_VERSION","PACKAGE_VERIFY"):candidates.append(dict(kind=kind,tool=tool))
    for kind in ("INFO","PULL","IMAGE_INSPECT","MOUNT","UMOUNT"):candidates.append(dict(kind=kind))
    if child_sha is not None:
        for role in ("WRITER","READER"):candidates.append(dict(kind="CREATE",role=role))
        if type(args)is list and args and type(args[-1])is str and re.fullmatch(r"[a-f0-9]{64}",args[-1]):
            for kind in ("INSPECT","INIT","START","WAIT","LOGS"):
                for role in ("WRITER","READER"):candidates.append(dict(kind=kind,role=role,cid=args[-1]))
    matches=[]
    for q in candidates:
        a,c=cli(wd=wd,nonce=nonce,scope=scope,child_sha=child_sha,**q)
        if a==args and c==cap:matches.append(q)
    # For exact CID commands role supplied by client from known actual create;
    # caller cannot invent CID, server separately binds current role.
    if len(matches)==2 and matches[0].get("cid")==matches[1].get("cid") and matches[0]["kind"]==matches[1]["kind"]:
        q=matches[0].copy();q.pop("role");return q
    need(len(matches)==1);return matches[0]
