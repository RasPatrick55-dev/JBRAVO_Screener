"""Prospective fixed disposable hosted runner preflight, hard unbound."""
import hashlib,json,os,pathlib,re,stat
ACTUAL_GATE=None
ACTUAL_ADAPTER_TYPE=None
RUNNER=("ubuntu24","20261129.29.1")
SUDO_SHA="6ae6665cc51295ea8aaba94a3377dafa563f950aafc6296c0704fb33401a31ff"
SUDO_MANIFEST="9569f62d1d050a011b4d2924aea11ff4b05710b86e68b64d80d25b6815634e99"
DPKG_SHA="567180a568ad6af680314fdcb4d963246985e682b28a9e8fafed8b09abbd50af"
ENV_SHA="886e5fa8be716b03eeda48856e0f04493f2969fc148fb7812594ffac647fa050"
TOOLS=(("dpkg-query","/usr/bin/dpkg-query","dpkg"),("dpkg","/usr/bin/dpkg","dpkg"),("env","/usr/bin/env","coreutils"),("unshare","/usr/bin/unshare","util-linux"),("mount","/usr/bin/mount","mount"),("umount","/usr/bin/umount","mount"),("python","/usr/bin/python3.12","python3.12-minimal"))
KNOWN={"dpkg":DPKG_SHA,"env":ENV_SHA}
class Hold(ValueError):pass
def need(v):
    if not v:raise Hold("HOLD_NO_RETRY")
def h(x):return type(x)is str and re.fullmatch(r"[0-9a-f]{64}",x) is not None
def key(s):return (s.st_dev,s.st_ino,s.st_uid,s.st_gid,s.st_mode,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def owned_read(path,cap,executable=False):
    need(os.path.realpath(path)==path)
    for p in pathlib.Path(path).parents:
        s=os.lstat(p);need(stat.S_ISDIR(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022)
    before=os.lstat(path);need(stat.S_ISREG(before.st_mode) and before.st_uid==0 and not before.st_mode&0o022 and 0<before.st_size<=cap)
    if executable:need(before.st_mode&0o111)
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK)
    try:
        a=os.fstat(fd);need(key(a)==key(before));out=bytearray()
        while True:
            b=os.read(fd,min(65536,cap-len(out)+1))
            if not b:break
            out.extend(b);need(len(out)<=cap)
        need(len(out)==a.st_size and key(a)==key(os.fstat(fd))==key(os.lstat(path)))
        return bytes(out)
    finally:os.close(fd)
def manifest_parse(raw):
    need(type(raw)is bytes and 0<len(raw)<=1024*1024 and raw.endswith(b"\n"))
    rows={}
    for l in raw.decode("ascii").splitlines():
        m=re.fullmatch(r"([a-f0-9]{32})  ([ -~]+)",l);need(m is not None)
        x=m[2];need(not x.startswith("/") and "\\" not in x and all(k not in ("",".","..") for k in x.split("/")))
        p="/"+x;need(p not in rows);rows[p]=m[1]
    return rows
def manifest_path(pkg):
    need(pkg in {x[2] for x in TOOLS});return "/var/lib/dpkg/info/"+pkg+".md5sums"
def for_tool(tool,raw,owned_manifest):
    role,path,pkg=tool
    need(tool in TOOLS and type(raw)is bytes and 0<len(raw)<=64*1024*1024)
    rows=manifest_parse(owned_manifest);need(path in rows and hashlib.md5(raw,usedforsecurity=False).hexdigest()==rows[path])
    sha=hashlib.sha256(raw).hexdigest()
    if role in KNOWN:need(sha==KNOWN[role])
    return {"role":role,"package":pkg,"bytes":len(raw),"sha256":sha,"manifest_sha256":hashlib.sha256(owned_manifest).hexdigest()}
def exact_return(obs,cap):
    need(type(obs)is dict and set(obs)=={"result","returncode","stdout_bytes","stderr_bytes","stdout","stderr","owned_reaped","no_unknown_descendants"})
    need(obs["result"]=="RETURNED" and type(obs["returncode"])is int and obs["returncode"]==0 and obs["owned_reaped"] is True and obs["no_unknown_descendants"] is True)
    out=obs["stdout"];err=obs["stderr"]
    need(type(out)is bytes and type(err)is bytes and type(obs["stdout_bytes"])is int and type(obs["stderr_bytes"])is int and len(out)==obs["stdout_bytes"]<=cap and len(err)==obs["stderr_bytes"]==0)
    return out
def command_plan(tool):
    need(tool in TOOLS);role,path,pkg=tool
    return (("/usr/bin/dpkg-query","-S",path),("/usr/bin/dpkg-query","-W","-f=${Version}",pkg),("/usr/bin/dpkg-query","--no-pager","--control-show",pkg,"md5sums"),("/usr/bin/dpkg","--no-pager","--verify-format=rpm","--verify",pkg))
def complete_package(tool,record,manifest,outputs):
    role,path,pkg=tool
    need(type(outputs)is tuple and len(outputs)==4)
    a,b,c,d=tuple(exact_return(x,cap) for x,cap in zip(outputs,(4096,4096,1024*1024,8192)))
    need(a==(pkg+": "+path+"\n").encode("ascii"))
    ver=b.decode("ascii");need(re.fullmatch(r"[A-Za-z0-9.+:~_-]{1,120}",ver) is not None)
    need(c==manifest and d==b"")
    return dict(record,version=ver,package_verify="CLEAN")
def route_preflight(scope,adapter,state):
    # Adapter must be exact separately reviewed system-owned process observer,
    # command time/output bound before invocation, no root or other effect.
    need(ACTUAL_GATE is not None and scope==ACTUAL_GATE and ACTUAL_ADAPTER_TYPE is not None and type(adapter)is ACTUAL_ADAPTER_TYPE)
    need((os.environ.get("ImageOS"),os.environ.get("ImageVersion"))==RUNNER and os.environ.get("GITHUB_ACTIONS")=="true" and os.environ.get("RUNNER_OS")=="Linux" and os.geteuid()!=0)
    state["phase"]="TOOL_LOCAL_BYTE_PINS";facts={};man={}
    # Validate ALL local executable bytes vs direct root-owned metadata before
    # executing dpkg-query, itself checked in this first fixed list.
    for t in TOOLS:
        role,path,pkg=t;state["tool"]=role
        if pkg not in man:man[pkg]=owned_read(manifest_path(pkg),1024*1024)
        facts[role]=for_tool(t,owned_read(path,64*1024*1024,True),man[pkg])
    state["phase"]="TOOL_PACKAGE_VERIFY";out={};package_obs={}
    for t in TOOLS:
        role,path,pkg=t;state["tool"]=role
        # One owner query per tool, one version/manifest/verify per package.
        plan=command_plan(t);owner=adapter.readonly(plan[0],4096)
        if pkg not in package_obs:package_obs[pkg]=tuple(adapter.readonly(a,c) for a,c in zip(plan[1:],(4096,1024*1024,8192)))
        out[role]=complete_package(t,facts[role],man[pkg],(owner,*package_obs[pkg]))
        state["verified_roles"]=sorted(out)
    # Actual exact strict prior verify_sudo source/own readback (one bounded
    # privileged package verify) must be invoked separately by outer adapter.
    state["phase"]="TOOL_RECHECK"
    for t in TOOLS:
        role,path,pkg=t;state["tool"]=role
        need(for_tool(t,owned_read(path,64*1024*1024,True),owned_read(manifest_path(pkg),1024*1024))==facts[role])
    state["phase"]="SUDO_REVIEW_REQUIRED";return out
if __name__=="__main__":raise SystemExit("HOLD_ROOT_TOOL_PREFLIGHT_UNBOUND")
