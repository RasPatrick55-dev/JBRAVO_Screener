"""Read-only sudo package admission; inert source for the explicitly trusted disposable runner only."""
import errno,hashlib,os,pathlib,re,stat,subprocess,tempfile,time
CAP=16384
ENV={"PATH":"/usr/bin:/bin","LC_ALL":"C","HOME":"/nonexistent"}
RESTRICTED={"/etc/sudoers":"SUDOERS","/etc/sudoers.d/README":"SUDOERS_README"}
def need(v):
    if not v:raise RuntimeError("SUDO_VERIFICATION_HOLD")
def owned_path(path,executable=False):
    need(os.path.realpath(path)==path)
    for p in pathlib.Path(path).parents:
        s=os.lstat(p);need(stat.S_ISDIR(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022)
    s=os.lstat(path);need(stat.S_ISREG(s.st_mode) and s.st_uid==0 and not s.st_mode&0o022)
    if executable:need(s.st_mode&0o111)
    return s
def read_owned(path,cap,executable=False):
    expected=owned_path(path,executable);fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        s=os.fstat(fd);need((s.st_dev,s.st_ino)==(expected.st_dev,expected.st_ino) and 0<s.st_size<=cap)
        with os.fdopen(fd,"rb",closefd=False) as f:b=f.read(cap+1)
        t=os.fstat(fd);need(len(b)==s.st_size and (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_mode)==(t.st_dev,t.st_ino,t.st_size,t.st_mtime_ns,t.st_mode))
        return b,s
    finally:os.close(fd)
def observe(args,deadline,cap=CAP):
    remain=deadline-time.monotonic();need(remain>0)
    out=None;err=None;rc=None;kind="UNKNOWN"
    with tempfile.TemporaryFile() as a,tempfile.TemporaryFile() as b:
        try:
            p=subprocess.run(args,env=ENV,stdout=a,stderr=b,timeout=remain,check=False)
            rc=p.returncode;kind="RETURNED"
        except subprocess.TimeoutExpired:kind="TIMEOUT"
        except OSError:kind="OS_ERROR"
        an,bn=a.tell(),b.tell()
        if an<=cap and bn<=cap:
            a.seek(0);b.seek(0);out=a.read(cap+1);err=b.read(cap+1)
        else:kind="OUTPUT_CAP"
    return {"result":kind,"returncode":rc,"stdout_bytes":an,"stderr_bytes":bn},out,err
def manifest(pkg,deadline):
    p="/var/lib/dpkg/info/"+pkg+".md5sums"
    raw,_=read_owned(p,1024*1024);rows={}
    obs,out,err=observe(["/usr/bin/dpkg-query","--no-pager","--control-show",pkg,"md5sums"],deadline,1024*1024)
    need(obs["result"]=="RETURNED" and obs["returncode"]==0 and err==b"" and out==raw)
    for l in raw.decode("ascii").splitlines():
        m=re.fullmatch(r"([a-f0-9]{32})  ([ -~]+)",l);need(m is not None)
        path="/"+m[2];need(not m[2].startswith("/") and "\\" not in m[2] and all(part not in ("",".","..") for part in m[2].split("/")) and path not in rows);rows[path]=m[1]
    return rows,hashlib.sha256(raw).hexdigest()
def match(path,md5):
    b,s=read_owned(path,64*1024*1024,executable=path.startswith(("/usr/bin/","/usr/sbin/")))
    need(hashlib.md5(b,usedforsecurity=False).hexdigest()==md5)
    return {"bytes":len(b),"sha256":hashlib.sha256(b).hexdigest(),"mode":stat.S_IMODE(s.st_mode)}
def prove_unperformed_eacces(role):
    # All-nine-question-mark is an unperformed check, not integrity evidence.
    # Only direct independently observed permission denial on this exact
    # root-owned regular 0440 config path can authorize the scoped root verify.
    names=[p for p,r in RESTRICTED.items() if r==role];need(len(names)==1)
    path=names[0];before=owned_path(path)
    need(before.st_gid==0 and stat.S_IMODE(before.st_mode)==0o440)
    fd=None
    try:
        fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC)
    except OSError as e:
        need(e.errno==errno.EACCES)
    else:
        raise RuntimeError("SUDO_VERIFICATION_HOLD")
    finally:
        if fd is not None:os.close(fd)
    after=owned_path(path)
    fields=lambda x:(x.st_dev,x.st_ino,x.st_uid,x.st_gid,x.st_mode,x.st_size,x.st_mtime_ns,x.st_ctime_ns)
    need(fields(before)==fields(after))
    return {"role":role,"finding":"ROOT_OWNED_0440_REGULAR_DIRECT_EACCES"}
def classify(raw):
    if raw is None:return [{"role":"UNKNOWN","finding":"OUTPUT_UNAVAILABLE"}]
    try:lines=raw.decode("ascii").splitlines()
    except UnicodeError:return [{"role":"UNKNOWN","finding":"UNCLASSIFIED"}]
    if len(lines)>64:return [{"role":"UNKNOWN","finding":"LINE_CAP"}]
    out=[]
    for line in lines:
        if not line or len(line)>512:
            out.append({"role":"UNKNOWN","finding":"UNCLASSIFIED"});continue
        # Explicit documented rpm missing form. Bare missing is NOT EACCES.
        m=re.fullmatch(r"missing[ \t]+(?:c[ \t]+)?(/[^ \t]+)(?: \(([^()]*)\))?",line)
        if m:
            role=RESTRICTED.get(m[1],"OTHER_PACKAGE_PATH")
            if m[2]=="Permission denied":finding="RESTRICTED_EACCES" if role in RESTRICTED.values() else "UNEXPECTED_EACCES"
            elif m[2]=="No such file or directory":finding="MISSING_ENOENT"
            else:finding="MISSING_OR_METADATA_UNAVAILABLE"
            out.append({"role":role,"finding":finding});continue
        m=re.fullmatch(r"([?.A-Za-z0-9]{9})[ \t]+(?:c[ \t]+)?(/[^ \t]+)",line)
        if m:
            role=RESTRICTED.get(m[2],"OTHER_PACKAGE_PATH")
            if m[1]=="?????????" and role in RESTRICTED.values() and line=="????????? c "+m[2]:
                finding="ALL_CHECKS_UNPERFORMED"
            else:
                finding="DIGEST_MISMATCH" if m[1][2]=="5" else "MODE_OR_OTHER_CHECK"
            out.append({"role":role,"finding":finding});continue
        # Strict C-locale permission diagnostic for only known restricted files.
        # Unknown wording or any additional path is HOLD; never permit based on
        # arbitrary substring containing "Permission denied".
        m=re.fullmatch(r"dpkg: (?:warning|error): (?:cannot|unable to) (?:open|read|stat|hash|compute MD5 hash for) (?:file )?['\"]?(/etc/sudoers(?:\.d/README)?)['\"]?: (?:failed to read \()?Permission denied\)?",line)
        if m:out.append({"role":RESTRICTED[m[1]],"finding":"RESTRICTED_EACCES"});continue
        out.append({"role":"UNKNOWN","finding":"UNCLASSIFIED"})
    return out
def verify_sudo(deadline,state,prior_pin):
    """Only actual trusted stock public runner, new owner scope required externally.
    No blanket config exception. One privileged verify, no config write."""
    state["sudo_verify"]={"step":"PACKAGE_EXECUTABLES","unprivileged":None,"privileged":None}
    d=state["sudo_verify"]
    need(not os.path.lexists("/nonexistent"))
    rows,manifest_sha=manifest("sudo",deadline)
    # All recorded regular binaries/plugins for this package, not only sudo itself.
    selected={p:h for p,h in rows.items() if p.startswith(("/usr/bin/","/usr/sbin/","/usr/libexec/sudo/"))}
    required={"/usr/bin/sudo","/usr/bin/cvtsudoers","/usr/bin/sudoreplay","/usr/sbin/visudo",
              "/usr/sbin/sudo_logsrvd","/usr/sbin/sudo_sendlog","/usr/libexec/sudo/sudoers.so",
              "/usr/libexec/sudo/libsudo_util.so.0.0.0","/usr/libexec/sudo/audit_json.so","/usr/libexec/sudo/group_file.so",
              "/usr/libexec/sudo/sudo_intercept.so","/usr/libexec/sudo/sudo_noexec.so","/usr/libexec/sudo/system_group.so","/usr/libexec/sudo/sesh"}
    need(required.issubset(selected) and len(selected)<=64)
    checked={p:match(p,h) for p,h in selected.items()}
    sudo=checked["/usr/bin/sudo"];need(sudo["mode"]==0o4755 and {k:sudo[k] for k in ("bytes","sha256")}==prior_pin)
    d.update(sudo_package_md5_manifest_sha256=manifest_sha,code_files_matched=len(checked),sudo_executable_sha256=sudo["sha256"])
    need(manifest_sha=="9569f62d1d050a011b4d2924aea11ff4b05710b86e68b64d80d25b6815634e99" and sudo["sha256"]=="6ae6665cc51295ea8aaba94a3377dafa563f950aafc6296c0704fb33401a31ff")
    # Fixed root command helpers checked by their own stock package manifest.
    for pkg,path in (("dpkg","/usr/bin/dpkg"),("coreutils","/usr/bin/env")):
        d["step"]="ROOT_HELPER_PACKAGE_"+pkg.upper()
        h,_=manifest(pkg,deadline);need(path in h);z=match(path,h[path])
        d[pkg+"_helper_sha256"]=z["sha256"]
        need(z["sha256"]=={"dpkg":"567180a568ad6af680314fdcb4d963246985e682b28a9e8fafed8b09abbd50af","coreutils":"886e5fa8be716b03eeda48856e0f04493f2969fc148fb7812594ffac647fa050"}[pkg])
    d["step"]="UNPRIVILEGED_PACKAGE_VERIFY"
    args=["/usr/bin/dpkg","--no-pager","--verify-format=rpm","--verify","sudo"]
    o,out,err=observe(args,deadline);findings=classify(out)+classify(err);d["unprivileged"]={**o,"findings":findings}
    need(o["result"]=="RETURNED" and o["returncode"] in (0,1,2))
    need((o["returncode"]==0 and not findings) or (bool(findings) and all(x["finding"] in ("RESTRICTED_EACCES","ALL_CHECKS_UNPERFORMED") for x in findings)))
    roles=[x["role"] for x in findings if x["finding"]=="ALL_CHECKS_UNPERFORMED"]
    d["unperformed_access_checks"]=[]
    need(len(roles)==len(set(roles)))
    for role in roles:
        d["step"]="UNPERFORMED_DIRECT_EACCES_"+role
        d["unperformed_access_checks"].append(prove_unperformed_eacces(role))
    # A clean root verification is mandatory even when the unprivileged result
    # was permission-only; genuine config/binary mismatch or unknown is HOLD.
    d["step"]="PRIVILEGED_PACKAGE_VERIFY"
    need(match("/usr/bin/sudo",rows["/usr/bin/sudo"])==sudo)
    o,out,err=observe(["/usr/bin/sudo","-n","/usr/bin/env","-i","PATH=/usr/bin:/bin","LC_ALL=C","HOME=/nonexistent",*args],deadline)
    d["privileged"]={**o,"findings":classify(out)+classify(err)}
    need(o["result"]=="RETURNED" and o["returncode"]==0 and out==b"" and err==b"")
    d["step"]="CLEAN_PRIVILEGED_VERIFY"
    return True
# No operation on import. Installed metadata is consistency within explicitly
# adopted stock runner trust, not authenticated signed independent package bytes.