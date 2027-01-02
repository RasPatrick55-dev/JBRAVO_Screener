"""Fixed trusted root source/custody staging, no package-body read/execute."""
import os,stat,hashlib,re,base64
import resolution_receipt as q
import native_static_receipt as nr
import direct_qa as qa
import custody_binding as cb
import stock_material_host as mh
import noexec_controller as nc
import host_readback as hr
import held_archive_reader as ar
ACTUAL_RESOLUTION_HOST_SEAL="6098a294dc88aae96366f0363084622e16bf8b434b7440ef45e8f31b83f5f949"
SCRIPT_INACTIVE_SHA="b2b3b0e14dc36c130151ffabeb457c0e3c16663496b960cb2ef2560d44595712"
ELF_STATIC_SHA="3a8c202d85bfd3819bffc585079595096324f14fb575bda2940cb59105b7bcba"
STATIC_FILES=("RESOLUTION_SCOPE.json","NATIVE_STATIC_SCOPE.json","elf-static.mjs","resolve-only.mjs","qa-cache.mjs","qa-service.cjs",*(f"QA_SRC_{i:02d}.blob" for i in range(18)))
CAP=16*1024*1024
def need(x,k):q.need(x,k)
def sha(b):return hashlib.sha256(b).hexdigest()
def decode(s,n):
    need(type(s)is str and len(s)<=4*((n+2)//3),"RESOLUTION_B64")
    b=base64.b64decode(s,validate=True);need(len(b)<=n,"RESOLUTION_B64");return b
def validate_static(b,policy,*,fixture=False):
    need(type(b)is dict and all(k in b for k in STATIC_FILES) and q.h(policy),"RESOLUTION_STATIC")
    s=q.scope(b["RESOLUTION_SCOPE.json"]);nr.scope(b["NATIVE_STATIC_SCOPE.json"]);need(sha(b["qa-cache.mjs"])=="f2b9d85fc3aa093550e76a5392f406acc0a4501c4b7049d126c933844e046d9b" and sha(b["qa-service.cjs"])=="60dd9bb429c295a2a9f9a77851599462e62ce3d0700ae4da0c541fed98f9b6cd","NATIVE_STATIC_SOURCE");need(sha(b["elf-static.mjs"])==ELF_STATIC_SHA,"NATIVE_STATIC_SOURCE");script=b["resolve-only.mjs"]
    if not fixture:
        need(ACTUAL_RESOLUTION_HOST_SEAL==policy and cb.ACTUAL_CUSTODY_SEAL==policy,"RESOLUTION_STATIC_SEAL")
        bound=b'const ACTUAL_SEAL="'+policy.encode("ascii")+b'";'
        need(script.count(bound)==1,"RESOLUTION_SCRIPT_SEAL")
        script=script.replace(bound,b"const ACTUAL_SEAL=null;")
    need(sha(script)==SCRIPT_INACTIVE_SHA,"RESOLUTION_SCRIPT_PIN")
    for i,x in enumerate(s["source_files"]):
        b0=b[f"QA_SRC_{i:02d}.blob"]
        need(len(b0)==x["bytes"] and sha(b0)==x["sha256"] and hashlib.sha1(b"blob "+str(len(b0)).encode("ascii")+b"\0"+b0).hexdigest()==x["git_blob"],"RESOLUTION_SOURCE_PIN")
    by={x["path"]:b[f"QA_SRC_{i:02d}.blob"] for i,x in enumerate(s["source_files"])}
    qa.validate_source_bytes(by["frontend/vite.config.ts"],b["qa-cache.mjs"])
    need(all(sha(by[p.removeprefix("/project/")])==h for p,h in qa.SOURCE_SHA.items()),"RESOLUTION_SOURCE_PIN")
    return s
def identity(s,mode,uid=0,gid=0,directory=True):
    need((stat.S_ISDIR(s.st_mode) if directory else stat.S_ISREG(s.st_mode)) and s.st_uid==uid and s.st_gid==gid and stat.S_IMODE(s.st_mode)==mode and (directory or s.st_nlink==1),"RESOLUTION_STAGE_ID")
    need(s.st_dev>0 and s.st_ino>0,"RESOLUTION_STAGE_ID")
    return [s.st_dev,s.st_ino,s.st_uid,s.st_gid,mode]
def fid(s):return (s.st_dev,s.st_ino,s.st_mode,s.st_uid,s.st_gid,s.st_nlink,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
def read_leaf(fd,name,body,guard):
    guard();s=os.stat(name,dir_fd=fd,follow_symlinks=False);identity(s,0o444,directory=False);need(s.st_size==len(body),"RESOLUTION_STAGE_SIZE")
    lf=os.open(name,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=fd)
    try:
        need(fid(s)==fid(os.fstat(lf)),"RESOLUTION_STAGE_DRIFT");out=bytearray()
        while len(out)<len(body):
            guard();b=os.read(lf,min(65536,len(body)-len(out)));need(bool(b),"RESOLUTION_STAGE_SHORT");out.extend(b)
        need(os.read(lf,1)==b"" and bytes(out)==body and fid(s)==fid(os.fstat(lf))==fid(os.stat(name,dir_fd=fd,follow_symlinks=False)),"RESOLUTION_STAGE_DRIFT")
    finally:os.close(lf)
    guard();return s
def write_leaf(fd,name,body,guard):
    guard();lf=os.open(name,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o400,dir_fd=fd)
    try:
        s=os.fstat(lf);identity(s,0o400,directory=False);need(s.st_size==0 and fid(s)==fid(os.stat(name,dir_fd=fd,follow_symlinks=False)),"RESOLUTION_STAGE_FRESH")
        offset=0
        while offset<len(body):
            guard();n=os.write(lf,body[offset:offset+65536]);need(0<n<=min(65536,len(body)-offset),"RESOLUTION_STAGE_WRITE");offset+=n
        guard();os.fchmod(lf,0o444);guard();os.fsync(lf);guard();identity(os.fstat(lf),0o444,directory=False)
    finally:os.close(lf)
    return read_leaf(fd,name,body,guard)
def row_dir(p,s):return dict(path=p,device=str(s.st_dev),inode=str(s.st_ino),uid=s.st_uid,gid=s.st_gid,mode=stat.S_IMODE(s.st_mode))
def row_file(p,s,body):return dict(**row_dir(p,s),size=len(body),sha256=sha(body),nlink=s.st_nlink)
def open_dir(fd,name,create,guard):
    guard()
    if create:os.mkdir(name,0o700,dir_fd=fd);guard()
    st=os.stat(name,dir_fd=fd,follow_symlinks=False)
    qd=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=fd)
    try:
        need(fid(st)==fid(os.fstat(qd)),"RESOLUTION_STAGE_DRIFT")
        identity(st,0o700 if create else 0o555)
        if create:need(os.listdir(qd)==[],"RESOLUTION_STAGE_FRESH")
        return qd
    except BaseException:os.close(qd);raise
def seal(fd,guard):
    identity(os.fstat(fd),0o700);guard();os.fchmod(fd,0o555);guard();os.fsync(fd);guard();identity(os.fstat(fd),0o555)
def source_tree(parent,scope,b,create,guard):
    wanted={x["path"].removeprefix("frontend/"):b[f"QA_SRC_{i:02d}.blob"] for i,x in enumerate(scope["source_files"])}
    ds={"" ,"node_modules"}
    for p in wanted:
        q.rel(p);com=p.split("/");ds.update("/".join(com[:i]) for i in range(1,len(com)))
    children={p:set() for p in ds}
    for p in ds|wanted.keys():
        if p:par,_,name=p.rpartition("/");children[par].add(name)
    refs={};dr=[];fr=[]
    try:
        refs[""]=open_dir(parent,"resolution-source",create,guard)
        for p in sorted(ds-{""},key=lambda p:(p.count("/"),p)):
            par,_,name=p.rpartition("/");refs[p]=open_dir(refs[par],name,create,guard)
        for p,body in sorted(wanted.items()):
            par,_,name=p.rpartition("/");st=(write_leaf if create else read_leaf)(refs[par],name,body,guard);fr.append(row_file(p,st,body))
        for p,fd in sorted(refs.items(),key=lambda kv:(kv[0].count("/"),bool(kv[0]),kv[0]),reverse=True):
            guard();need(set(os.listdir(fd))==children[p],"RESOLUTION_STAGE_SET")
            if create:seal(fd,guard)
            st=os.fstat(fd);identity(st,0o555)
            if p:
                par,_,name=p.rpartition("/");need(fid(st)==fid(os.stat(name,dir_fd=refs[par],follow_symlinks=False)),"RESOLUTION_STAGE_DRIFT")
            else:need(fid(st)==fid(os.stat("resolution-source",dir_fd=parent,follow_symlinks=False)),"RESOLUTION_STAGE_DRIFT")
            if p!="node_modules":dr.append(row_dir(p,st))
        return sorted(dr,key=lambda x:x["path"]),sorted(fr,key=lambda x:x["path"])
    finally:
        for fd in reversed(list(refs.values())):os.close(fd)
def verify_material(proofs,public,writer,context):
    # Current trusted stock controller already checked exact role receipt,
    # OCI/current closure and chronology. Independent root checks the same
    # evidence hashes against exact observed plan/physical inventory.
    need(type(proofs)is list and len(proofs)==3 and [x["role"] for x in proofs]==["WRITER","READER_1","READER_2"],"RESOLUTION_MATERIAL_ROLES")
    need(public["plan_sha256"]==cb.HISTORICAL_PLAN==writer["plan_sha"] and public["inventory_sha256"]==cb.HISTORICAL_INVENTORY==writer["inventory_sha"] and (public["files"],public["dirs"],public["bytes"],public["original"],public["omitted"])==(8084,931,102935050,8086,2),"RESOLUTION_MATERIAL_PLAN")
    need(public["schema"]=="PUBLIC_NOEXEC_MATERIALIZATION_R001" and (public["prior_r031_sha256"],public["prior_r032_sha256"])==(nc.R031,nc.R032) and public["status"]=="NOEXEC_TREE_TWO_RO_READBACKS_OBSERVED_REVIEW_HOLD" and all(public[k] is False for k in ("authority","actual_abi","package_execution")) and public["historical_descendants"]=="UNKNOWN","RESOLUTION_MATERIAL_STATUS")
    for i,x in enumerate(proofs):
        need(all(x[k]==context[k] for k in ("scope_sha256","run_sha256","claim_sha256")) and type(x["exit"])is int and x["exit"]==0 and type(x["pid"])is int and x["pid"]==0 and all(x[k] is True for k in ("cli_eof","oci_verified","network_none","readonly_source")) and x["authority"] is False and x["historical_descendants"]=="UNKNOWN" and x["closure"]["both_pidfd_exited"] is True,"RESOLUTION_MATERIAL_CLOSURE")
        need(type(x["start_ns"])is int and type(x["end_ns"])is int and x["start_ns"]<x["end_ns"] and (i==0 or proofs[i-1]["end_ns"]<=x["start_ns"]),"RESOLUTION_MATERIAL_ORDER")
    need([nc.digest(x) for x in proofs]==public["terminals"] and len(set(public["terminals"]))==3,"RESOLUTION_MATERIAL_TERMS")
    return sha(q.canon(public))
def package_root(roots,snap,nonce,guard):
    # Exact held subtree identity from fresh current writer receipt.
    guard();fd=os.open("jbravo-qa-"+nonce[:32],os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=roots.fds[1])
    try:
        s=os.fstat(fd);need(identity(s,0o500,65532,65532)[:2]==list(dict(snap[3])[()]) and ar.mount_id(fd)==roots.mids[1],"RESOLUTION_TREE_ROOT")
        sub=os.open("node_modules",os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=fd)
        try:
            t=os.fstat(sub);need(identity(t,0o500,65532,65532)[:2]==list(dict(snap[3])[("node_modules",)]) and fid(t)==fid(os.stat("node_modules",dir_fd=fd,follow_symlinks=False)) and ar.mount_id(sub)==roots.mids[1],"RESOLUTION_TREE_ROOT")
        finally:os.close(sub)
    finally:os.close(fd)
    guard();return [s.st_dev,s.st_ino,t.st_dev,t.st_ino]
NATIVE_COPY_FIXED=(("esbuild","node_modules/@esbuild/linux-x64/bin/esbuild",11427952,"e1698a3d5c6c0798fee4fd3b5cc816651f460c63d390a7a26ea4beb0b1884100",0o500),("rollup.node","node_modules/@rollup/rollup-linux-x64-gnu/rollup.linux-x64-gnu.node",2030680,"c3aedeb1740b7363287f97013b4e03e3485bf0a74c442e90862e8cf53c9144f5",0o400))
def copy_plan(plan,snap):
    dirs=dict((tuple(p),tuple(i)) for p,i in snap[3]);files=dict((tuple(p),tuple(i)) for p,i in snap[4])
    specs={tuple(p):(n,h,m) for p,n,h,m in plan["files"]}
    need(len(dirs)==len(snap[3]) and len(files)==len(snap[4]) and len(specs)==len(plan["files"]) and set(files)==set(specs) and not set(dirs)&set(files) and len(set(dirs.values()))==len(dirs) and len(set(files.values()))==len(files) and not set(dirs.values())&set(files.values()),"RESOLUTION_TREE_DRIFT")
    for _,path,count,pin,_ in NATIVE_COPY_FIXED:
        p=tuple(path.split("/"));need(p in specs and specs[p]==(count,pin,0o400) and all(p[:i] in dirs for i in range(len(p))),"RESOLUTION_TREE_DRIFT")
    return dirs,files,specs

def copy_rows(roots,plan,snap,nonce,create,guard):
    # Exact original identities from current sealed writer+two readers.
    name="native-copy-"+nonce[32:];tree="jbravo-qa-"+nonce[:32]
    dirs,files,specs=copy_plan(plan,snap);fixed=NATIVE_COPY_FIXED
    def checked(fd,s):
        need(fid(s)==fid(os.fstat(fd)) and ar.mount_id(fd)==roots.mids[1] and os.fstatvfs(fd).f_flag==roots.flags[1],"RESOLUTION_TREE_DRIFT")
    def directory(fd,n,key):
        guard();st=os.stat(n,dir_fd=fd,follow_symlinks=False);need(tuple(identity(st,0o500,65532,65532)[:2])==tuple(key),"RESOLUTION_TREE_DRIFT")
        out=os.open(n,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=fd)
        try:checked(out,st);return out
        except BaseException:os.close(out);raise
    def body(fd,n,key,count,pin,mode):
        guard();st=os.stat(n,dir_fd=fd,follow_symlinks=False);need(tuple(identity(st,mode,65532,65532,False)[:2])==tuple(key) and st.st_size==count,"RESOLUTION_TREE_DRIFT")
        src=os.open(n,os.O_RDONLY|os.O_NOFOLLOW|os.O_CLOEXEC|os.O_NONBLOCK,dir_fd=fd)
        try:
            checked(src,st);out=bytearray()
            while len(out)<count:
                guard();b=os.read(src,min(65536,count-len(out)));need(b,"RESOLUTION_STAGE_SHORT");out.extend(b)
            guard();need(os.read(src,1)==b"" and sha(out)==pin and fid(st)==fid(os.stat(n,dir_fd=fd,follow_symlinks=False)),"RESOLUTION_TREE_DRIFT");checked(src,st);return bytes(out)
        finally:os.close(src)
    roots.check_root(1);guard()
    if create:os.mkdir(name,0o700,dir_fd=roots.fds[1]);guard()
    st=os.stat(name,dir_fd=roots.fds[1],follow_symlinks=False)
    d=os.open(name,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC,dir_fd=roots.fds[1])
    try:
        checked(d,st);identity(st,0o700 if create else 0o500,0 if create else 65532,0 if create else 65532)
        if create:need(os.listdir(d)==[],"RESOLUTION_STAGE_FRESH")
        rows=[]
        for leaf,path,count,pin,mode in fixed:
            p=tuple(path.split("/"));need(specs[p]==(count,pin,0o400),"RESOLUTION_TREE_DRIFT");refs=[]
            try:
                refs.append(directory(roots.fds[1],tree,dirs[()]))
                for i,part in enumerate(p[:-1],1):refs.append(directory(refs[-1],part,dirs[p[:i]]))
                raw=body(refs[-1],p[-1],files[p],count,pin,0o400)
            finally:
                for fd in reversed(refs):os.close(fd)
            if create:
                guard();lf=os.open(leaf,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW|os.O_CLOEXEC,0o400,dir_fd=d)
                try:
                    before=os.fstat(lf);identity(before,0o400,directory=False);checked(lf,before);need(before.st_size==0,"RESOLUTION_STAGE_FRESH")
                    off=0
                    while off<count:
                        guard();n=os.write(lf,raw[off:off+65536]);need(0<n<=min(65536,count-off),"RESOLUTION_STAGE_WRITE");off+=n
                    guard();os.fchown(lf,65532,65532);guard();os.fchmod(lf,mode);guard();os.fsync(lf);guard()
                    need(fid(os.fstat(lf))==fid(os.stat(leaf,dir_fd=d,follow_symlinks=False)),"RESOLUTION_STAGE_DRIFT")
                finally:os.close(lf)
            x=os.stat(leaf,dir_fd=d,follow_symlinks=False);key=(x.st_dev,x.st_ino)
            need(key not in set(files.values()) and key not in set(dirs.values()) and body(d,leaf,key,count,pin,mode)==raw,"RESOLUTION_TREE_DRIFT")
            rows.append(dict(leaf=leaf,bytes=count,sha256=pin,mode=mode,copy_id=[str(v) for v in key]))
        need(len({tuple(x["copy_id"]) for x in rows})==2 and set(os.listdir(d))=={x["leaf"] for x in rows},"RESOLUTION_STAGE_SET")
        if create:
            guard();os.fchown(d,65532,65532);guard();os.fchmod(d,0o500);guard();os.fsync(d);guard()
        st=os.fstat(d);identity(st,0o500,65532,65532);checked(d,st);need(fid(st)==fid(os.stat(name,dir_fd=roots.fds[1],follow_symlinks=False)),"RESOLUTION_TREE_DRIFT")
        roots.check_root(1);return rows,identity(st,0o500,65532,65532)
    finally:os.close(d)
def run(action,payload,context,guard):
    need(ACTUAL_RESOLUTION_HOST_SEAL is not None and type(payload)is dict,"RESOLUTION_HOST_UNBOUND")
    keys={"base","expected_parent","static","archive_key","result_key","writer_gate","writer_child","writer","proofs","public","phase_end_ns","wall_end_ms","receipt"}
    need(set(payload)==keys|({"output"} if action=="RESOLUTION_PROJECT" else set()),"RESOLUTION_HOST_INPUT")
    need(action in ("RESOLUTION_STAGE","RESOLUTION_RECHECK","RESOLUTION_PROJECT") and re.fullmatch(r"/tmp/jbravo-cp312-[a-z0-9_]{8}",payload["base"]) and type(payload["phase_end_ns"])is int and payload["phase_end_ns"]<=context["mono_end_ns"] and type(payload["wall_end_ms"])is int and 0<payload["wall_end_ms"]<=context["wall_end_ns"]//10**6,"RESOLUTION_HOST_CONTEXT")
    g=payload["writer_gate"];need(all(g[k]==context[k] for k in ("scope_sha256","run_sha256","claim_sha256","nonce","owner_receipt_sha256")),"RESOLUTION_WRITER_BIND")
    b={k:decode(v,512*1024) for k,v in payload["static"].items()};need(set(b)==set(STATIC_FILES),"RESOLUTION_STATIC")
    scope=validate_static(b,ACTUAL_RESOLUTION_HOST_SEAL)
    roots=hr.Roots(context["nonce"],tuple(payload["archive_key"]),tuple(payload["result_key"]),context["mono_end_ns"])
    create=action=="RESOLUTION_STAGE";need((payload["receipt"] is None) is create,"RESOLUTION_STAGE_ONCE");guard();parent=None;review=None
    try:
        info,plan,snap=mh.read_writer_metadata(roots,payload["writer_child"]["result_pin"],g,payload["writer_child"],internal=True,native_copy=not create)
        need(info==payload["writer"],"RESOLUTION_WRITER_DRIFT");tree=verify_material(payload["proofs"],payload["public"],info,context)
        backing=package_root(roots,snap,context["nonce"],guard)
        parent=os.open(payload["base"],os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
        st=os.fstat(parent);need(stat.S_ISDIR(st.st_mode) and st.st_uid>0 and stat.S_IMODE(st.st_mode)==0o711 and fid(st)==fid(os.stat(payload["base"],follow_symlinks=False)) and [st.st_dev,st.st_ino,st.st_uid,st.st_gid,stat.S_IMODE(st.st_mode)]==payload["expected_parent"],"RESOLUTION_PARENT")
        rows,copyroot=copy_rows(roots,plan,snap,context["nonce"],create,guard)
        dr,fr=source_tree(parent,scope,b,create,guard)
        cp=sha(q.canon(rows));gate=dict(policy_sha256=ACTUAL_RESOLUTION_HOST_SEAL,run_sha256=context["run_sha256"],claim_sha256=context["claim_sha256"],static_sha256=nr.PRIOR_TERMINAL,native_qualification_sha256=nr.PRIOR_NATIVE,copy_sha256=cp,tree_receipt_sha256=tree,source_dirs=dr,source_files=fr,copy_root=copyroot,backing=[str(v) for v in backing],wrapper_sha256=sha(b["qa-cache.mjs"]),service_sha256=sha(b["qa-service.cjs"]),nonce=context["nonce"],node_napi="10",node_modules_abi="147",phase_end_ns=str(payload["phase_end_ns"]),wall_end_ms=str(payload["wall_end_ms"]),rows=rows,authority=False)
        gate_raw=q.canon(gate);review=open_dir(parent,"review-resolution",create,guard)
        files={"elf-static.mjs":b["elf-static.mjs"],"resolve-only.mjs":b["resolve-only.mjs"],"qa-cache.mjs":b["qa-cache.mjs"],"qa-service.cjs":b["qa-service.cjs"],"ROLE_GATE.json":gate_raw}
        for n,v in sorted(files.items()):(write_leaf if create else read_leaf)(review,n,v,guard)
        need(set(os.listdir(review))==set(files),"RESOLUTION_STAGE_SET")
        if create:seal(review,guard)
        rv=identity(os.fstat(review),0o555);need(rv==identity(os.stat("review-resolution",dir_fd=parent,follow_symlinks=False),0o555),"RESOLUTION_STAGE_DRIFT")
        receipt=dict(parent=[st.st_dev,st.st_ino,st.st_uid,st.st_gid,0o711],source=dr[0],review=rv,backing=backing,gate_sha256=sha(gate_raw),custody_sha256=cp,tree_receipt_sha256=tree,authority=False)
        need(fid(os.fstat(parent))==fid(os.stat(payload["base"],follow_symlinks=False)) and [st.st_dev,st.st_ino,st.st_uid,st.st_gid,0o711]==[os.fstat(parent).st_dev,os.fstat(parent).st_ino,os.fstat(parent).st_uid,os.fstat(parent).st_gid,stat.S_IMODE(os.fstat(parent).st_mode)],"RESOLUTION_PARENT_DRIFT")
        guard();need(package_root(roots,snap,context["nonce"],guard)==backing,"RESOLUTION_TREE_DRIFT")
        if not create:need(payload["receipt"]==receipt,"RESOLUTION_RECEIPT_DRIFT")
        if action=="RESOLUTION_PROJECT":
            observed=decode(payload["output"],131072)
            return {"receipt":receipt,"projection":nr.project_qa(observed,gate)}
        return receipt
    finally:
        if review is not None:os.close(review)
        if parent is not None:os.close(parent)
        roots.close()
def actual_dispatch(*a,**k):raise ValueError("RESOLUTION_HOST_UNBOUND")
