"""Fixed trusted root source/custody staging, no package-body read/execute."""
import os,stat,hashlib,re,base64
import resolution_receipt as q
import custody_binding as cb
import stock_material_host as mh
import noexec_controller as nc
import host_readback as hr
import held_archive_reader as ar
ACTUAL_RESOLUTION_HOST_SEAL="ba6d93adb51ba3985fcbbe702fcfba975110906f87f3bcd7872beed063a68277"
SCRIPT_INACTIVE_SHA="13d0a669011b27cbe91ef85a9d49f671eaabb40adce64e8a2d7785807674aa58"
STATIC_FILES=("RESOLUTION_SCOPE.json","resolve-only.mjs",*(f"QA_SRC_{i:02d}.blob" for i in range(18)))
CAP=16*1024*1024
def need(x,k):q.need(x,k)
def sha(b):return hashlib.sha256(b).hexdigest()
def decode(s,n):
    need(type(s)is str and len(s)<=4*((n+2)//3),"RESOLUTION_B64")
    b=base64.b64decode(s,validate=True);need(len(b)<=n,"RESOLUTION_B64");return b
def validate_static(b,policy,*,fixture=False):
    need(type(b)is dict and all(k in b for k in STATIC_FILES) and q.h(policy),"RESOLUTION_STATIC")
    s=q.scope(b["RESOLUTION_SCOPE.json"]);script=b["resolve-only.mjs"]
    if not fixture:
        need(ACTUAL_RESOLUTION_HOST_SEAL==policy and cb.ACTUAL_CUSTODY_SEAL==policy,"RESOLUTION_STATIC_SEAL")
        bound=b'const ACTUAL_SEAL="'+policy.encode("ascii")+b'";'
        need(script.count(bound)==1,"RESOLUTION_SCRIPT_SEAL")
        script=script.replace(bound,b"const ACTUAL_SEAL=null;")
    need(sha(script)==SCRIPT_INACTIVE_SHA,"RESOLUTION_SCRIPT_PIN")
    for i,x in enumerate(s["source_files"]):
        b0=b[f"QA_SRC_{i:02d}.blob"]
        need(len(b0)==x["bytes"] and sha(b0)==x["sha256"] and hashlib.sha1(b"blob "+str(len(b0)).encode("ascii")+b"\0"+b0).hexdigest()==x["git_blob"],"RESOLUTION_SOURCE_PIN")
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
def project_shape(observed,scope_raw,raw,tree,run,claim):
    result=q.project(observed,scope_raw,raw,sha(raw),tree,run,claim)
    # Compact all observed categories by ordinal; no leaf names/index or
    # arbitrary provider strings. Keep the raw output private to runner.
    parsed=q.parse(observed[:-1],q.MAX_OUT,100000)
    status=sorted(q.LOAD_STATUSES);types=["NO_DECLARATION_FIELD","DECLARATION_PATH_UNQUALIFIED","DECLARED_FILE_PRESENT"]
    misses=["MODULE_NOT_FOUND_OBSERVED","UNEXPECTED_RESOLUTION_HOLD","OTHER_LOADER_REFUSAL_HOLD"]
    result["positive_categories"]=[[r["ordinal"],status.index(r["cjs"]["status"]),status.index(r["esm"]["status"]),status.index(r["manifest_cjs"]["status"]),types.index(r["type_status"])] for r in parsed["rows"]]
    result["absence_categories"]=[[r["ordinal"],misses.index(r["cjs"]),misses.index(r["esm"])] for r in parsed["absence_rows"]]
    result["load_status_enum"]=status;result["type_status_enum"]=types;result["absence_status_enum"]=misses
    return result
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
        info,plan,snap=mh.read_writer_metadata(roots,payload["writer_child"]["result_pin"],g,payload["writer_child"],internal=True)
        need(info==payload["writer"],"RESOLUTION_WRITER_DRIFT")
        tree=verify_material(payload["proofs"],payload["public"],info,context)
        backing=package_root(roots,snap,context["nonce"],guard)
        parent=os.open(payload["base"],os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW|os.O_CLOEXEC)
        st=os.fstat(parent);need(stat.S_ISDIR(st.st_mode) and st.st_uid>0 and stat.S_IMODE(st.st_mode)==0o711 and fid(st)==fid(os.stat(payload["base"],follow_symlinks=False)) and [st.st_dev,st.st_ino,st.st_uid,st.st_gid,stat.S_IMODE(st.st_mode)]==payload["expected_parent"],"RESOLUTION_PARENT")
        dr,fr=source_tree(parent,scope,b,create,guard)
        raw=cb.build_shape(scope,plan,snap,dr,fr,context["run_sha256"],context["claim_sha256"],tree,fixture_only=False);need(len(raw)<=CAP,"RESOLUTION_CUSTODY_CAP")
        gate=dict(policy_sha256=ACTUAL_RESOLUTION_HOST_SEAL,scope_sha256=q.SCOPE_SHA,custody_sha256=sha(raw),tree_receipt_sha256=tree,test_scope_sha256=scope["test_scope_sha256"],run_sha256=context["run_sha256"],claim_sha256=context["claim_sha256"],nonce=context["nonce"],phase_end_ns=str(payload["phase_end_ns"]),wall_end_ms=str(payload["wall_end_ms"]),plan_sha256=cb.HISTORICAL_PLAN,inventory_sha256=cb.HISTORICAL_INVENTORY,authority=False)
        gate_raw=q.canon(gate)
        review=open_dir(parent,"review-resolution",create,guard)
        files={"RESOLUTION_SCOPE.json":b["RESOLUTION_SCOPE.json"],"resolve-only.mjs":b["resolve-only.mjs"],"RESOLUTION_CUSTODY.json":raw,"ROLE_GATE.json":gate_raw}
        for n,v in sorted(files.items()):(write_leaf if create else read_leaf)(review,n,v,guard)
        need(set(os.listdir(review))==set(files),"RESOLUTION_STAGE_SET")
        if create:seal(review,guard)
        rv=identity(os.fstat(review),0o555);need(rv==identity(os.stat("review-resolution",dir_fd=parent,follow_symlinks=False),0o555),"RESOLUTION_STAGE_DRIFT")
        receipt=dict(parent=[st.st_dev,st.st_ino,st.st_uid,st.st_gid,0o711],source=dr[0],review=rv,backing=backing,gate_sha256=sha(gate_raw),custody_sha256=sha(raw),tree_receipt_sha256=tree,authority=False)
        need([st.st_dev,st.st_ino,st.st_uid,st.st_gid,0o711]==[os.fstat(parent).st_dev,os.fstat(parent).st_ino,os.fstat(parent).st_uid,os.fstat(parent).st_gid,stat.S_IMODE(os.fstat(parent).st_mode)] and fid(os.fstat(parent))==fid(os.stat(payload["base"],follow_symlinks=False)),"RESOLUTION_PARENT_DRIFT")
        guard();need(package_root(roots,snap,context["nonce"],guard)==backing,"RESOLUTION_TREE_DRIFT")
        if create:need(payload["receipt"] is None,"RESOLUTION_STAGE_ONCE")
        else:need(payload["receipt"]==receipt,"RESOLUTION_RECEIPT_DRIFT")
        if action=="RESOLUTION_PROJECT":
            observed=decode(payload["output"],q.MAX_OUT+1)
            result=project_shape(observed,b["RESOLUTION_SCOPE.json"],raw,tree,context["run_sha256"],context["claim_sha256"])
            return {"receipt":receipt,"projection":result}
        return receipt
    finally:
        if review is not None:os.close(review)
        if parent is not None:os.close(parent)
        roots.close()
def actual_dispatch(*a,**k):raise ValueError("RESOLUTION_HOST_UNBOUND")
